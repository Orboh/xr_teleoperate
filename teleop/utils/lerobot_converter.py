"""Convert xr_teleoperate's EpisodeWriter JSON episodes into a LeRobot dataset.

The recording side (``utils/episode_writer.py``) keeps writing the original
``data.json`` + ``colors/`` format unchanged. This module turns each saved
episode into LeRobot v3 format, either:

  * online, driven by ``teleop_hand_and_arm.py`` (one episode appended right
    after it is saved via :meth:`LeRobotConverter.enqueue`), or
  * offline, via the ``__main__`` CLI to (re)convert a whole task directory.

Verified against lerobot==0.5.1 API:
  ``LeRobotDataset.create(repo_id, fps, features, root, robot_type, use_videos)``
  -> ``add_frame(frame)`` (``frame`` must contain a ``"task"`` key)
  -> ``save_episode()`` per episode -> ``finalize()`` at the end.
  ``LeRobotDataset.resume(repo_id, root=...)`` appends to an existing dataset.
"""

import os
import re
import json
import time
import subprocess
import numpy as np
from queue import Queue, Empty
from threading import Thread

try:                                # logging_mp is present in the teleop (tv) and
    import logging_mp               # unitree_lerobot envs; fall back to stdlib so the
    logger_mp = logging_mp.getLogger(__name__)   # CLI also runs in a bare env.
except Exception:                   # pragma: no cover
    import logging
    logging.basicConfig(level=logging.INFO)
    logger_mp = logging.getLogger(__name__)

# EpisodeWriter assigns color_X keys by fixed positions that depend on the camera
# setup (see teleop_hand_and_arm.py): for a binocular head color_0/1 are the head
# left/right halves and color_2/3 are the left/right wrist; for a mono head color_0
# is the single head image and color_1/2 are the left/right wrist. The correct
# LeRobot camera name therefore can't be a single fixed table - it must follow the
# real config.
def camera_map_from_config(binocular, left_wrist, right_wrist):
    """color_X -> LeRobot camera name, matching EpisodeWriter's index assignment."""
    m = {}
    if binocular:
        m["color_0"] = "cam_left_high"
        m["color_1"] = "cam_right_high"
        if left_wrist:
            m["color_2"] = "cam_left_wrist"
        if right_wrist:
            m["color_3"] = "cam_right_wrist"
    else:
        m["color_0"] = "cam_high"
        if left_wrist:
            m["color_1"] = "cam_left_wrist"
        if right_wrist:
            m["color_2"] = "cam_right_wrist"
    return m


def infer_camera_map(color_keys):
    """Best-effort map when the camera config isn't supplied (offline CLI). color_1
    present implies a binocular head; otherwise a mono head. Pass explicit config
    flags to disambiguate rare setups (e.g. mono head with only a left wrist)."""
    keys = set(color_keys)
    binocular = "color_1" in keys
    if binocular:
        return camera_map_from_config(True, "color_2" in keys, "color_3" in keys)
    return camera_map_from_config(False, "color_1" in keys, "color_2" in keys)

# Per-robot extraction config: which nested data.json fields make up the
# concatenated state/action vector, and the motor names (in the same order).
_G1_ARM_L = ["kLeftShoulderPitch", "kLeftShoulderRoll", "kLeftShoulderYaw",
             "kLeftElbow", "kLeftWristRoll", "kLeftWristPitch", "kLeftWristYaw"]
_G1_ARM_R = ["kRightShoulderPitch", "kRightShoulderRoll", "kRightShoulderYaw",
             "kRightElbow", "kRightWristRoll", "kRightWristPitch", "kRightWristYaw"]

ROBOT_CONFIGS = {
    # G1_29 arm (7+7) + dex1 gripper (1+1) = 16
    "Unitree_G1_Dex1": {
        "parts": ["left_arm.qpos", "right_arm.qpos", "left_ee.qpos", "right_ee.qpos"],
        "motors": _G1_ARM_L + _G1_ARM_R + ["kLeftGripper", "kRightGripper"],
    },
}


def robot_type_for(arm: str, ee: str) -> str:
    """Map teleop --arm/--ee to a ROBOT_CONFIGS key (extendable)."""
    if arm == "G1_29" and ee == "dex1":
        return "Unitree_G1_Dex1"
    return f"Unitree_{arm}_{ee}"


def _sanitize_repo_id(repo_id: str) -> str:
    # HuggingFace repo ids must be "<owner>/<name>" without spaces.
    owner, _, name = repo_id.partition("/")
    if not name:
        owner, name = "unitree", owner
    name = re.sub(r"\s+", "_", name.strip())
    return f"{owner}/{name}"


class LeRobotConverter:
    def __init__(self, repo_id, root, fps=30, robot_type="Unitree_G1_Dex1",
                 use_videos=True, camera_map=None):
        self.repo_id = _sanitize_repo_id(repo_id)
        self.root = root
        self.fps = int(fps)
        self.robot_type = robot_type
        self.use_videos = use_videos
        self.camera_map = camera_map           # explicit color_X->name; None -> infer per episode

        cfg = ROBOT_CONFIGS.get(robot_type)
        self.parts = cfg["parts"] if cfg else None      # None -> infer from data
        self.motors = cfg["motors"] if cfg else None

        self.dataset = None                              # lazily created/resumed
        self._lerobot = None                             # LeRobotDataset class

        # async worker (used by the online teleop path)
        self.item_queue = Queue(-1)
        self.stop_worker = False
        self.worker_thread = Thread(target=self._process_queue, daemon=True)
        self.worker_thread.start()
        logger_mp.info(f"==> LeRobotConverter ready (repo_id={self.repo_id}, root={self.root})")

    # ---- public API -------------------------------------------------------
    def enqueue(self, episode_dir, ready_fn=None):
        """Queue an episode for conversion. ``ready_fn`` (e.g. recorder.is_ready)
        is polled until True so we only read a fully-flushed data.json."""
        self.item_queue.put((episode_dir, ready_fn))

    def close(self):
        """Drain the queue, finalize the dataset, stop the worker."""
        self.item_queue.join()
        self.stop_worker = True
        self.worker_thread.join()
        if self.dataset is not None:
            try:
                self.dataset.finalize()
                logger_mp.info(f"==> LeRobot dataset finalized at {self.root}")
            except Exception as e:
                logger_mp.error(f"Failed to finalize LeRobot dataset: {e}")

    # ---- worker -----------------------------------------------------------
    def _process_queue(self):
        while not self.stop_worker or not self.item_queue.empty():
            try:
                episode_dir, ready_fn = self.item_queue.get(timeout=1)
            except Empty:
                continue
            try:
                if ready_fn is not None:
                    deadline = time.time() + 120
                    while not ready_fn() and time.time() < deadline:
                        time.sleep(0.05)
                self.convert_episode(episode_dir)
            except Exception as e:
                import traceback
                logger_mp.error(f"Failed to convert episode {episode_dir}: {e}\n{traceback.format_exc()}")
            finally:
                self.item_queue.task_done()

    # ---- conversion -------------------------------------------------------
    def convert_episode(self, episode_dir):
        import cv2
        json_path = os.path.join(episode_dir, "data.json")
        if not os.path.exists(json_path):
            logger_mp.warning(f"No data.json in {episode_dir}, skip.")
            return
        with open(json_path, "r", encoding="utf-8") as f:
            episode = json.load(f)

        data = episode.get("data", [])
        if not data:
            logger_mp.warning(f"Empty episode {episode_dir}, skip.")
            return
        task = (episode.get("text") or {}).get("goal") or "task"

        # camera keys present, ordered, mapped to lerobot names per the real config
        present = data[0].get("colors") or {}
        cmap = self.camera_map or infer_camera_map(present.keys())
        color_keys = [k for k in cmap if k in present]
        cam_names = {k: cmap[k] for k in color_keys}

        # infer state parts/motors if robot type unknown
        parts = self.parts or [p for p in
                               ["left_arm.qpos", "right_arm.qpos", "left_ee.qpos", "right_ee.qpos", "body.qpos"]
                               if self._get_part(data[0].get("states", {}), p)]

        self._ensure_dataset(episode_dir, parts, color_keys, cam_names)

        last_imgs = {}
        n = 0
        for frame in data:
            lr_frame = {
                "observation.state": self._vec(frame.get("states", {}), parts),
                "action": self._vec(frame.get("actions", {}), parts),
                "task": task,
            }
            colors = frame.get("colors") or {}
            for ck in color_keys:
                rel = colors.get(ck)
                img = None
                if rel:
                    img_bgr = cv2.imread(os.path.join(episode_dir, rel))
                    if img_bgr is not None:
                        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                if img is None:
                    img = last_imgs.get(ck)        # reuse last good frame if missing
                if img is None:
                    continue
                last_imgs[ck] = img
                lr_frame[f"observation.images.{cam_names[ck]}"] = img
            self.dataset.add_frame(lr_frame)
            n += 1
        self.dataset.save_episode()
        logger_mp.info(f"==> Converted {os.path.basename(episode_dir)} -> LeRobot ({n} frames)")

    # ---- helpers ----------------------------------------------------------
    @staticmethod
    def _get_part(section, dotted):
        head, _, tail = dotted.partition(".")
        val = (section.get(head) or {}).get(tail or "qpos")
        return val if val else None

    def _vec(self, section, parts):
        out = []
        for p in parts:
            v = self._get_part(section, p) or []
            out.extend(v if isinstance(v, (list, tuple)) else [v])
        return np.asarray(out, dtype=np.float32)

    def _build_features(self, episode_dir, parts, color_keys, cam_names):
        import cv2
        dim = len(self._vec_template(episode_dir, parts))
        names = self.motors if (self.motors and len(self.motors) == dim) else [f"motor_{i}" for i in range(dim)]
        features = {
            "observation.state": {"dtype": "float32", "shape": (dim,), "names": names},
            "action": {"dtype": "float32", "shape": (dim,), "names": names},
        }
        # image shape from first available image
        with open(os.path.join(episode_dir, "data.json"), "r", encoding="utf-8") as f:
            first = json.load(f)["data"][0]
        for ck in color_keys:
            rel = (first.get("colors") or {}).get(ck)
            img = cv2.imread(os.path.join(episode_dir, rel)) if rel else None
            h, w = (img.shape[0], img.shape[1]) if img is not None else (480, 640)
            features[f"observation.images.{cam_names[ck]}"] = {
                "dtype": "video" if self.use_videos else "image",
                "shape": (h, w, 3),
                "names": ["height", "width", "channel"],
            }
        return features

    def _vec_template(self, episode_dir, parts):
        with open(os.path.join(episode_dir, "data.json"), "r", encoding="utf-8") as f:
            first = json.load(f)["data"][0]
        return self._vec(first.get("states", {}), parts)

    def _ensure_dataset(self, episode_dir, parts, color_keys, cam_names):
        if self.dataset is not None:
            return
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        self._lerobot = LeRobotDataset
        meta_info = os.path.join(self.root, "meta", "info.json")
        if os.path.exists(meta_info):
            logger_mp.info(f"==> Resuming existing LeRobot dataset at {self.root}")
            self.dataset = LeRobotDataset.resume(repo_id=self.repo_id, root=self.root)
        else:
            features = self._build_features(episode_dir, parts, color_keys, cam_names)
            self.dataset = LeRobotDataset.create(
                repo_id=self.repo_id, fps=self.fps, features=features,
                root=self.root, robot_type=self.robot_type, use_videos=self.use_videos,
            )
            logger_mp.info(f"==> Created LeRobot dataset (dim={features['observation.state']['shape'][0]}, "
                           f"cameras={list(cam_names.values())})")


class SubprocessConvertManager:
    """Runs in the teleop (tv) env. Does NOT import lerobot. After each episode is
    saved it serializes conversions through a background worker that launches this
    module's CLI under a separate, lerobot-capable Python interpreter."""

    def __init__(self, lerobot_python, repo_id, root, arm="G1_29", ee="dex1",
                 frequency=30.0, use_videos=True,
                 head_binocular=None, left_wrist=False, right_wrist=False):
        self.lerobot_python = lerobot_python
        self.repo_id = repo_id
        self.root = root
        self.arm, self.ee = arm, ee
        self.frequency = frequency
        self.use_videos = use_videos
        self.head_binocular = head_binocular     # None -> let CLI infer from data.json
        self.left_wrist = left_wrist
        self.right_wrist = right_wrist
        self.script = os.path.abspath(__file__)
        self.queue = Queue(-1)
        self.stop_worker = False
        self.worker_thread = Thread(target=self._run, daemon=True)
        self.worker_thread.start()
        logger_mp.info(f"==> SubprocessConvertManager ready (python={lerobot_python}, root={root})")

    def enqueue(self, episode_dir, ready_fn=None):
        self.queue.put((episode_dir, ready_fn))

    def _run(self):
        while not self.stop_worker or not self.queue.empty():
            try:
                episode_dir, ready_fn = self.queue.get(timeout=1)
            except Empty:
                continue
            try:
                if ready_fn is not None:
                    deadline = time.time() + 120
                    while not ready_fn() and time.time() < deadline:
                        time.sleep(0.05)
                cmd = [self.lerobot_python, self.script,
                       "--episode", episode_dir,
                       "--repo-id", self.repo_id, "--root", self.root,
                       "--arm", self.arm, "--ee", self.ee,
                       "--frequency", str(self.frequency)]
                if not self.use_videos:
                    cmd.append("--no-videos")
                if self.head_binocular is not None:
                    cmd.append("--head-binocular" if self.head_binocular else "--mono-head")
                    if self.left_wrist:
                        cmd.append("--left-wrist")
                    if self.right_wrist:
                        cmd.append("--right-wrist")
                logger_mp.info(f"==> Converting {os.path.basename(episode_dir)} to LeRobot (subprocess)...")
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    logger_mp.error(f"LeRobot conversion failed (rc={proc.returncode}):\n{proc.stderr[-2000:]}")
                else:
                    logger_mp.info(f"==> LeRobot conversion done: {os.path.basename(episode_dir)}")
            except Exception as e:
                logger_mp.error(f"SubprocessConvertManager error for {episode_dir}: {e}")
            finally:
                self.queue.task_done()

    def close(self):
        self.queue.join()
        self.stop_worker = True
        self.worker_thread.join()


# ---- offline / single-episode CLI -----------------------------------------
def _main():
    import argparse
    parser = argparse.ArgumentParser(description="Convert EpisodeWriter JSON episodes to a LeRobot dataset.")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--raw-dir", help="Task dir containing episode_XXXX folders (convert all).")
    g.add_argument("--episode", help="A single episode_XXXX dir (resume-append one episode).")
    parser.add_argument("--repo-id", default=None, help="LeRobot repo id (default unitree/<task name>).")
    parser.add_argument("--root", default=None, help="Output dataset dir (default <task_dir>_lerobot).")
    parser.add_argument("--arm", default="G1_29")
    parser.add_argument("--ee", default="dex1")
    parser.add_argument("--frequency", type=float, default=30.0)
    parser.add_argument("--no-videos", action="store_true", help="Store images instead of videos.")
    # Camera setup -> correct LeRobot camera names. If omitted, inferred from the
    # color_X keys present in data.json.
    parser.add_argument("--head-binocular", dest="head_binocular", action="store_true", default=None,
                        help="Head camera is binocular (color_0/1 = head left/right).")
    parser.add_argument("--mono-head", dest="head_binocular", action="store_false",
                        help="Head camera is mono (color_0 = single head image).")
    parser.add_argument("--left-wrist", action="store_true", help="Left wrist camera was enabled.")
    parser.add_argument("--right-wrist", action="store_true", help="Right wrist camera was enabled.")
    args = parser.parse_args()

    if args.episode:
        episode_dir = os.path.abspath(args.episode.rstrip("/"))
        task_dir = os.path.dirname(episode_dir)
        episode_dirs = [episode_dir]
    else:
        task_dir = os.path.abspath(args.raw_dir.rstrip("/"))
        episode_dirs = [os.path.join(task_dir, d) for d in sorted(os.listdir(task_dir))
                        if d.startswith("episode_") and os.path.isdir(os.path.join(task_dir, d))]
    task_name = os.path.basename(task_dir)
    repo_id = args.repo_id or f"unitree/{task_name}"
    root = args.root or (task_dir + "_lerobot")

    if not episode_dirs:
        logger_mp.error(f"No episode_XXXX folders found.")
        return

    # explicit camera map only when the head type is specified; else infer per episode
    camera_map = None
    if args.head_binocular is not None:
        camera_map = camera_map_from_config(args.head_binocular, args.left_wrist, args.right_wrist)

    converter = LeRobotConverter(
        repo_id=repo_id, root=root, fps=args.frequency,
        robot_type=robot_type_for(args.arm, args.ee), use_videos=not args.no_videos,
        camera_map=camera_map,
    )
    for d in episode_dirs:
        converter.convert_episode(d)
    converter.close()
    logger_mp.info(f"==> Done. LeRobot dataset at {root}")


if __name__ == "__main__":
    _main()
