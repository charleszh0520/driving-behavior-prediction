"""Time-aligned front camera poses and causal motion between observations."""

from dataclasses import dataclass
from math import atan2
from typing import TYPE_CHECKING

import numpy as np
from pyquaternion import Quaternion

if TYPE_CHECKING:
    from nuscenes.nuscenes import NuScenes


@dataclass(frozen=True)
class Observation:
    scene: str
    sample_token: str
    camera_token: str
    pose_token: str
    filename: str
    sample_us: int
    camera_us: int
    pose_us: int
    x_m: float
    y_m: float
    yaw_rad: float


@dataclass(frozen=True)
class Motion:
    """Row i describes the interval ending at observation i + 1."""

    dt_s: np.ndarray
    distance_m: np.ndarray
    speed_mps: np.ndarray
    delta_yaw_rad: np.ndarray
    yaw_rate_rad_s: np.ndarray


def heading(rotation: list[float]) -> float:
    """Project the ego x-axis into the map plane. nuScenes uses [w, x, y, z]."""
    forward = Quaternion(rotation).rotation_matrix[:, 0]
    return atan2(forward[1], forward[0])


def read_scene(db: "NuScenes", scene: dict, channel: str = "CAM_FRONT") -> list[Observation]:
    """Walk sample.next, never the sensor sweep chain, within one scene."""
    token = scene["first_sample_token"]
    rows = []
    seen = set()
    while token:
        if token in seen:
            raise ValueError("Cycle in the sample chain")
        seen.add(token)
        sample = db.get("sample", token)
        if sample["scene_token"] != scene["token"]:
            raise ValueError("Sample belongs to a different scene")
        camera = db.get("sample_data", sample["data"][channel])
        if (
            camera["sample_token"] != token
            or not camera["is_key_frame"]
            or camera["channel"] != channel
        ):
            raise ValueError("Camera keyframe does not match the sample")
        pose = db.get("ego_pose", camera["ego_pose_token"])
        if pose["timestamp"] != camera["timestamp"]:
            raise ValueError("Pose and camera timestamps differ")
        if rows and (
            sample["timestamp"] <= rows[-1].sample_us or camera["timestamp"] <= rows[-1].camera_us
        ):
            raise ValueError("Non-increasing sample or camera timestamp")
        x, y, _ = pose["translation"]
        rows.append(
            Observation(
                scene["name"],
                token,
                camera["token"],
                pose["token"],
                camera["filename"],
                sample["timestamp"],
                camera["timestamp"],
                pose["timestamp"],
                x,
                y,
                heading(pose["rotation"]),
            )
        )
        token = sample["next"]
    if (
        not rows
        or len(rows) != scene["nbr_samples"]
        or rows[-1].sample_token != scene["last_sample_token"]
    ):
        raise ValueError("Incomplete scene")
    return rows


def motion(times_us: np.ndarray, xy_m: np.ndarray, yaw_rad: np.ndarray) -> Motion:
    """Derive N-1 intervals from N poses. No centered differences or future fills."""
    times = np.asarray(times_us)
    xy = np.asarray(xy_m, dtype=np.float64)
    yaw = np.asarray(yaw_rad, dtype=np.float64)
    n = times.size
    if n < 2 or times.shape != (n,) or xy.shape != (n, 2) or yaw.shape != (n,):
        raise ValueError("Expected timestamps [N], positions [N, 2], yaw [N] with N >= 2")
    if not np.issubdtype(times.dtype, np.integer):
        raise ValueError("Expected integer microseconds")
    if not np.isfinite(xy).all() or not np.isfinite(yaw).all():
        raise ValueError("Invalid pose value")
    dt = np.diff(times.astype(np.int64)) / 1_000_000
    if np.any(dt <= 0):
        raise ValueError("Expected strictly increasing timestamps")
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    raw_delta = np.diff(yaw)
    delta = np.arctan2(np.sin(raw_delta), np.cos(raw_delta))
    return Motion(dt, distance, distance / dt, delta, delta / dt)
