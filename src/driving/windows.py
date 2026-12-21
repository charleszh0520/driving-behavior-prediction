"""Construct causal state sequences and two motion-derived targets within one scene."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import isfinite, radians

import numpy as np

from driving.trajectory import Motion, Observation, motion

LONGITUDINAL = ("accelerate", "maintain", "decelerate")
LATERAL = ("left", "straight", "right")
STATE_COLUMNS = ("speed_mps", "relative_heading_rad", "yaw_rate_rad_s", "dt_s")


@dataclass(frozen=True)
class WindowConfig:
    history_seconds: float
    future_seconds: float
    steps_per_side: int
    tolerance_s: float
    max_gap_s: float
    speed_average_steps: int
    speed_change_mps: float
    turn_deg: float
    min_turn_distance_m: float

    @classmethod
    def from_config(cls, config: dict) -> "WindowConfig":
        return cls(config["history_seconds"], config["future_seconds"], **config["windows"])

    def __post_init__(self) -> None:
        if not isinstance(self.steps_per_side, int) or not isinstance(
            self.speed_average_steps, int
        ):
            raise TypeError("Window lengths must be integers")
        if not 1 <= self.speed_average_steps <= self.steps_per_side:
            raise ValueError("Speed averaging must fit inside each side")
        if not all(
            isfinite(v) and v > 0
            for v in (
                self.history_seconds,
                self.future_seconds,
                self.max_gap_s,
                self.speed_change_mps,
                self.turn_deg,
                self.min_turn_distance_m,
            )
        ) or not 0 <= self.tolerance_s < min(self.history_seconds, self.future_seconds):
            raise ValueError("Invalid time or label threshold")


@dataclass(frozen=True)
class Window:
    scene: str
    anchor_token: str
    camera_tokens: tuple[str, ...]
    filenames: tuple[str, ...]
    state: list[list[float]]
    longitudinal: int
    lateral: int


def valid_anchors(rows: Sequence[Observation], cfg: WindowConfig) -> Iterator[int]:
    """Use only timestamps for eligibility. An anchor is the final observed frame."""
    if not rows:
        return
    if any(r.scene != rows[0].scene or r.camera_us != r.pose_us for r in rows):
        raise ValueError("Expected aligned observations from one scene")
    times = np.array([r.camera_us for r in rows], dtype=np.int64)
    gaps = np.diff(times)
    if (gaps <= 0).any():
        raise ValueError("Expected strictly increasing timestamps")
    k = cfg.steps_per_side
    for i in range(k, len(rows) - k):
        if gaps[i - k : i + k].max() > cfg.max_gap_s * 1e6:
            continue
        past = times[i] - times[i - k]
        future = times[i + k] - times[i]
        if (
            abs(past - cfg.history_seconds * 1e6) <= cfg.tolerance_s * 1e6
            and abs(future - cfg.future_seconds * 1e6) <= cfg.tolerance_s * 1e6
        ):
            yield i


def _motion(rows: Sequence[Observation]) -> Motion:
    return motion(
        np.array([r.pose_us for r in rows]),
        np.array([(r.x_m, r.y_m) for r in rows]),
        np.array([r.yaw_rad for r in rows]),
    )


def state_features(past: Motion) -> np.ndarray:
    """One feature vector per backward interval, in STATE_COLUMNS order."""
    return np.column_stack(
        (past.speed_mps, np.cumsum(past.delta_yaw_rad), past.yaw_rate_rad_s, past.dt_s)
    ).astype(np.float32)


def behavior_labels(past: Motion, future: Motion, cfg: WindowConfig) -> tuple[int, int]:
    """Compare terminal speeds and integrate signed heading over the forecast only."""
    n = cfg.speed_average_steps

    def terminal_speed(side: Motion) -> float:
        return float(side.distance_m[-n:].sum() / side.dt_s[-n:].sum())

    dv = terminal_speed(future) - terminal_speed(past)
    longitudinal = 1
    if dv >= cfg.speed_change_mps:
        longitudinal = 0
    elif dv <= -cfg.speed_change_mps:
        longitudinal = 2

    yaw = future.delta_yaw_rad.sum()
    lateral = 1
    if future.distance_m.sum() >= cfg.min_turn_distance_m:
        if yaw >= radians(cfg.turn_deg):
            lateral = 0
        elif yaw <= -radians(cfg.turn_deg):
            lateral = 2
    return longitudinal, lateral


def build_window(rows: Sequence[Observation], i: int, cfg: WindowConfig) -> Window:
    """Build one example at an index produced by valid_anchors."""
    k = cfg.steps_per_side
    if i < k or i + k >= len(rows):
        raise ValueError("Incomplete context")
    history = rows[i - k : i + 1]
    forecast = rows[i : i + k + 1]
    if any(row.scene != rows[i].scene for row in (*history, *forecast)):
        raise ValueError("Cross-scene window")
    past = _motion(history)
    state = state_features(past)
    longitudinal, lateral = behavior_labels(past, _motion(forecast), cfg)
    return Window(
        scene=rows[i].scene,
        anchor_token=rows[i].sample_token,
        camera_tokens=tuple(r.camera_token for r in history),
        filenames=tuple(r.filename for r in history),
        state=state.tolist(),
        longitudinal=longitudinal,
        lateral=lateral,
    )
