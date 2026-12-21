"""Audit training camera/pose joins and plot one training scene from nuScenes mini."""

import argparse
import csv
import json
import tomllib
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np
from nuscenes.nuscenes import NuScenes

from driving.splits import validate_split
from driving.trajectory import Motion, Observation, motion, read_scene

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_scene(rows: list[Observation], xy: np.ndarray, m: Motion, path: Path) -> None:
    """Show an equal-scale path and synchronized speed and heading profiles."""
    pos = xy - xy[0]
    t = np.r_[0.0, m.dt_s.cumsum()]
    turn = np.degrees(np.r_[0.0, m.delta_yaw_rad.cumsum()])
    ink, muted, grid = "#132C40", "#4B6073", "#E0E8EE"
    blue, teal = "#2264B0", "#007D72"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": grid,
        }
    )
    fig = plt.figure(figsize=(10.6, 5.65), facecolor="white")
    fig.text(0.065, 0.924, "Ego motion", fontsize=20, weight="bold")
    fig.text(
        0.065,
        0.866,
        f"nuScenes mini   /   {rows[0].scene}   /   CAM_FRONT   /   "
        f"{len(rows)} keyframes   /   {t[-1]:.2f} s   /   {m.distance_m.sum():.2f} m",
        color=muted,
        fontsize=11,
    )
    spec = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.965,
        top=0.745,
        bottom=0.145,
        width_ratios=[0.82, 1.25],
        hspace=0.69,
        wspace=0.37,
    )
    route = fig.add_subplot(spec[:, 0])
    speed = fig.add_subplot(spec[0, 1])
    angle = fig.add_subplot(spec[1, 1], sharex=speed)
    for ax, title in [
        (route, "Path from the first pose"),
        (speed, "Speed  (m/s)"),
        (angle, "Heading change since start  (°)"),
    ]:
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        ax.grid(color=grid, lw=0.75)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    route.set_xlabel("Δx  (m)")
    route.set_ylabel("Δy  (m)")
    route.set_aspect("equal", adjustable="datalim")
    route.plot(*pos.T, color=blue, linewidth=2.0)
    route.scatter(*pos.T, c=blue, s=18, edgecolors="white", linewidths=0.55, zorder=3)
    route.set_xlim(pos[:, 0].min() - 10, pos[:, 0].max() + 10, auto=True)
    route.set_ylim(pos[:, 1].min() - 10, pos[:, 1].max() + 10, auto=True)
    if np.ptp(pos, axis=0).max() > 2:
        for i, label in [(0, "Start"), (-1, "End")]:
            route.scatter(*pos[i], c=ink, s=50, edgecolors="white", zorder=5)
            route.annotate(
                label,
                pos[i],
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                weight="bold",
                fontsize=9,
            )
    speed.plot(t[1:], m.speed_mps, ".-", color=blue, lw=2, ms=5)
    speed.set_ylim(bottom=0)
    angle.plot(t, turn, ".-", color=teal, lw=2, ms=5)
    angle.set_xlabel("Time from first camera frame  (s)")
    angle.set_xlim(0, np.ceil(t[-1]))
    fig.text(
        0.065,
        0.034,
        "Each dot is a sample. Speed uses the preceding interval. Positive heading change is counterclockwise.",
        fontsize=9,
        color=muted,
    )
    fig.savefig(path, dpi=165)
    plt.close(fig)


def inspect(rows: list[Observation], out: Path, plot: bool) -> dict:
    name = rows[0].scene
    xy = np.array([(r.x_m, r.y_m) for r in rows])
    times = np.array([r.pose_us for r in rows])
    yaw = np.array([r.yaw_rad for r in rows])
    offsets = np.array([r.camera_us - r.sample_us for r in rows]) / 1000
    m = motion(times, xy, yaw)
    with (out / f"{name}.csv").open("w", newline="") as file:
        extra = [
            "elapsed_s",
            "camera_minus_sample_ms",
            "dt_s",
            "distance_m",
            "speed_mps",
            "delta_yaw_rad",
            "yaw_rate_rad_s",
        ]
        writer = csv.DictWriter(file, fieldnames=[*asdict(rows[0]), *extra])
        writer.writeheader()
        for i, row in enumerate(rows):
            values = asdict(row)
            values.update(
                elapsed_s=(row.pose_us - rows[0].pose_us) / 1e6, camera_minus_sample_ms=offsets[i]
            )
            if i:
                values.update({key: getattr(m, key)[i - 1] for key in extra[2:]})
            writer.writerow(values)
    if plot:
        plot_scene(rows, xy, m, out / f"{name}.png")
    return {
        "scene": name,
        "keyframes": len(rows),
        "duration_s": round(m.dt_s.sum(), 6),
        "distance_m": round(m.distance_m.sum(), 6),
        "dt_s_range": [m.dt_s.min(), m.dt_s.max()],
        "camera_minus_sample_ms_range": [offsets.min(), offsets.max()],
        "net_heading_deg": round(np.degrees(m.delta_yaw_rad.sum()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="scene-1094", help="Training scene to plot")
    args = parser.parse_args()
    config = tomllib.loads(Path("configs/local.toml").read_text())
    groups = tomllib.loads(Path("configs/mini_split.toml").read_text())
    if args.scene not in groups["train"]:
        parser.error("Only training scenes are available for exploration")
    db = NuScenes(version=config["dataset"], dataroot="data/raw/nuscenes", verbose=False)
    assignment = validate_split(db.scene, groups)
    out = Path("results/trajectories")
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for scene in db.scene:
        if assignment[scene["name"]] == "train":
            rows = read_scene(db, scene, config["camera"])
            summary.append(inspect(rows, out, scene["name"] == args.scene))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
