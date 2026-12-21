"""Synthetic tests for time alignment, class semantics and isolation."""

from dataclasses import replace
from math import radians

import numpy as np
import pytest
import torch
from PIL import Image

from driving.dataset import DrivingDataset, make_loader
from driving.trajectory import Observation
from driving.windows import WindowConfig, build_window, valid_anchors
from scripts.prepare_windows import check_identities

CFG = WindowConfig(2.0, 2.0, 4, 0.25, 0.65, 2, 1.0, 10.0, 1.0)


def observations(n: int = 9) -> list[Observation]:
    return [
        Observation(
            "scene",
            f"s{i}",
            f"c{i}",
            f"p{i}",
            f"{i}.jpg",
            i * 500000 + 35000,
            i * 500000,
            i * 500000,
            float(i),
            0.0,
            0.0,
        )
        for i in range(n)
    ]


def test_window_boundaries_and_stride() -> None:
    rows = observations(40)
    assert list(valid_anchors(rows, CFG)) == list(range(4, 36))
    assert list(valid_anchors(rows[:8], CFG)) == []
    with pytest.raises(ValueError, match="Incomplete"):
        build_window(rows, 3, CFG)
    w = build_window(rows, 4, CFG)
    assert w.anchor_token == "s4"
    assert w.camera_tokens == ("c0", "c1", "c2", "c3", "c4")
    np.testing.assert_allclose(w.state, [[2, 0, 0, 0.5]] * 4)
    assert (w.longitudinal, w.lateral) == (1, 1)


def test_future_changes_both_labels_but_no_inputs() -> None:
    rows = observations()
    first = build_window(rows, 4, CFG)
    for i in range(5, 9):
        rows[i] = replace(
            rows[i],
            x_m=4 + (i - 4) * 2.0,
            yaw_rad=radians(6 * (i - 4)),
            filename="future.jpg",
            camera_token=f"future-{i}",
        )
    second = build_window(rows, 4, CFG)
    assert (first.longitudinal, first.lateral) == (1, 1)
    assert (second.longitudinal, second.lateral) == (0, 0)
    assert replace(second, longitudinal=1, lateral=1) == first


@pytest.mark.parametrize(
    "speed,yaw,labels",
    [
        (3, 11, (0, 0)),
        (1, -11, (2, 2)),
        (2.99, -9, (1, 1)),
        (0.1, 30, (2, 1)),
    ],
)
def test_label_direction_and_low_motion_policy(speed: float, yaw: float, labels: tuple) -> None:
    rows = observations()
    for i in range(5, 9):
        rows[i] = replace(rows[i], x_m=4 + (i - 4) * speed * 0.5, yaw_rad=radians(yaw))
    window = build_window(rows, 4, CFG)
    assert (window.longitudinal, window.lateral) == labels


def test_angle_wrap_does_not_trigger_false_turn() -> None:
    rows = [
        replace(r, yaw_rad=radians(179 if i <= 4 else -178)) for i, r in enumerate(observations())
    ]
    assert build_window(rows, 4, CFG).lateral == 1


def test_actual_timestamps_control_features_and_eligibility() -> None:
    rows = observations()
    rows[4] = replace(rows[4], camera_us=1950000, pose_us=1950000, yaw_rad=radians(4))
    assert list(valid_anchors(rows, CFG)) == [4]
    w = build_window(rows, 4, CFG)
    np.testing.assert_allclose(
        w.state[-1], [1 / 0.45, radians(4), radians(4) / 0.45, 0.45], rtol=1e-6
    )
    rows[4] = replace(rows[4], camera_us=1800000, pose_us=1800000)
    assert list(valid_anchors(rows, CFG)) == []
    assert list(valid_anchors(observations(), replace(CFG, future_seconds=3))) == []


def test_scene_and_identity_leaks_fail_closed() -> None:
    rows = observations()
    other = replace(rows[-1], scene="other")
    with pytest.raises(ValueError, match="Repeated"):
        check_identities({"scene": rows, "other": [other]})
    rows[-1] = other
    with pytest.raises(ValueError, match="one scene"):
        list(valid_anchors(rows, CFG))
    with pytest.raises(ValueError, match="Cross-scene"):
        build_window(rows, 4, CFG)


def test_loader_reads_only_historical_images(tmp_path) -> None:
    row = build_window(observations(), 4, CFG)
    for name in row.filenames:
        Image.new("RGB", (3, 2)).save(tmp_path / name)
    ds = DrivingDataset(
        [row] * 3, tmp_path, lambda im: torch.from_numpy(np.array(im)).permute(2, 0, 1)
    )
    batches = list(make_loader(ds, 2, shuffle=False, seed=42))
    assert batches[0]["images"].shape == (2, 5, 3, 2, 3)
    assert batches[0]["state"].shape == (2, 4, 4)
    assert batches[0]["state"].dtype == torch.float32
    assert batches[1]["longitudinal"].shape == batches[1]["lateral"].shape == (1,)
    assert batches[0]["lateral"].dtype == torch.long


def test_seeded_shuffle() -> None:
    row = build_window(observations(), 4, CFG)
    ds = DrivingDataset([replace(row, longitudinal=i % 3) for i in range(12)])

    def epoch() -> list[int]:
        return torch.cat(
            [b["longitudinal"] for b in make_loader(ds, 5, shuffle=True, seed=7)]
        ).tolist()

    assert epoch() == epoch()
