from math import sqrt

import numpy as np
import pytest

from driving.trajectory import heading, motion, read_scene


def test_heading_projects_forward_axis() -> None:
    assert heading([1, 0, 0, 0]) == pytest.approx(0)
    assert heading([sqrt(0.5), 0, 0, sqrt(0.5)]) == pytest.approx(np.pi / 2)


def test_irregular_clock_and_heading_wrap() -> None:
    t = np.array([0, 500000, 750000], dtype=np.int64) + 1535489296012404
    xy = np.array([[0, 0], [3, 4], [3, 4]])
    m = motion(t, xy, np.radians([179, -179, 178]))
    np.testing.assert_allclose(m.speed_mps, [10, 0])
    np.testing.assert_allclose(np.degrees(m.delta_yaw_rad), [2, -3])
    np.testing.assert_allclose(np.degrees(m.yaw_rate_rad_s), [4, -12])


def test_later_observations_do_not_change_previous_speed_or_yaw() -> None:
    t = np.array([0, 500000, 1000000])
    positions = np.array([[1, 2], [2, 2], [300, 800]])
    yaw = np.array([0.1, 0.3, -2.0])
    prefix = motion(t[:2], positions[:2], yaw[:2])
    full = motion(t, positions, yaw)
    np.testing.assert_allclose(full.speed_mps[:1], prefix.speed_mps)
    np.testing.assert_allclose(full.yaw_rate_rad_s[:1], prefix.yaw_rate_rad_s)


@pytest.mark.parametrize("times", [[1, 1], [2, 1], [0.0, 0.5]])
def test_bad_clock(times: list) -> None:
    with pytest.raises(ValueError):
        motion(np.array(times), np.zeros((2, 2)), np.zeros(2))


class TinyDB:
    def __init__(self) -> None:
        self.records = {
            ("sample", "s"): {
                "scene_token": "a",
                "data": {"CAM_FRONT": "img"},
                "timestamp": 35_000,
                "next": "",
            },
            ("sample_data", "img"): {
                "token": "img",
                "sample_token": "s",
                "is_key_frame": True,
                "channel": "CAM_FRONT",
                "ego_pose_token": "p",
                "timestamp": 1_000,
                "filename": "front.jpg",
                "next": "sweep",
            },
            ("ego_pose", "p"): {
                "token": "p",
                "translation": [2, 3, 0],
                "rotation": [1, 0, 0, 0],
                "timestamp": 1_000,
            },
        }

    def get(self, table: str, token: str) -> dict:
        return self.records[table, token]


SCENE = {
    "name": "demo",
    "token": "a",
    "first_sample_token": "s",
    "last_sample_token": "s",
    "nbr_samples": 1,
}


def test_join_uses_pose_token_and_camera_clock() -> None:
    (row,) = read_scene(TinyDB(), SCENE)
    assert row.pose_token == "p"
    assert row.pose_us == row.camera_us != row.sample_us


@pytest.mark.parametrize(
    "table,key,field,value",
    [
        ("sample", "s", "next", "s"),
        ("sample", "s", "scene_token", "b"),
        ("sample_data", "img", "is_key_frame", False),
        ("ego_pose", "p", "timestamp", 1_001),
    ],
)
def test_reject_broken_joins(table: str, key: str, field: str, value: object) -> None:
    db = TinyDB()
    db.records[table, key][field] = value
    with pytest.raises(ValueError):
        read_scene(db, SCENE)
