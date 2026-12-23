"""AV2 matching, no source leakage, complementary draws and clustered uncertainty."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from driving.av2 import blocks, distance_m, observations, pair_logs, validation_blocks
from driving.factorial import effects, fixed_f1, matched_draws, paired_intervals, per_log_confusion
from driving.metrics import classification_metrics
from driving.state import CLASSES
from driving.windows import Window


def block(scene, long=1, lat=1):
    return [
        Window(
            scene,
            f"{scene}/{i}",
            tuple(f"{scene}/{j}" for j in range(i, i + 5)),
            (),
            [[0.0, 0.0, 0.0, 0.5]] * 4,
            long,
            lat,
        )
        for i in range(4)
    ]


def record(city, x):
    return {
        "city": city,
        "series": [
            {"ns": 123456789012345678, "xyz": [x, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]}
        ],
    }


def test_exact_camera_identity_and_pose():
    (row,) = observations("log", record("PIT", 12.5))
    assert row.camera_us == row.pose_us == 123456789012345
    assert row.filename == "log/123456789012345678.jpg"
    assert row.x_m == 12.5 and row.yaw_rad == 0


def test_contiguous_histories_required():
    rows = block("a")
    assert len(list(blocks(rows, 4))) == 1
    rows[1] = replace(rows[1], camera_tokens=rows[0].camera_tokens)
    assert not list(blocks(rows, 4))


def test_pairing_and_validation_are_grouped_by_source():
    cfg = {"block_windows": 4, "joint_pairs": [[1, 1]], "salt": "trial", "validation_logs": 1}
    table = {"a": record("PIT", 0), "b": record("MIA", 0), "c": record("PIT", 200)}
    windows = {k: block(k) for k in table}
    p = pair_logs(table, windows, cfg)
    assert [b[0].scene for b in p[0]] == ["a", "c"]
    with pytest.raises(ValueError, match="Insufficient"):
        pair_logs(table, windows, {**cfg, "joint_pairs": [[1, 1], [1, 1]]})
    with pytest.raises(ValueError, match="Shared"):
        validation_blocks(table, windows, {"a": table["a"]}, cfg)
    assert np.isinf(distance_m(table["a"], table["b"]))
    valid = validation_blocks(table, windows, {"d": record("PIT", 99)}, cfg)
    assert valid[0][0].scene == "b"
    windows["b"] = block("b", 2, 2)
    assert validation_blocks(table, windows, {"d": record("PIT", 99)}, cfg)[0][0].scene == "b"


def test_equal_marginal_inclusion_and_joint_counts():
    pairs = [[block("a"), block("b")], [block("c", 0, 2), block("d", 0, 2)]]
    draws = list(matched_draws(pairs, 12, 42))
    for groups in draws:
        assert len({w.scene for w in groups["low"]}) == 2
        assert len({w.scene for w in groups["high"]}) == 4
        assert len(groups["low"]) == len(groups["high"]) == 8
        assert [(w.longitudinal, w.lateral) for w in groups["low"]] == [
            (w.longitudinal, w.lateral) for w in groups["high"]
        ]
    for k in ("low", "high"):
        freq = Counter(w.anchor_token for groups in draws for w in groups[k])
        assert len(freq) == 16 and set(freq.values()) == {6}
    with pytest.raises(ValueError, match="even"):
        list(matched_draws(pairs, 3, 1))
    with pytest.raises(ValueError, match="distinct"):
        list(matched_draws(pairs + pairs, 2, 1))
    with pytest.raises(ValueError, match="joint"):
        list(matched_draws([[block("a"), block("b", 1, 0)]], 2, 1))


def test_interaction_does_not_require_positive_high_lift():
    result = effects(
        {
            "low_state": 0.6,
            "low_fused": 0.3,
            "high_state": 0.7,
            "high_fused": 0.6,
            "low_blank": 0.5,
            "high_blank": 0.6,
        }
    )
    assert result["interaction"] == pytest.approx(0.2)
    assert result["high_lift"] < 0


def test_resample_entire_logs_and_keep_missing_classes():
    rows = block("a") + block("b", 2, 0)
    tables = per_log_confusion(rows, [[1] * 8, [2] * 8], "longitudinal")
    assert tables.shape == (2, 2, 3, 3)
    assert tables[0, 0, 1, 1] == tables[1, 1, 2, 2] == 4
    assert fixed_f1(tables)[0, 0] == pytest.approx(1 / 3)
    assert fixed_f1(tables)[1, 0] == 0
    cell = {
        "predictions": {h: [1] * 8 for h in CLASSES},
        "metrics": {
            h: classification_metrics([getattr(w, h) for w in rows], [1] * 8, names)
            for h, names in CLASSES.items()
        },
    }
    conditions = {
        f"{level}_{mode}": cell for level in ("low", "high") for mode in ("state", "fused", "blank")
    }
    res = paired_intervals(rows, [{"conditions": conditions}], repeats=100)
    for h in CLASSES:
        assert res[h]["interaction"] == {"estimate": 0, "interval": [0.0, 0.0]}
        assert res[h]["low_fused"]["interval"][1] == pytest.approx(1 / 3)


def test_proximity_groups_include_transitive_neighbors():
    from driving.av2 import spatial_groups

    records = {
        "a": record("PIT", 0),
        "b": record("PIT", 70),
        "c": record("PIT", 150),
        "d": record("MIA", 70),
        "e": record("PIT", 250),
    }
    groups = spatial_groups(records)
    assert len(set(groups.values())) == 3
    assert groups["a"] == groups["b"] == groups["c"]
    assert groups["d"] != groups["e"]
