"""The final path must preserve model identity, inputs, denominators and prior outputs."""

import sys
from dataclasses import replace

import pytest
import torch

from driving.dataset import DrivingDataset
from driving.features import sha256
from driving.fusion import VisualMLP
from driving.holdout import panel_paths, predict_panel, prediction_rows, score_panel, verify_files
from driving.state import CLASSES, StateEncoder
from driving.windows import Window
from scripts import run_final


def tiny_data():
    windows = [
        Window(scene, str(i), ("img",) * 5, (), [[i, 0, 1, 0.5]] * 4, i % 2, 1)
        for i, scene in enumerate(("A", "A", "B"))
    ]
    return DrivingDataset(windows, embeddings={"img": torch.ones(512)})


def test_frozen_inventory():
    paths = panel_paths()
    assert len(set(paths.values())) == 27
    assert {seed for _, seed in paths} == {42, 43, 44}
    assert paths["96-hard", 43].as_posix() == "results/selection/96-hard/seed-43/fused.pt"


def test_changed_artifact_fails(tmp_path):
    blob = tmp_path / "sample"
    blob.write_bytes(b"original")
    manifest = tmp_path / "manifest"
    manifest.write_text(f"{sha256(blob)}  sample\n")
    assert verify_files(manifest, tmp_path) == {blob}
    blob.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        verify_files(manifest, tmp_path)


def test_predictions_ignore_labels_and_preserve_scaler(monkeypatch):
    data = tiny_data()
    model = VisualMLP("fused", 4, [32, 16], 16).eval().requires_grad_(False)
    model.state.mean.fill_(1.5)
    model.state.scale.fill_(3.5)
    monkeypatch.setattr(StateEncoder, "fit_scaler", lambda *_: pytest.fail("refit"))
    panel = {("fused", 43): model}
    modes = {h: 1 for h in CLASSES}
    before = predict_panel(panel, modes, data)
    data.windows = [replace(w, lateral=0, longitudinal=2) for w in data.windows]
    assert predict_panel(panel, modes, data) == before
    assert set(before) == {("majority", None), ("fused", 43), ("zero_vision", 43)}
    assert torch.all(model.state.mean == 1.5) and torch.all(model.state.scale == 3.5)


def test_scene_changes_and_order():
    data = tiny_data()
    predictions = {
        ("fused", 42): {"longitudinal": [0, 1, 1], "lateral": [1, 1, 1]},
        ("zero_vision", 42): {"longitudinal": [0, 1, 0], "lateral": [0, 1, 1]},
    }
    report = score_panel(data, predictions)
    run = report["zero_vision"]["runs"][0]
    assert run["test"]["longitudinal"]["n"] == 3
    assert run["scenes"]["A"]["changes"] == {"longitudinal": 0, "lateral": 1}
    assert run["scenes"]["B"]["changes"] == {"longitudinal": 1, "lateral": 0}
    assert run["test"]["lateral"]["per_class"]["left"]["recall"] is None
    rows = list(prediction_rows(data, [2.0, 2.5, 2.0], predictions))
    assert [r["anchor_token"] for r in rows] == ["0", "1", "2"]
    assert rows[2]["predictions"]["fused/42"]["longitudinal"] == "maintain"


def test_preflight_does_not_open_test(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_final"])
    monkeypatch.setattr(run_final, "preflight", lambda: ({}, {}, {}))
    monkeypatch.setattr(run_final, "holdout_inputs", lambda *_: pytest.fail("opened test"))
    run_final.main()


def test_existing_output_blocks_scoring_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_final", "--score"])
    monkeypatch.setattr(run_final, "OUTPUT", tmp_path)
    monkeypatch.setattr(run_final, "preflight", lambda: pytest.fail("loaded models"))
    with pytest.raises(SystemExit) as e:
        run_final.main()
    assert e.value.code == 2
