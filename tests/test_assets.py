import clip
import pytest
import torch
from nuscenes.utils.splits import create_splits_scenes


def test_clip_loader_dependencies() -> None:
    assert callable(torch.jit.load)
    assert clip.tokenize(["a vehicle"]).shape == (1, 77)


def test_official_mini_split_is_disjoint() -> None:
    splits = create_splits_scenes()
    train, val = set(splits["mini_train"]), set(splits["mini_val"])
    assert (len(train), len(val)) == (8, 2)
    assert train.isdisjoint(val)


@pytest.mark.parametrize(
    "name,allowed",
    [
        ("v1.0-mini/sample.json", True),
        ("maps/a.png", True),
        ("samples/CAM_FRONT/one.jpg", True),
        ("sweeps/CAM_FRONT/s.jpg", False),
        ("samples/CAM_BACK/one.jpg", False),
        ("samples/CAM_FRONT/../../a.jpg", False),
        ("/v1.0-mini/sample.json", False),
    ],
)
def test_extraction_scope(name: str, allowed: bool) -> None:
    from scripts.prepare_front import wanted

    assert wanted(name) is allowed
