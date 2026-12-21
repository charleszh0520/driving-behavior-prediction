import random

import numpy as np
import pytest
import torch

from driving.runtime import check_autograd, resolve_device, seed_everything


def test_cpu_gradient() -> None:
    check_autograd(resolve_device("cpu"))


@pytest.mark.parametrize(
    "cuda,mps,expected",
    [(False, False, "cpu"), (False, True, "mps"), (True, True, "cuda")],
)
def test_backend_preference(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert resolve_device("auto").type == expected
    assert resolve_device("cpu").type == "cpu"


def test_explicit_device_must_be_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="mps"):
        resolve_device("mps")


def test_repeatable_cpu_seed() -> None:
    def draw() -> tuple[float, float, float]:
        return random.random(), np.random.random(), torch.rand(()).item()

    seed_everything(42)
    first = draw()
    seed_everything(42)
    assert first == draw()
