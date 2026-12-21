import pytest

from driving.splits import validate_split

SCENES = [{"name": name, "log_token": log} for name, log in zip("abcd", "1123", strict=True)]


def test_same_log_stays_together() -> None:
    groups = {"train": ["a", "b"], "dev": ["c"], "test": ["d"]}
    assert validate_split(SCENES, groups)["b"] == "train"


@pytest.mark.parametrize(
    "train,dev",
    [
        (["a"], ["b", "c"]),
        (["a", "b"], ["b", "c"]),
        (["a"], ["c"]),
        (["a", "b", "e"], ["c"]),
        (["a", "b", "c"], []),
    ],
)
def test_invalid_split(train: list[str], dev: list[str]) -> None:
    with pytest.raises(ValueError):
        validate_split(SCENES, {"train": train, "dev": dev, "test": ["d"]})
