"""Frozen, per-camera-token CLIP features for verified mini histories."""

import hashlib
import json
import tomllib
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from driving.dataset import DrivingDataset
from driving.inputs import read_inputs
from driving.splits import validate_split
from driving.trajectory import Observation, read_scene
from driving.windows import Window, WindowConfig, valid_anchors

WEIGHTS = Path("../.cache/models/clip/ViT-B-32.pt")
WEIGHTS_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CACHE = Path("data/features/v1.0-mini")
DIM = 512


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoder_spec(weights: Path) -> dict:
    digest = sha256(weights)
    if digest != WEIGHTS_SHA256:
        raise ValueError("Unexpected ViT-B/32 weight checksum")
    return {
        "dataset": "v1.0-mini",
        "camera": "CAM_FRONT",
        "model": "ViT-B/32",
        "weight_sha256": digest,
        "preprocess": "OpenAI CLIP d05afc4 / RGB / bicubic resize and center crop 224 / CLIP norm",
        "versions": {p: version(p) for p in ("pillow", "torchvision", "torch", "clip")},
        "lock_sha256": sha256(Path("uv.lock")),
        "embedding": "encode_image / projected / per-frame L2 / float32 / 512 / CPU",
    }


def historical_frames(
    windows: list[Window], scenes: dict[str, list[Observation]], cfg: WindowConfig
) -> dict[str, str]:
    """Compare every input to its true ordered history before opening any image."""
    histories = {
        (scene, rows[i].sample_token): tuple(
            (r.camera_token, r.filename) for r in rows[i - cfg.steps_per_side : i + 1]
        )
        for scene, rows in scenes.items()
        for i in valid_anchors(rows, cfg)
    }
    frames = {}
    for w in windows:
        actual = tuple(zip(w.camera_tokens, w.filenames, strict=True))
        if histories.pop((w.scene, w.anchor_token), None) != actual:
            raise ValueError(f"Invalid or duplicate history for {w.anchor_token}")
        for token, filename in actual:
            if frames.setdefault(token, filename) != filename:
                raise ValueError("Ambiguous camera token")
    if histories or len(set(frames.values())) != len(frames):
        raise ValueError("Missing history or ambiguous filename")
    return frames


def verified_inputs() -> tuple[dict[str, DrivingDataset], dict, dict]:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import mini_train, mini_val

    train, dev, source = read_inputs()
    groups = source["split"]
    local = tomllib.loads(Path("configs/local.toml").read_text())
    if (
        source["dataset"] != "v1.0-mini"
        or local["camera"] != "CAM_FRONT"
        or local["clip_model"] != "ViT-B/32"
        or set(groups["train"] + groups["dev"]) != set(mini_train)
        or set(groups["test"]) != set(mini_val)
    ):
        raise ValueError("Expected train and dev partitions of official mini_train")
    db = NuScenes(version=source["dataset"], dataroot=str(train.root), verbose=False)
    assignment = validate_split(db.scene, groups)
    datasets = {"train": train, "dev": dev}
    frames = {}
    for split, data in datasets.items():
        rows = {s["name"]: read_scene(db, s) for s in db.scene if assignment[s["name"]] == split}
        frames[split] = historical_frames(data.windows, rows, WindowConfig(**source["settings"]))
        if (len(data), len(frames[split])) != {"train": (196, 220), "dev": (63, 71)}[split]:
            raise ValueError(f"Unexpected mini inventory in {split}")
    if set(frames["train"].values()) & set(frames["dev"].values()):
        raise ValueError("Shared image filename")
    return datasets, frames, source


def cache_key(spec: dict, frames: dict[str, str], root: Path) -> str:
    # Sorted keys make row ordering independent of window traversal order.
    inventory = {token: (name, sha256(root / name)) for token, name in frames.items()}
    return hashlib.sha256(json.dumps([spec, inventory], sort_keys=True).encode()).hexdigest()


def validate_features(features: torch.Tensor, count: int) -> None:
    if (
        features.dtype != torch.float32
        or features.shape != (count, DIM)
        or not torch.isfinite(features).all()
        or not torch.allclose(features.norm(dim=1), torch.ones(count), atol=1e-6)
    ):
        raise ValueError("Expected finite unit-length float32 CLIP rows")


def feature_table(
    path: Path,
    key: str,
    frames: dict[str, str],
    encode: Callable | None = None,
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    """One atomic archive per split. Training is read-only and never loads the encoder."""
    tokens = sorted(frames)
    if not path.exists():
        if encode is None:
            raise FileNotFoundError("Run scripts/cache_features.py for the current inputs")
        chunks = []
        for i in range(0, len(tokens), batch_size):
            names = [frames[t] for t in tokens[i : i + batch_size]]
            rows = encode(names)
            validate_features(rows, len(names))
            chunks.append(rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, key=key, tokens=tokens, features=torch.cat(chunks).numpy())
        temporary.replace(path)
    with np.load(path, allow_pickle=False) as saved:
        if saved["key"].item() != key or saved["tokens"].tolist() != tokens:
            raise ValueError("Stale or misaligned feature archive")
        rows = torch.from_numpy(saved["features"])
    validate_features(rows, len(tokens))
    return dict(zip(tokens, rows, strict=True))


def load_encoder(weights: Path, root: Path) -> Callable:
    import clip

    model, preprocess = clip.load(str(weights), device="cpu")
    model.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(names: list[str]) -> torch.Tensor:
        images = []
        for name in names:
            with Image.open(root / name) as image:
                images.append(preprocess(image.convert("RGB")))
        return torch.nn.functional.normalize(model.encode_image(torch.stack(images)).float(), dim=1)

    return encode


def visual_inputs(
    weights: Path = WEIGHTS, *, build: bool = False, verify: bool = False
) -> tuple[DrivingDataset, DrivingDataset, dict]:
    spec = encoder_spec(weights)
    datasets, inventories, source = verified_inputs()
    source["encoder"] = spec
    source["cache_keys"] = {}
    encode = None
    for split, data in datasets.items():
        frames = inventories[split]
        key = cache_key(spec, frames, data.root)
        source["cache_keys"][split] = key
        path = CACHE / f"{split}-{key}.npz"
        hit = path.exists()
        if encode is None and (verify or (build and not hit)):
            encode = load_encoder(weights, data.root)
        table = feature_table(path, key, frames, encode if build else None)
        print(
            f"{split}: {len(data)} windows, {len(table)} images, cache {'hit' if hit else 'built'}"
        )
        if verify:
            # Directly re-encode a complete first window from every scene in chronological order.
            checked = set()
            errors = []
            for w in data.windows:
                if w.scene in checked:
                    continue
                checked.add(w.scene)
                direct = encode(list(w.filenames))
                stored = torch.stack([table[t] for t in w.camera_tokens])
                torch.testing.assert_close(stored, direct, atol=2e-6, rtol=1e-4)
                errors.append((stored - direct).abs().max().item())
            print(f"  direct check: {len(checked)} windows, max abs error {max(errors):.3g}")
        datasets[split] = DrivingDataset(data.windows, embeddings=table)
    return datasets["train"], datasets["dev"], source
