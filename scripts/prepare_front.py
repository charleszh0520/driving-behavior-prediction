"""Materialize only metadata, maps and CAM_FRONT keyframes for nuScenes mini."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

from PIL import Image

ROOT = Path("data/raw/nuscenes")
VERSION = "v1.0-mini"


def wanted(name: str) -> bool:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        return False
    return (
        (path.parent == PurePosixPath(VERSION) and path.suffix == ".json")
        or (path.parent == PurePosixPath("maps") and path.suffix == ".png")
        or (path.parent == PurePosixPath("samples/CAM_FRONT") and path.suffix == ".jpg")
    )


def read_table(root: Path, table: str) -> list[dict]:
    return json.loads((root / VERSION / f"{table}.json").read_text())


def expected_files(root: Path) -> set[str]:
    maps = {row["filename"] for row in read_table(root, "map")}
    frames = {
        row["filename"]
        for row in read_table(root, "sample_data")
        if row["is_key_frame"] and row["filename"].startswith("samples/CAM_FRONT/")
    }
    if len(frames) != len(read_table(root, "sample")) or not frames:
        raise ValueError("Expected a unique front camera keyframe per sample")
    return maps | frames


def materialize(archive: Path, root: Path) -> dict[str, str]:
    """Stop at the last required keyframe. Other sensor streams are unnecessary."""
    seen: dict[str, str] = {}
    required: set[str] | None = None
    with tarfile.open(archive, "r|gz") as stream:
        for item in stream:
            if not item.isfile() or not wanted(item.name):
                continue
            name = str(PurePosixPath(item.name))
            if item.size > 512 * 1024**2 or name in seen:
                raise ValueError(f"Unexpected member {name}")
            source = stream.extractfile(item)
            if source is None:
                raise ValueError(f"Unreadable member {name}")
            data = source.read()
            target = root / name
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Path escapes dataset root: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.read_bytes() != data:
                    raise FileExistsError(f"Different content at {target}")
            else:
                with target.open("xb") as handle:
                    handle.write(data)
            seen[name] = hashlib.sha256(data).hexdigest()
            if name.endswith(".jpg"):
                with Image.open(target) as image:
                    image.load()
                if required is None:
                    required = expected_files(root)
                if required.issubset(seen):
                    break
    if not required or not required.issubset(seen):
        raise ValueError("Archive ended before all required files were found")
    return seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/v1.0-mini.tgz"))
    args = parser.parse_args()
    manifest = materialize(args.archive, ROOT)
    from nuscenes.nuscenes import NuScenes

    dataset = NuScenes(version=VERSION, dataroot=str(ROOT), verbose=False)
    front = set()
    for sample in dataset.sample:
        record = dataset.get("sample_data", sample["data"]["CAM_FRONT"])
        if record["sample_token"] != sample["token"] or record["filename"] not in manifest:
            raise ValueError("Broken front camera join")
        dataset.get("ego_pose", record["ego_pose_token"])
        front.add(record["filename"])
    if len(front) != len(dataset.sample):
        raise ValueError("Repeated front frame")
    path = ROOT / "front_files.sha256"
    path.write_text("".join(f"{digest}  {key}\n" for key, digest in sorted(manifest.items())))
    print(
        json.dumps(
            {
                "version": VERSION,
                "scenes": len(dataset.scene),
                "samples": len(dataset.sample),
                "sample_data_records": len(dataset.sample_data),
                "pose_records": len(dataset.ego_pose),
                "decoded_front_keyframes": len(front),
                "files": len(manifest),
                "scope": "metadata, maps and CAM_FRONT keyframes only",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
