"""Download the official v1.0-mini archive with bounded, resumable range requests."""

import argparse
import hashlib
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"
SIZE = 4_167_696_325
ARCHIVE_SHA256 = "943037abbb3b26b3070dc76504a43eb440503b00baf9ac2f1538d9c03fc9298f"
ETAG = '"0e429041111a03d43ec0419e1eb02d5f-497"'
CHUNK = 32 * 1024**2
OUTPUT = Path("data/raw/v1.0-mini.tgz")
PREFIX = OUTPUT.parent / "front-cache/prefix.gz"
PREFIX_SIZE = 19 * CHUNK
# Locally measured on the pinned S3 object. This prefix ends after all front keyframes.
PREFIX_SHA256 = "01fe7dfcf126b43752924dc1ae99b8ccfe37f3eb9c52a93dcb31e3c7352a0353"


def download_range(start: int) -> Path:
    end = min(start + CHUNK, SIZE) - 1
    path = OUTPUT.parent / "mini-parts" / str(start)
    if path.exists() and path.stat().st_size == end - start + 1:
        return path
    temp = path.with_suffix(".tmp")
    for attempt in range(4):
        result = subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--connect-timeout",
                "15",
                "--max-time",
                "240",
                "--header",
                f"If-Match: {ETAG}",
                "--range",
                f"{start}-{end}",
                "--max-filesize",
                str(end - start + 1),
                "--output",
                str(temp),
                "--write-out",
                "%{http_code}",
                URL,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if (
            result.returncode == 0
            and result.stdout == "206"
            and temp.stat().st_size == end - start + 1
        ):
            temp.replace(path)
            return path
        print(f"Retrying byte {start}, HTTP {result.stdout} {result.stderr}", flush=True)
        time.sleep(2**attempt)
    raise RuntimeError(f"Failed to download bytes {start}-{end}")


def verify(path: Path, front_only: bool = False) -> str:
    if path.stat().st_size != (PREFIX_SIZE if front_only else SIZE):
        raise ValueError(f"Wrong file size for {path}")
    if not front_only:
        subprocess.run(["gzip", "-t", str(path)], check=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != (PREFIX_SHA256 if front_only else ARCHIVE_SHA256):
        raise ValueError("Unexpected archive checksum")
    print(f"{digest}  {PREFIX.name if front_only else OUTPUT.name}", flush=True)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front-only", action="store_true", help="Fetch a verified 608 MiB prefix")
    args = parser.parse_args()
    output = PREFIX if args.front_only else OUTPUT
    if output.exists():
        verify(output, args.front_only)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    (OUTPUT.parent / "mini-parts").mkdir(parents=True, exist_ok=True)
    offsets = range(0, PREFIX_SIZE if args.front_only else SIZE, CHUNK)
    staging = output.with_name(output.name + ".part")
    with ThreadPoolExecutor(max_workers=4) as pool, staging.open("wb") as target:
        for index, part in enumerate(pool.map(download_range, offsets), 1):
            target.write(part.read_bytes())
            if index % 10 == 0:
                print(f"Assembled {index}/{len(offsets)} parts", flush=True)
    digest = verify(staging, args.front_only)
    os.replace(staging, output)
    output.with_name(output.name + ".sha256").write_text(f"{digest}  {output.name}\n")
    for offset in offsets:
        (OUTPUT.parent / "mini-parts" / str(offset)).unlink()


if __name__ == "__main__":
    main()
