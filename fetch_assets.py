"""Download and verify the frozen assets listed in assets/manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ASSETS = Path(__file__).resolve().parent / "assets"
BLOCK_SIZE = 1 << 20


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(BLOCK_SIZE), b""):
            checksum.update(block)
    return checksum.hexdigest()


def fetch(record: dict) -> None:
    destination = ASSETS / record["path"]
    size = record["size_bytes"]
    expected = record["sha256"]
    if destination.is_file() and destination.stat().st_size == size and digest(destination) == expected:
        print(f"Verified {record['path']}", flush=True)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    checksum = hashlib.sha256()
    received = 0
    print(f"Downloading {record['path']}", flush=True)
    target = NamedTemporaryFile(dir=destination.parent, delete=False, prefix=".download-")
    temporary = Path(target.name)
    try:
        with target, urlopen(record["url"] + "?download=true", timeout=90) as source:
            for block in iter(lambda: source.read(BLOCK_SIZE), b""):
                checksum.update(block)
                target.write(block)
                received += len(block)
        if received != size or checksum.hexdigest() != expected:
            raise ValueError(f"Asset verification failed for {record['path']}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Verified {record['path']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-test", action="store_true", help="Also fetch the held-out parquet for final evaluation."
    )
    args = parser.parse_args()
    assets = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))["assets"]
    for asset in assets:
        if asset["kind"] not in {"model", "dataset"}:
            continue
        for record in asset["files"]:
            if Path(record["path"]).name.startswith("test-") and not args.include_test:
                continue
            fetch(record)


if __name__ == "__main__":
    main()
