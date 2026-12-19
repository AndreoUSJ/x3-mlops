"""Download the original Imagenette 160px archive using the fast.ai URL."""
import argparse
import csv
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from .config import DATA_ROOT

URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
ARCHIVE_NAME = "imagenette2-160.tgz"
ARCHIVE_SIZE = 99_003_388
ARCHIVE_SHA256 = "64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5"
SPLIT_COUNTS = {"train": 9469, "val": 3925}


def verify_split(root: Path):
    """Check membership and labels against the official zero-noise index."""
    with (root / "noisy_imagenette.csv").open(encoding="utf-8", newline="") as stream:
        expected = set()
        for row in csv.DictReader(stream):
            split = "val" if row["is_valid"] == "True" else "train"
            if not row["path"].startswith(f"{split}/{row['noisy_labels_0']}/"):
                raise ValueError(f"Split or class mismatch for {row['path']}")
            expected.add(row["path"])
    actual = {path.relative_to(root).as_posix() for split in SPLIT_COUNTS
              for path in (root / split).glob("*/*.JPEG")}
    if actual != expected or len(actual) != sum(SPLIT_COUNTS.values()):
        raise ValueError("Image paths differ from the official Imagenette split")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded official archive")
    args = parser.parse_args()
    dest = DATA_ROOT
    counts = {split: len(list((dest / split).glob("*/*.JPEG"))) for split in SPLIT_COUNTS}
    manifest_path = dest / "dataset.json"
    if counts == SPLIT_COUNTS and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("archive_sha256") == ARCHIVE_SHA256 and manifest.get("split_counts") == counts:
            verify_split(dest)
            print(f"Dataset already exists: {dest}")
            return
    if dest.exists():
        raise RuntimeError(f"Move the incomplete or unverified dataset at {dest} before extracting.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp_dir:
        staging = Path(temp_dir)
        archive = args.archive or staging / ARCHIVE_NAME
        if args.archive is None:
            print(f"Downloading {URL} ...", flush=True)
            with urllib.request.urlopen(URL, timeout=120) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
        if archive.stat().st_size != ARCHIVE_SIZE:
            raise ValueError(f"Expected a {ARCHIVE_SIZE}-byte official archive: {archive}")
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != ARCHIVE_SHA256:
            raise ValueError(f"SHA-256 does not match the official archive: {archive}")
        print(f"Extracting {archive} ...", flush=True)
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf:
                destination = (staging / member.name).resolve()
                if not destination.is_relative_to(staging.resolve()) or "\\" in member.name or ":" in member.name:
                    raise ValueError(f"Unexpected member path: {member.name}")
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with tf.extractfile(member) as source, destination.open("xb") as target:
                        shutil.copyfileobj(source, target)
                else:
                    raise ValueError(f"Unexpected member type: {member.name}")
        extracted = staging / "imagenette2-160"
        counts = {split: len(list((extracted / split).glob("*/*.JPEG"))) for split in SPLIT_COUNTS}
        if counts != SPLIT_COUNTS:
            raise ValueError(f"Unexpected official split counts: {counts}")
        verify_split(extracted)
        manifest = {"url": URL, "archive_sha256": digest, "split_counts": counts}
        (extracted / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        extracted.rename(dest)
    print(f"Ready: {dest}")


if __name__ == "__main__":
    main()
