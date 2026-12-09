"""Download real-world tomato leaf photos from the PlantDoc dataset.

Why this instead of your own camera: the project has no photos of real leaves on
real plants, and the model therefore only knows leaves photographed in a lab
(one leaf, plain background, studio light). PlantDoc is a public dataset built
exactly to fill that gap - images scraped from the internet of real plants
growing outdoors, in gardens and farms, with soil, stems, hands and sky behind
the leaf.

    PlantDoc: A Dataset for Visual Plant Disease Detection (Singh et al., 2019)
    https://github.com/pratikkayal/PlantDoc-Dataset
    License: Creative Commons Attribution 4.0 (CC-BY 4.0) - free to use and
    ship, as long as the thesis cites the paper. No account needed.

It covers 9 of the 10 classes the app outputs. Nothing here can teach Leaf Miner
or Powdery Mildew - PlantDoc has no such tomato classes - so those two still
need photos from elsewhere.

Counts measured from the archive itself (train + test folders together):

    Septoria leaf spot  151     Late blight         111
    Bacterial spot      110     Leaf mold            91
    Early blight         88     Yellow leaf curl     76
    Healthy              63     Mosaic virus         54
    Spider mites          2  <- far too few to learn from

Spider mites is thin in the source itself, not a download problem. Target Spot
has no PlantDoc folder at all, so it keeps its existing photos only.

HOW IT FETCHES: one zip of the whole repository, not one request per photo.
GitHub allows only 60 unlisted API calls per hour from one network, and the old
per-photo route burned through them in a few runs and then reported every
folder as empty - leaving a half-built dataset that looked complete. One archive
download is not affected by that limit, so this script uses it and gets the
same result every time.

WHAT IT DOES NOT DO: it does not overwrite `datasets/tomato_field`. The photos
land in their own folder, split into `train/` and `val/` the way the training
scripts expect, so the 13,165 photos already there stay untouched.

Usage (inside backend, using the project venv):

    # show what would be downloaded, write nothing
    python -m tools.fetch_plantdoc_photos --dry-run

    # download everything into datasets/tomato_field_plantdoc
    python -m tools.fetch_plantdoc_photos

    # only these classes, 20 photos each, to try it out cheaply
    python -m tools.fetch_plantdoc_photos --classes Tomato___Early_blight --limit-per-class 20

    # build one dataset that holds BOTH the existing photos and PlantDoc's
    python -m tools.fetch_plantdoc_photos --merge-from datasets/tomato_field

    # reuse a zip you already downloaded instead of fetching 939 MB again
    python -m tools.fetch_plantdoc_photos --archive C:\\Users\\Ian\\Downloads\\PlantDoc-Dataset-master.zip

Then train against whichever folder you built:

    $env:FIELD_DATASET_DIR="datasets/tomato_field_plantdoc"

Run it twice and it resumes: files already on disk are counted, not written
again. `datasets/tomato_field_plantdoc/photo_credits.csv` lists every photo with
its source folder and license - keep it, it is the attribution list for the
thesis.

REVIEW BEFORE TRAINING: PlantDoc's labels are known to be noisy - a few photos
sit in the wrong class, and a few show a whole plant rather than one leaf. Two
minutes of sorting beats a model that learned from a mislabelled photo. To make
that sorting quick, `tools/review_dataset_photos.py` draws numbered contact
sheets - a whole class at a glance, each tile showing the number to quote:

    python -m tools.review_dataset_photos --class Tomato___Bacterial_spot --plantdoc-only
    python -m tools.review_dataset_photos --class Tomato___Bacterial_spot --reject 11 29

The second command moves the photos into `datasets/_rejected/` instead of
deleting them, so a wrong call can be undone.

THESIS ATTRIBUTION: `photo_credits.csv` lists every photo in the built dataset,
not only PlantDoc's. The rows carry two sources - PlantDoc (CC-BY 4.0) and the
PlantVillage photos already in the project (CC-BY-SA 3.0) - each with the
citation to quote. Cite both, say PlantDoc's labels were reviewed by hand, and
keep the file with the thesis.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import requests
from PIL import Image, UnidentifiedImageError

# Repo root, so paths behave the same no matter where the shell starts.
REPO_ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES_PATH = REPO_ROOT / "backend" / "app" / "ml" / "class_names.json"
DEFAULT_OUT = REPO_ROOT / "datasets" / "tomato_field_plantdoc"

REPO = "pratikkayal/PlantDoc-Dataset"
#: Provenance of the photos that were already in the project before PlantDoc.
#: `datasets/tomato_field/` is PlantVillage imagery (see backend/docs), and every
#: source of PlantVillage released it for reuse with attribution, so the thesis
#: can cite it the same way it cites PlantDoc.
BASE_SOURCE = "PlantVillage (spMohanty/PlantVillage-Dataset)"
BASE_LICENSE = "CC-BY-SA 3.0"
BASE_ATTRIBUTION = "Hughes & Salathe (2015), PlantVillage, arXiv:1511.08060"
ARCHIVE_URL = f"https://github.com/{REPO}/archive/refs/heads/master.zip"
#: Folder the zip unpacks into, so extracted paths can be built without guessing.
ARCHIVE_ROOT = "PlantDoc-Dataset-master"
USER_AGENT = "Leafora-thesis-photo-collector/1.0 (student project)"

#: PlantDoc folder name -> this project's class name. The right-hand names come
#: from `app/ml/class_names.json`; they are spelled exactly as the app expects.
#: Every folder here was checked against the repository itself, not assumed.
PLANTDOC_TO_CLASS: dict[str, str] = {
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf": "Tomato___healthy",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}

#: PlantDoc ships both a train and a test folder. Both are used, because for
#: fine-tuning the extra photos matter more than mirroring someone else's split;
#: this script makes its own clean split from the content hashes instead.
PLANTDOC_SPLITS = ("train", "test")

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
#: Applied to filenames before they are written: anything Windows rejects in a
#: name (query tails, slashes, colons) becomes an underscore.
_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
#: Smallest edge accepted. A 60-pixel thumbnail teaches nothing.
MIN_EDGE = 96
REQUEST_TIMEOUT = 60
DOWNLOAD_CHUNK = 1 << 15
#: Cached copy of the repository zip, so a second run does not download 939 MB
#: again. Outside the project folder on purpose - it is a temporary download.
ARCHIVE_CACHE = Path(tempfile.gettempdir()) / "leafora_plantdoc_master.zip"


def resolve_input_path(value: str) -> Path:
    """Turn a path the user typed into a real path.

    A relative path is tried against the shell's folder first, then against the
    project root - so `datasets/tomato_field` means the same thing whether the
    command was started inside `backend` or at the top of the project.
    """
    given = Path(value).expanduser()
    if given.is_absolute():
        return given
    if Path.cwd().joinpath(given).exists():
        return Path.cwd().joinpath(given).resolve()
    from_root = REPO_ROOT / given
    if from_root.exists():
        return from_root.resolve()
    return Path.cwd().joinpath(given).resolve()


class _Progress:
    """One-line counter on the console, refreshed in place."""

    def __init__(self, label: str, total: int) -> None:
        self.label = label
        self.total = total
        self.started = time.time()

    def step(self, done: int, extra: str = "") -> None:
        elapsed = time.time() - self.started
        pct = (done / self.total * 100) if self.total else 100.0
        line = f"\r  {self.label}: {done}/{self.total} ({pct:5.1f}%) {elapsed:4.0f}s {extra}"
        sys.stdout.write(line[:160].ljust(150))
        sys.stdout.flush()

    def done(self) -> None:
        elapsed = time.time() - self.started
        sys.stdout.write("\r" + " " * 150 + "\r")
        sys.stdout.write(f"  {self.label}: done in {elapsed:.0f}s\n")
        sys.stdout.flush()


def load_class_names() -> list[str]:
    """The class order the app uses, so folder names always match the model."""
    if CLASS_NAMES_PATH.is_file():
        return json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    # Fallback keeps the script usable if the app file moves.
    return sorted(PLANTDOC_TO_CLASS.values())


def fetch_archive(destination: Path) -> Path:
    """Download the whole repository zip once, with visible progress."""
    print(f"\nFetching the dataset\n--------------------\n  url : {ARCHIVE_URL}")
    print(f"  into: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(
            ARCHIVE_URL,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
            stream=True,
        ) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length") or 0)
            written = 0
            progress = _Progress("mb", max(total // (1024 * 1024), 1))
            with destination.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    written += len(chunk)
                    if total:
                        progress.step(written // (1024 * 1024))
            progress.done()
    except requests.RequestException as error:
        print(f"\n! could not download the archive: {error}")
        print("  Check the internet connection, then run the command again.")
        return destination if destination.is_file() else destination.parent / ""
    if not destination.is_file() or destination.stat().st_size == 0:
        print("\n! the download produced no file - nothing to extract.")
        return destination.parent / ""
    size_mb = destination.stat().st_size / (1024 * 1024)
    print(f"  archive: {size_mb:.0f} MB on disk")
    return destination


def extract_archive(archive: Path, workdir: Path) -> Path:
    """Unpack the zip and return the folder the photos live in."""
    print(f"\nUnpacking\n---------\n  into: {workdir}")
    try:
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(workdir)
    except (zipfile.BadZipFile, OSError) as error:
        print(f"\n! could not unpack {archive.name}: {error}")
        print("  Delete that file and run the command again to re-download it.")
        return workdir / ""
    root = workdir / ARCHIVE_ROOT
    if not root.is_dir():
        # Tolerate a renamed top folder rather than failing on a technicality.
        candidates = [p for p in workdir.iterdir() if p.is_dir()]
        root = candidates[0] if candidates else workdir / ""
    print(f"  unpacked to: {root}")
    return root


def collect_candidates(root: Path, folder_map: dict[str, str]) -> tuple[list[tuple[str, str, Path]], dict[str, int]]:
    """Every usable photo on disk, plus the raw count per PlantDoc folder."""
    candidates: list[tuple[str, str, Path]] = []
    raw_counts: dict[str, int] = {}
    for folder, cls in sorted(folder_map.items()):
        found = 0
        for split in PLANTDOC_SPLITS:
            directory = root / split / folder
            if not directory.is_dir():
                print(f"  ! no {split}/{folder} in the archive")
                continue
            for image in sorted(directory.iterdir()):
                if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES:
                    candidates.append((folder, split, image))
                    found += 1
        raw_counts[cls] = found
        print(f"  {cls}: {found} photos in PlantDoc")
    return candidates, raw_counts


def split_for(content_hash: str, val_fraction: float) -> str:
    """train or val, chosen from the photo's own hash.

    Deterministic: the same photo always lands in the same split, so re-running
    never moves a validation photo into training (that would fake the score).
    """
    bucket = int(content_hash[:8], 16) % 1000
    return "val" if bucket < int(val_fraction * 1000) else "train"


def read_photo(path: Path) -> tuple[bytes, tuple[int, int]] | None:
    """Read one photo and confirm it is a real, large-enough image."""
    try:
        payload = path.read_bytes()
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            width, height = image.size
    except (UnidentifiedImageError, OSError) as error:
        print(f"\n  ! skipped unreadable file {path.name}: {error}")
        return None
    if min(width, height) < MIN_EDGE:
        print(f"\n  ! skipped tiny image {path.name} ({width}x{height})")
        return None
    return payload, (width, height)


def copy_base_dataset(base: Path, out: Path) -> list[dict[str, Any]]:
    """Seed the output folder with the photos already in the project.

    Copy, never move: the original dataset stays exactly as it was.

    Returns one credits row per photo now sitting in the output folder, including
    photos an earlier run already copied - so the attribution list covers the
    whole dataset and not just the PlantDoc photos.
    """
    print(f"\nMerging existing dataset\n------------------------\n  from: {base}\n  into: {out}")
    rows: list[dict[str, Any]] = []
    for split in ("train", "val"):
        source = base / split
        if not source.is_dir():
            print(f"  ! no {split}/ folder in {base} - skipped")
            continue
        target = out / split
        target.mkdir(parents=True, exist_ok=True)
        for class_dir in sorted(p for p in source.iterdir() if p.is_dir()):
            destination = target / class_dir.name
            destination.mkdir(parents=True, exist_ok=True)
            copied = 0
            for image in class_dir.iterdir():
                if image.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                if (destination / image.name).exists():
                    continue
                shutil.copy2(image, destination / image.name)
                copied += 1
            for image in destination.iterdir():
                if image.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                rows.append({
                    "class": class_dir.name,
                    "split": split,
                    "file": str(image.relative_to(out)),
                    "plantdoc_folder": "",
                    "plantdoc_split": "",
                    "plantdoc_name": image.name,
                    "width": "",
                    "height": "",
                    "md5": "",
                    "source": BASE_SOURCE,
                    "license": BASE_LICENSE,
                    "attribution": BASE_ATTRIBUTION,
                })
            print(f"  {split}/{class_dir.name}: {copied} copied")
    return rows


def build(args: argparse.Namespace) -> int:
    known_classes = load_class_names()
    wanted = sorted(args.classes) if args.classes else sorted(PLANTDOC_TO_CLASS.values())

    # Catch a typo'd class before any download starts.
    unknown = [name for name in wanted if name not in known_classes]
    if unknown:
        print("These class names are not in app/ml/class_names.json:")
        for name in unknown:
            print(f"  - {name}")
        print("\nKnown classes:")
        for name in known_classes:
            print(f"  - {name}")
        return 2

    folder_map = {folder: cls for folder, cls in PLANTDOC_TO_CLASS.items() if cls in wanted}
    missing = [name for name in wanted if name not in PLANTDOC_TO_CLASS.values()]
    if missing:
        print("PlantDoc has no tomato folder for these classes, so nothing will be")
        print("downloaded for them - they still need photos from elsewhere:")
        for name in missing:
            print(f"  - {name}")
        print()

    out = resolve_input_path(args.out)
    print("PlantDoc real-world photo download")
    print("==================================")
    print(f"  source : https://github.com/{REPO} (CC-BY 4.0)")
    print(f"  output : {out}")
    print(f"  classes: {len(folder_map)} of {len(wanted)}")
    print(f"  split  : {1 - args.val_fraction:.0%} train / {args.val_fraction:.0%} val, by content hash")
    if args.limit_per_class:
        print(f"  limit  : {args.limit_per_class} photos per class")

    # 1. Get the photos on disk. A caller-supplied zip skips the download.
    supplied = resolve_input_path(args.archive) if args.archive else None
    temporary = Path(tempfile.mkdtemp(prefix="leafora_plantdoc_"))
    try:
        if supplied and supplied.is_file():
            archive = supplied
            print(f"\nUsing the archive you named\n---------------------------\n  {archive}")
        elif ARCHIVE_CACHE.is_file():
            archive = ARCHIVE_CACHE
            print(f"\nUsing the archive already downloaded earlier")
            print(f"  {archive}")
        else:
            if supplied:
                print(f"\n! no file at {supplied} - downloading it again")
            archive = fetch_archive(ARCHIVE_CACHE)
        if not archive.is_file():
            print("\nNothing downloaded, so nothing was written to the output folder.")
            return 1

        root = extract_archive(archive, temporary)
        if not root.is_dir():
            print("\nNothing to read from the archive, so nothing was written.")
            return 1

        # 2. Find every photo, and stop early if the archive is not what we expect.
        print("\nListing folders\n---------------")
        candidates, raw_counts = collect_candidates(root, folder_map)
        if not candidates:
            print("\nNo photos found inside the archive - nothing was written.")
            return 1
        thin = [cls for cls, count in raw_counts.items() if count < 10]
        if thin:
            print("\n  Thin in the source itself (not a download problem):")
            for cls in thin:
                print(f"  - {cls}: only {raw_counts[cls]} photos")

        if args.dry_run:
            print(f"\nDry run: {len(candidates)} photos would be copied in. Nothing written.")
            print("Drop --dry-run to build the dataset for real.")
            return 0

        # 3. Build the output tree, optionally seeded with the existing photos.
        out.mkdir(parents=True, exist_ok=True)
        base_rows: list[dict[str, Any]] = []
        if args.merge_from:
            base = resolve_input_path(args.merge_from)
            if not base.is_dir():
                print(f"\n! merge source not found: {base}")
                return 2
            base_rows = copy_base_dataset(base, out)

        # 4. Copy, dedupe by content, place into train/ or val/.
        print("\nCopying\n-------")
        per_class_cap = args.limit_per_class or 0
        taken_per_class: dict[str, int] = {cls: 0 for cls in folder_map.values()}
        seen_hashes: set[str] = set()
        rows: list[dict[str, Any]] = []
        saved = 0
        skipped = 0
        duplicates = 0
        progress = _Progress("photos", len(candidates))

        for index, (folder, split, source) in enumerate(candidates, start=1):
            cls = folder_map[folder]
            if per_class_cap and taken_per_class[cls] >= per_class_cap:
                progress.step(index, f"{cls}: cap reached")
                continue

            result = read_photo(source)
            if result is None:
                skipped += 1
                progress.step(index, "skipped")
                continue

            payload, size = result
            content_hash = hashlib.md5(payload).hexdigest()

            if content_hash in seen_hashes:
                duplicates += 1
                progress.step(index, "duplicate")
                continue
            seen_hashes.add(content_hash)

            target_split = split_for(content_hash, args.val_fraction)
            # Some PlantDoc names end in a query tail ("1058_0.jpeg?itok=OQkdtxgv"),
            # which is not a legal filename character - strip it before building.
            clean_name = source.name.split("?", 1)[0].split("#", 1)[0]
            stem = _SAFE_CHARS.sub("_", Path(clean_name).stem).strip("_")[:80] or "photo"
            suffix = Path(clean_name).suffix.lower()
            if suffix not in IMAGE_SUFFIXES:
                suffix = ".jpg"
            target_name = f"plantdoc_{content_hash[:10]}_{stem}{suffix}"
            target_dir = out / target_split / cls
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / target_name

            if not target.exists():
                target.write_bytes(payload)
                saved += 1
            taken_per_class[cls] += 1

            rows.append({
                "class": cls,
                "split": target_split,
                "file": str(target.relative_to(out)),
                "plantdoc_folder": folder,
                "plantdoc_split": split,
                "plantdoc_name": source.name,
                "width": size[0],
                "height": size[1],
                "md5": content_hash,
                "source": f"https://github.com/{REPO}",
                "license": "CC-BY 4.0",
                "attribution": "Singh et al., PlantDoc (2019), CODS-COMAD",
            })
            progress.step(index, f"{cls}: {taken_per_class[cls]}")

        progress.done()

        # 5. Attribution list, merged with any earlier run's list.
        credits_path = out / "photo_credits.csv"
        fieldnames = ["class", "split", "file", "plantdoc_folder", "plantdoc_split",
                      "plantdoc_name", "width", "height", "md5", "source", "license", "attribution"]
        old_rows: list[dict[str, Any]] = []
        if credits_path.is_file():
            with credits_path.open("r", encoding="utf-8", newline="") as handle:
                old_rows = list(csv.DictReader(handle))
        merged: dict[str, dict[str, Any]] = {}
        for row in old_rows + base_rows + rows:
            merged[row["file"]] = row
        with credits_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for key in sorted(merged):
                writer.writerow({name: merged[key].get(name, "") for name in fieldnames})

        # 6. What you ended up with, per class and split.
        print("\nResult\n------")
        print(f"  saved {saved} new photos, {duplicates} duplicates dropped, {skipped} unusable")
        print(f"  credits: {credits_path} ({len(merged)} photos listed)")
        print()
        header = f"  {'class':<50} {'train':>7} {'val':>7}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        total_train = total_val = 0
        for cls in sorted(folder_map.values()):
            counts = {}
            for target_split in ("train", "val"):
                directory = out / target_split / cls
                counts[target_split] = len(list(directory.glob("*"))) if directory.is_dir() else 0
            total_train += counts["train"]
            total_val += counts["val"]
            flag = "  <- too few to learn from" if counts["train"] < 10 else ""
            print(f"  {cls:<50} {counts['train']:>7} {counts['val']:>7}{flag}")
        print("  " + "-" * (len(header) - 2))
        print(f"  {'TOTAL':<50} {total_train:>7} {total_val:>7}")

        if not args.merge_from:
            print("\nThis folder holds PlantDoc photos only. To train on it as well as")
            print("your existing photos, either re-run with:")
            print("  --merge-from datasets/tomato_field")
            print("or point the trainer at it:")
            print(f'  $env:FIELD_DATASET_DIR="{out}"')

        print("\nNext: open the folders and delete wrongly-labelled photos before training.")
        return 0
    finally:
        if temporary.is_dir():
            shutil.rmtree(temporary, ignore_errors=True)


def refresh_credits(out: Path) -> int:
    """Rewrite `photo_credits.csv` from the photos that are still on disk.

    Reviewing deletes photos; the credits list does not know that by itself, so
    it keeps naming files that are gone and the thesis attribution drifts away
    from the data. This walks the dataset, finds every photo, and rebuilds the
    list: rows are kept by exact relative path, so a rejected photo simply has
    no row to keep. Nothing new is named and no photo is touched.
    """
    credits_path = out / "photo_credits.csv"
    fieldnames = ["class", "split", "file", "plantdoc_folder", "plantdoc_split",
                  "plantdoc_name", "width", "height", "md5", "source", "license", "attribution"]
    old_rows: dict[str, dict[str, Any]] = {}
    if credits_path.is_file():
        with credits_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("file"):
                    old_rows[row["file"]] = row

    print(f"Refreshing the credits list\n---------------------------\n  list : {credits_path}")
    print(f"  rows before: {len(old_rows)}")

    kept: list[dict[str, Any]] = []
    on_disk = 0
    unknown: list[str] = []
    for split in ("train", "val"):
        base = out / split
        if not base.is_dir():
            continue
        for class_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            for image in sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
                on_disk += 1
                key = str(image.relative_to(out)).replace("\\", "/")
                row = old_rows.get(key)
                if row is None:
                    # Same file name, different separator or case: keep the row anyway.
                    row = next((r for k, r in old_rows.items()
                                if k.replace("\\", "/").lower() == key.lower()), None)
                if row is None:
                    unknown.append(key)
                    continue
                row["class"] = class_dir.name
                row["split"] = split
                kept.append(row)

    if kept:
        with credits_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in sorted(kept, key=lambda r: r["file"]):
                writer.writerow({name: row.get(name, "") for name in fieldnames})

    print(f"  photos on disk : {on_disk}")
    print(f"  rows written   : {len(kept)}")
    if unknown:
        print(f"\n  ! {len(unknown)} photo(s) have no credit row. Run the build again to name them:")
        for key in unknown[:10]:
            print(f"    {key}")
    else:
        print("\nEvery photo on disk now has a credit row, and no row names a missing file.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.fetch_plantdoc_photos",
        description="Download real-world tomato leaf photos from PlantDoc (CC-BY 4.0).",
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help=f"folder to write into (default: {DEFAULT_OUT})")
    parser.add_argument("--classes", nargs="+", metavar="CLASS",
                        help="only these class names, exactly as in app/ml/class_names.json")
    parser.add_argument("--limit-per-class", type=int, default=0, metavar="N",
                        help="copy at most N photos per class (0 = no limit)")
    parser.add_argument("--val-fraction", type=float, default=0.15, metavar="F",
                        help="share of photos put in val/ (default: 0.15)")
    parser.add_argument("--merge-from", default="", metavar="DIR",
                        help="copy an existing <dir>/train and <dir>/val into --out first")
    parser.add_argument("--archive", default="", metavar="ZIP",
                        help="use this already-downloaded zip instead of fetching it again")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would be copied, write nothing")
    parser.add_argument("--refresh-credits", action="store_true",
                        help="rewrite the credits list from the photos still on disk, then stop")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.refresh_credits:
        return refresh_credits(resolve_input_path(args.out))
    if not 0.0 <= args.val_fraction < 1.0:
        print("--val-fraction must be between 0 and 1 (0.15 means 15%)")
        return 2
    if args.limit_per_class < 0:
        print("--limit-per-class cannot be negative")
        return 2
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
