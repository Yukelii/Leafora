#!/usr/bin/env python3
"""Render contact sheets of a class folder, so wrong labels can be spotted fast.

PlantDoc's labels are known to be noisy: a few photos sit in the wrong class and
a few show a whole plant instead of one leaf. Deleting those by hand is worth
more than any amount of tuning - but opening 741 files one at a time is too slow
to actually happen. This builds one picture per sheet, numbered, so a whole class
can be judged in a glance.

Every tile carries its number and the file it is, so a bad photo can go straight
into `--reject` and be swept out with `--move-to`.

Usage (inside backend, using the project venv):

    # list the classes and how many photos each has
    python -m tools.review_dataset_photos --list

    # one sheet per class, 30 photos each, into datasets/_review/
    python -m tools.review_dataset_photos --class Tomato___Bacterial_spot

    # sheets for every class that PlantDoc contributed to
    python -m tools.review_dataset_photos --plantdoc-only

    # after looking at the sheet, move the obvious mistakes out of the dataset
    python -m tools.review_dataset_photos --class Tomato___Bacterial_spot \
        --reject 3 11 27 --move-to datasets/_rejected

Photos are moved, never deleted, so a mistaken rejection can be undone by
copying the file back out of `datasets/_rejected/`.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "datasets" / "tomato_field_plantdoc"
DEFAULT_SHEETS = REPO_ROOT / "datasets" / "_review"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
TILE = 200
COLUMNS = 5
LABEL_HEIGHT = 22
BACKGROUND = (24, 24, 24)
LABEL_COLOUR = (255, 255, 255)
BADGE_COLOUR = (255, 196, 0)


def resolve_input_path(value: str) -> Path:
    """Resolve a path given on the command line.

    Relative paths are read from the project root, not from `backend`, so
    `--dataset datasets/tomato_field_plantdoc` behaves the same however the
    shell was started.
    """
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path)


def class_folders(dataset: Path, split: str) -> list[Path]:
    base = dataset / split
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir() if p.is_dir())


def is_plantdoc_photo(path: Path) -> bool:
    return path.name.startswith("plantdoc_")


def list_classes(dataset: Path) -> int:
    print(f"Dataset: {dataset}")
    if not dataset.is_dir():
        print("\n! that folder does not exist - nothing to list.")
        return 2
    for split in ("train", "val"):
        folders = class_folders(dataset, split)
        if not folders:
            print(f"\n  no {split}/ folder")
            continue
        print(f"\n{split}/")
        for folder in folders:
            photos = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
            plantdoc = [p for p in photos if is_plantdoc_photo(p)]
            print(f"  {folder.name:<50} {len(photos):>6} photos, {len(plantdoc):>4} from PlantDoc")
    return 0


def build_sheet(photos: list[Path], title: str, destination: Path, per_sheet: int) -> list[Path]:
    """Draw numbered contact sheets. Returns the files written."""
    written: list[Path] = []
    pages = [photos[i:i + per_sheet] for i in range(0, len(photos), per_sheet)] or []
    for page_number, page in enumerate(pages, start=1):
        rows = -(-len(page) // COLUMNS)
        width = COLUMNS * TILE
        height = rows * (TILE + LABEL_HEIGHT) + LABEL_HEIGHT
        sheet = Image.new("RGB", (width, height), BACKGROUND)
        draw = ImageDraw.Draw(sheet)
        draw.text((6, 4), f"{title} - sheet {page_number}/{len(pages)}", fill=LABEL_COLOUR)

        for index, photo in enumerate(page):
            column, row = index % COLUMNS, index // COLUMNS
            x = column * TILE
            y = LABEL_HEIGHT + row * (TILE + LABEL_HEIGHT)
            try:
                with Image.open(photo) as image:
                    thumb = image.convert("RGB")
                    thumb.thumbnail((TILE, TILE))
                    offset_x = x + (TILE - thumb.width) // 2
                    offset_y = y + (TILE - thumb.height) // 2
                    sheet.paste(thumb, (offset_x, offset_y))
            except Exception:
                draw.rectangle([x + 2, y + 2, x + TILE - 2, y + TILE - 2], outline=(90, 90, 90))
                draw.text((x + 8, y + 8), "unreadable", fill=(200, 80, 80))

            number = (page_number - 1) * per_sheet + index + 1
            label = f"{number}. {photo.name[:26]}"
            draw.rectangle([x, y + TILE, x + TILE, y + TILE + LABEL_HEIGHT], fill=BACKGROUND)
            draw.text((x + 3, y + TILE + 5), label, fill=LABEL_COLOUR)
            draw.text((x + 3, y + 3), str(number), fill=BADGE_COLOUR)

        path = destination / f"{title}__sheet{page_number:02d}.jpg"
        sheet.save(path, "JPEG", quality=88)
        written.append(path)
    return written


def review(args: argparse.Namespace) -> int:
    dataset = resolve_input_path(args.dataset)
    split = args.split
    if not dataset.is_dir():
        print(f"! dataset not found: {dataset}")
        return 2

    folders = class_folders(dataset, split)
    if not folders:
        print(f"! no class folders in {dataset / split}")
        return 2

    if args.class_name:
        chosen = [f for f in folders if f.name == args.class_name]
        if not chosen:
            print(f"! no folder named {args.class_name} in {dataset / split}")
            print("\nFolders that do exist:")
            for folder in folders:
                print(f"  - {folder.name}")
            return 2
    else:
        chosen = folders

    sheets_dir = resolve_input_path(args.sheets_dir)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    for folder in chosen:
        photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if args.plantdoc_only:
            photos = [p for p in photos if is_plantdoc_photo(p)]
            if not photos:
                continue
        if not photos:
            print(f"  {folder.name}: no photos, nothing to review")
            continue
        written = build_sheet(photos, folder.name, sheets_dir, args.per_sheet)
        listed = sheets_dir / f"{folder.name}__index.txt"
        with listed.open("w", encoding="utf-8") as handle:
            for number, photo in enumerate(photos, start=1):
                handle.write(f"{number}\t{photo.relative_to(dataset)}\n")
        print(f"  {folder.name}: {len(photos)} photos -> {len(written)} sheet(s)")
        for path in written:
            print(f"    {path}")

    print(f"\nSheets in: {sheets_dir}")
    print("Number -> file map: <class>__index.txt beside each sheet.")
    print("Found a mistake? note the number, then run with --reject.")
    return 0


def reject(args: argparse.Namespace) -> int:
    if not args.class_name:
        print("! --reject needs --class, so the numbers are known to be in that folder.")
        return 2
    dataset = resolve_input_path(args.dataset)
    split = args.split
    folder = dataset / split / args.class_name
    if not folder.is_dir():
        print(f"! no folder at {folder}")
        return 2

    index_path = resolve_input_path(args.sheets_dir) / f"{args.class_name}__index.txt"
    if not index_path.is_file():
        print(f"! no number list at {index_path}")
        print("  Run the review step first; it writes the list.")
        return 2
    mapping: dict[int, str] = {}
    with index_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if "\t" not in line:
                continue
            number, relative = line.rstrip("\n").split("\t", 1)
            if number.isdigit():
                mapping[int(number)] = relative

    move_to = resolve_input_path(args.move_to)
    move_to.mkdir(parents=True, exist_ok=True)
    moved = missing = 0
    for number in args.reject:
        relative = mapping.get(number)
        if relative is None:
            print(f"  {number}: not on the list for {args.class_name}")
            missing += 1
            continue
        source = dataset / relative
        if not source.is_file():
            print(f"  {number}: already gone ({relative})")
            missing += 1
            continue
        shutil.move(str(source), str(move_to / source.name))
        moved += 1
        print(f"  {number}: moved {source.name}")

    print(f"\nMoved {moved} file(s) to {move_to}, {missing} skipped.")
    print("Nothing was deleted - copy a file back if you rejected it by mistake.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render numbered contact sheets of a dataset class, then retire bad photos.",
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET),
                        help=f"dataset to read (default: {DEFAULT_DATASET})")
    parser.add_argument("--split", default="train", choices=["train", "val"],
                        help="which half to look at (default: train)")
    parser.add_argument("--class", dest="class_name", default=None,
                        help="one class folder; leave out to do every class")
    parser.add_argument("--per-sheet", type=int, default=30,
                        help="photos per sheet (default: 30)")
    parser.add_argument("--sheets-dir", default=str(DEFAULT_SHEETS),
                        help=f"where sheets and number lists go (default: {DEFAULT_SHEETS})")
    parser.add_argument("--plantdoc-only", action="store_true",
                        help="only the photos PlantDoc contributed")
    parser.add_argument("--list", action="store_true",
                        help="list classes and counts, then stop")
    parser.add_argument("--reject", nargs="*", type=int, default=None,
                        help="numbers from the sheet to move out of the dataset")
    parser.add_argument("--move-to", default="datasets/_rejected",
                        help="where rejected photos go (default: datasets/_rejected)")
    args = parser.parse_args(argv)

    if args.list:
        return list_classes(resolve_input_path(args.dataset))
    if args.reject is not None:
        return reject(args)
    return review(args)


if __name__ == "__main__":
    raise SystemExit(main())
