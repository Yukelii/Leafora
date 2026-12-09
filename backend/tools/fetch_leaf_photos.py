"""Download free-licensed tomato leaf photos for the missing / weakest classes.

Why Wikimedia Commons instead of a plain image search: every file there carries a
license (CC-BY-SA or public domain), so you can cite it in a thesis. Photos copied
from a normal image search are copyrighted and cannot legally be shipped in the app.

Every downloaded photo is recorded in a CSV next to the folders, with its title,
author, license and page link - keep that file, it is your attribution list.

Usage (inside backend, with the project venv):

    # what would be downloaded, nothing written yet
    python -m tools.fetch_leaf_photos --dry-run

    # fetch up to 60 photos for every class below
    python -m tools.fetch_leaf_photos --limit 60

    # only the two classes the model cannot output at all
    python -m tools.fetch_leaf_photos --classes Powdery_Mildew Leaf_Miner

Examples are in the QUERIES table. Add your own search wording there if a class
comes back too thin - Commons is a small library, not a farm.

REVIEW BEFORE TRAINING: Commons search matches file titles and descriptions, not
picture content, so a few results are the wrong subject (traps, fruit, whole plants).
Open the folder and delete the wrong ones first - two minutes of sorting beats a
model that learned from a pheromone trap.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
from PIL import Image, UnidentifiedImageError

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "Leafora-thesis-photo-collector/1.0 (student project; contact: local)"
DEFAULT_OUT = Path("datasets") / "tomato_field_aug"
MANIFEST_NAME = "photo_credits.csv"

# Folder name -> Commons search wording. Several queries per class because one
# search rarely fills a whole folder.
QUERIES: dict[str, list[str]] = {
    "Powdery_Mildew": [
        "powdery mildew tomato leaf",
        "tomato powdery mildew",
        "Oidium neolycopersici tomato",
        "Leveillula taurica tomato",
        "white mould tomato leaf",
    ],
    "Leaf_Miner": [
        "tomato leaf miner",
        "Liriomyza tomato leaf mine",
        "tomato leaf miner damage",
        "leaf mine Solanum lycopersicum",
        "serpentine leaf mine tomato",
    ],
    "Target_Spot": [
        "Corynespora cassiicola tomato",
        "target spot tomato leaf",
    ],
    "Early_Blight": [
        "Alternaria solani tomato leaf",
        "early blight tomato",
    ],
    "Late_Blight": [
        "Phytophthora infestans tomato leaf",
        "late blight tomato",
    ],
    "Septoria": [
        "Septoria lycopersici tomato",
        "Septoria leaf spot tomato",
    ],
    "Bacterial_Spot": [
        "Xanthomonas tomato leaf spot",
        "bacterial spot tomato",
    ],
    "Leaf_Mold": [
        "Passalora fulva tomato",
        "tomato leaf mould Cladosporium",
    ],
    "Spider_Mites": [
        "Tetranychus urticae tomato leaf",
        "spider mite damage tomato",
    ],
    "Mosaic_Virus": [
        "tomato mosaic virus leaf",
        "Tomato mosaic virus symptoms",
    ],
    "Yellow_Leaf_Curl_Virus": [
        "Tomato yellow leaf curl virus",
        "TYLCV tomato leaf",
    ],
    "Healthy": [
        "tomato plant leaf Solanum lycopersicum",
        "healthy tomato leaf",
    ],
}

# Names that almost always mean a chart, map or lab bench shot rather than a leaf
# as a phone would see it.
SKIP_TITLE_WORDS = ("map", "chart", "diagram", "graph", "logo", "icon", "svg")


@dataclass
class Options:
    """Tunable knobs, with the defaults spelled out."""

    out: Path = DEFAULT_OUT
    limit: int = 40
    classes: list[str] = field(default_factory=list)
    dry_run: bool = False
    min_side: int = 200
    max_side: int = 900
    pause: float = 0.4
    timeout: float = 20.0


def strip_tags(value: str | None) -> str:
    """Commons returns artist names wrapped in HTML - keep only the text."""
    if not value:
        return ""
    return html.unescape(re.sub("<[^>]+>", "", value)).strip()


def search_files(session: requests.Session, query: str, want: int, options: Options) -> list[dict[str, Any]]:
    """Return image file records for one search query."""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": "6",
        "gsrlimit": str(max(1, min(want, 50))),
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": "1024",
    }
    try:
        response = session.get(API, params=params, timeout=options.timeout)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        print(f"  ! search failed for '{query}': {exc}")
        return []

    pages = payload.get("query", {}).get("pages", [])
    records: list[dict[str, Any]] = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        mime = info.get("mime", "")
        if not info.get("url") or not mime.startswith("image/"):
            continue
        if any(word in page.get("title", "").lower() for word in SKIP_TITLE_WORDS):
            continue
        meta = info.get("extmetadata", {})
        records.append(
            {
                "title": page.get("title", ""),
                "url": info.get("thumburl") or info.get("url"),
                "mime": mime,
                "width": int(info.get("thumbwidth") or info.get("width") or 0),
                "height": int(info.get("thumbheight") or info.get("height") or 0),
                "license": strip_tags(meta.get("LicenseShortName", {}).get("value")),
                "artist": strip_tags(meta.get("Artist", {}).get("value")),
                "page": info.get("descriptionurl", ""),
            }
        )
    return records


def fetch_one(session: requests.Session, record: dict[str, Any], dest: Path, options: Options) -> bool:
    """Download one photo, check it really is an image, shrink it, save it."""
    try:
        response = session.get(record["url"], timeout=options.timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"  ! download failed: {exc}")
        return False

    try:
        image = Image.open(io.BytesIO(response.content))
        image.load()
    except (UnidentifiedImageError, OSError):
        return False

    image = image.convert("RGB")
    if max(image.size) > options.max_side:
        image.thumbnail((options.max_side, options.max_side), Image.LANCZOS)

    stem = re.sub(r"[^A-Za-z0-9_-]", "", record["title"].replace("File:", ""))[:40] or "photo"
    digest = hashlib.sha1(response.content).hexdigest()[:10]
    image.save(dest / f"{stem}_{digest}.jpg", "JPEG", quality=92)
    return True


def collect(stage: str, options: Options, session: requests.Session) -> int:
    """Fill one class folder and return how many photos were saved."""
    queries = QUERIES.get(stage)
    if not queries:
        print(f"  ! no search wording for '{stage}' - add it to QUERIES")
        return 0

    dest = options.out / stage
    if not options.dry_run:
        dest.mkdir(parents=True, exist_ok=True)

    kept = 0
    for query in queries:
        if kept >= options.limit:
            break
        want = min(50, options.limit - kept + 5)
        records = search_files(session, query, want, options)
        print(f"  {query!r}: {len(records)} candidate file(s)")
        for record in records:
            if kept >= options.limit:
                break
            if min(record["width"], record["height"]) < options.min_side:
                continue
            if options.dry_run:
                kept += 1
                continue
            if fetch_one(session, record, dest, options):
                write_credit_row(options, stage, record, dest)
                kept += 1
                time.sleep(options.pause)
    return kept


def write_credit_row(options: Options, stage: str, record: dict[str, Any], dest: Path) -> None:
    """Append one line to the credits CSV, creating the header on first use."""
    manifest = options.out / MANIFEST_NAME
    new_file = not manifest.exists()
    with manifest.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["class", "license", "author", "file_title", "source_page", "folder"])
        writer.writerow(
            [
                stage,
                record["license"] or "unstated",
                record["artist"] or "unstated",
                record["title"],
                record["page"],
                str(dest),
            ]
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download free-licensed tomato leaf photos.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder to fill")
    parser.add_argument("--limit", type=int, default=40, help="max photos per class")
    parser.add_argument("--classes", nargs="*", default=[], help="only these folder names")
    parser.add_argument("--dry-run", action="store_true", help="list candidates, write nothing")
    parser.add_argument("--min-side", type=int, default=200, help="skip smaller images")
    args = parser.parse_args(argv)

    options = Options(out=args.out, limit=args.limit, classes=args.classes, dry_run=args.dry_run, min_side=args.min_side)
    wanted = options.classes or list(QUERIES)

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    print(f"target folder : {options.out.resolve()}")
    print(f"mode          : {'DRY RUN (nothing written)' if options.dry_run else 'download'}")
    print(f"per class     : {options.limit}")

    total = 0
    for stage in wanted:
        print(f"\n[{stage}]")
        before = 0
        folder = options.out / stage
        if folder.exists():
            before = sum(1 for _ in folder.glob("*.jpg"))
        kept = collect(stage, options, session)
        total += kept
        if not options.dry_run:
            print(f"  saved {kept} new photo(s); folder now holds {before + kept}")
        else:
            print(f"  would fetch up to {kept} photo(s)")

    print(f"\ndone: {total} photo(s) handled")
    if not options.dry_run and total:
        print(f"credits list: {(options.out / MANIFEST_NAME).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
