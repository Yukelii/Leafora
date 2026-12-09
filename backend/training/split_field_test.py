"""Carve a real test set out of the field photos, once, and never train on it.

Why this exists
----------------
``field/val`` does three jobs today: early stopping watches it, the threshold
sweep tunes the gate on it, and the final score is quoted from it. A number
produced from a set that already steered the training is an optimistic number,
not a test number.

This script MOVES a fixed share of every class out of ``field/train`` into
``field/test`` (moved, not copied, so those photos really leave the training
set). ``field/train`` stays the teaching set, ``field/val`` stays the watch set,
and ``field/test`` becomes the only folder a quoted score may come from.

The split is deterministic: the same seed and the same files always produce the
same test set. The list of moved files is written to a manifest so the exact
split can be reproduced or re-checked later, without re-running this script.

Usage
-----
    python -m training.split_field_test              # dry run, prints the plan
    python -m training.split_field_test --apply      # actually move the files
    python -m training.split_field_test --apply --fraction 0.15 --seed 1337
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

TAG = "[leafora-split]"


def log(message: str) -> None:
    print(f"{TAG} {message}")


def class_dirs(root: Path) -> list[Path]:
    return sorted(entry for entry in root.iterdir() if entry.is_dir())


def images_in(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def plan_split(train_dir: Path, fraction: float, seed: int) -> dict[str, list[Path]]:
    """Pick the test files per class. Deterministic for the same seed."""
    picked: dict[str, list[Path]] = {}
    for index, folder in enumerate(class_dirs(train_dir)):
        files = images_in(folder)
        if not files:
            continue
        # A per-class generator: picking class A cannot change what class B gets,
        # so adding or removing one class later leaves the other splits intact.
        rng = random.Random(seed + index)
        take = max(1, round(len(files) * fraction))
        take = min(take, len(files))
        picked[folder.name] = sorted(rng.sample(files, take))
    return picked


def verify_existing_split(train_dir: Path, test_dir: Path) -> list[str]:
    """Check a test folder from an earlier run, so a re-run can skip safely.

    A notebook that is run a second time must not fail here, but it also must
    not quietly accept a broken split. This reports every problem it finds;
    an empty list means the existing split is consistent and can be kept.
    """
    problems: list[str] = []
    for test_class in class_dirs(test_dir):
        test_files = images_in(test_class)
        if not test_files:
            problems.append(f"test class has no photos: {test_class.name}")
            continue
        train_class = train_dir / test_class.name
        if not train_class.is_dir():
            problems.append(f"test class has no matching train class: {test_class.name}")
            continue
        train_names = {path.name for path in images_in(train_class)}
        clash = sorted(name for name in (path.name for path in test_files) if name in train_names)
        if clash:
            problems.append(f"{len(clash)} photo(s) sit in both train and test for {test_class.name}")
    if not any(images_in(folder) for folder in class_dirs(test_dir)):
        problems.append(f"test folder exists but holds no photos: {test_dir}")
    return problems


def write_manifest(
    manifest_path: Path,
    train_dir: Path,
    val_dir: Path,
    test_dir: Path,
    fraction: float,
    seed: int,
    train_before: int,
    train_after: int,
    test_photos: int,
    per_class: dict[str, int],
    files: list[str],
    made_by: str,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "The only folder a quoted field score may come from. Never trained on, never watched.",
        "made_by": made_by,
        "fraction": fraction,
        "seed": seed,
        "train_dir": str(train_dir),
        "val_dir": str(val_dir),
        "test_dir": str(test_dir),
        "train_before": train_before,
        "train_after": train_after,
        "test_photos": test_photos,
        "per_class": per_class,
        "files": files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def apply_split(picked: dict[str, list[Path]], train_dir: Path, test_dir: Path) -> None:
    for class_name, files in picked.items():
        target_dir = test_dir / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for source in files:
            target = target_dir / source.name
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite an existing test photo: {target}")
            shutil.move(str(source), str(target))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fraction", type=float, default=0.15, help="Share of each class moved to test (default 0.15).")
    parser.add_argument("--seed", type=int, default=1337, help="Seed for the split (default 1337).")
    parser.add_argument("--apply", action="store_true", help="Move the files. Without this it is a dry run.")
    parser.add_argument(
        "--manifest",
        default=None,
        help="Where to write the list of moved files (default: training/results/field_test_manifest.json).",
    )
    args = parser.parse_args()

    from training import config

    train_dir = config.FIELD_TRAIN_DIR
    val_dir = config.FIELD_VAL_DIR
    test_dir = config.FIELD_TEST_DIR
    manifest_path = Path(args.manifest) if args.manifest else config.RESULTS_DIR / "field_test_manifest.json"

    if not train_dir.is_dir():
        log(f"Field train folder not found: {train_dir}")
        return 1
    if not (0.0 < args.fraction < 1.0):
        log(f"fraction must be between 0 and 1, got {args.fraction}")
        return 1
    # A second run of the same notebook hits this. Skipping is safe when the
    # split on disk is consistent: the test photos are already out of train,
    # so nothing new can be learned from them. A broken split is still refused.
    if test_dir.exists() and any(test_dir.rglob("*")):
        problems = verify_existing_split(train_dir, test_dir)
        test_total = sum(len(images_in(folder)) for folder in class_dirs(test_dir))
        train_total = sum(len(images_in(folder)) for folder in class_dirs(train_dir))
        if problems:
            log(f"Test folder is not empty and the split does not look right: {test_dir}")
            for problem in problems:
                log(f"  - {problem}")
            log("Move that folder away first if you really want to redo the split.")
            return 1
        log(f"Test folder is already there: {test_dir}")
        log(f"Existing split kept - {test_total} test photos, {train_total} left in train.")
        # The dates in this file are what the stale-model guard compares against,
        # so a re-run must write its own record instead of leaving an old one.
        write_manifest(
            manifest_path=manifest_path,
            train_dir=train_dir,
            val_dir=val_dir,
            test_dir=test_dir,
            fraction=args.fraction,
            seed=args.seed,
            train_before=train_total + test_total,
            train_after=train_total,
            test_photos=test_total,
            per_class={folder.name: len(images_in(folder)) for folder in class_dirs(test_dir)},
            files=sorted(
                str(path.relative_to(test_dir))
                for folder in class_dirs(test_dir)
                for path in images_in(folder)
            ),
            made_by="existing split kept (test folder was already there)",
        )
        log(f"Split record refreshed: {manifest_path}")
        log("Nothing was moved. This is what a second run of the notebook should print.")
        return 0

    picked = plan_split(train_dir, args.fraction, args.seed)
    if not picked:
        log(f"No class folders with photos under {train_dir}")
        return 1

    total_train_before = sum(len(images_in(folder)) for folder in class_dirs(train_dir))
    total_test = sum(len(files) for files in picked.values())

    log(f"Train folder: {train_dir}  ({total_train_before} photos)")
    log(f"Val folder (untouched): {val_dir}")
    log(f"Test folder: {test_dir}")
    log(f"Moving {args.fraction:.0%} of each class, seed {args.seed}")
    log("")
    log(f"{'class':<48}{'train':>8}{'-> test':>10}{'left':>8}")
    for class_name, files in picked.items():
        before = len(images_in(train_dir / class_name))
        log(f"{class_name:<48}{before:>8}{len(files):>10}{before - len(files):>8}")
    log("")
    log(f"Total moved: {total_test} of {total_train_before} train photos ({total_test / total_train_before:.1%})")
    log(f"Train after the split: {total_train_before - total_test} photos")

    if not args.apply:
        log("")
        log("DRY RUN - nothing moved. Add --apply to make the split.")
        return 0

    apply_split(picked, train_dir, test_dir)

    # Prove the move lost nothing: the two folders must add up to what train had.
    total_train_after = sum(len(images_in(folder)) for folder in class_dirs(train_dir))
    total_test_after = sum(len(images_in(folder)) for folder in class_dirs(test_dir))
    if total_train_after + total_test_after != total_train_before:
        log(f"Photo count mismatch! train {total_train_after} + test {total_test_after} != {total_train_before}")
        return 1

    write_manifest(
        manifest_path=manifest_path,
        train_dir=train_dir,
        val_dir=val_dir,
        test_dir=test_dir,
        fraction=args.fraction,
        seed=args.seed,
        train_before=total_train_before,
        train_after=total_train_after,
        test_photos=total_test_after,
        per_class={name: len(files) for name, files in picked.items()},
        files=sorted(str(path.relative_to(train_dir)) for files in picked.values() for path in files),
        made_by="split made (files moved out of train)",
    )

    log("")
    log(f"Split done: {total_test_after} test photos, {total_train_after} left for training")
    log(f"Manifest written: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
