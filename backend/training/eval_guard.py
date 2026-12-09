"""Decide which folder a field score may be quoted from.

``field/val`` is the watch set: early stopping reads it every epoch and the
threshold sweep tunes on it, so a score taken from it is optimistic by
construction. ``field/test`` is carved out of ``train`` once by
``training/split_field_test.py`` and is never trained on or watched, so it is the
only honest place to quote a number from.

This module is deliberately tiny: both scoring scripts ask it for a folder and
print back what it says, so the rule lives in one place instead of two.
"""

from __future__ import annotations

from pathlib import Path

from training import config

SPLITS = ("test", "val")

TEST_HELP = (
    "Score the held-out test photos (field/test). Created once by "
    "`python -m training.split_field_test`, never trained on, never watched."
)
VAL_HELP = (
    "Score the watch set (field/val). Early stopping reads this folder every epoch "
    "and the threshold sweep tunes on it, so the number is optimistic - it is for "
    "diagnosis, not for quoting. Requires --allow-val."
)


def check_model_precedes_split(
    model_path: str | Path,
    split: str = "test",
    allow_stale: bool = False,
) -> list[str]:
    """Warn when the model may have been trained on the test photos.

    The test split is carved out of ``train`` at one specific moment. A model whose
    file is older than that moment was trained on files that were still inside
    ``train`` - including the ones later moved into ``test`` - so scoring it on
    ``test`` measures memorisation, not generalisation. The 98.13% first quoted
    for this project came from exactly that: a model dated Nov 5, a split made
    Dec 8.

    Returns the lines to print. It only warns: a stale model is still useful for
    diagnosis, and refusing outright would block that.
    """
    if split != "test":
        return []

    model = Path(model_path)
    manifest = config.RESULTS_DIR / "field_test_manifest.json"
    if not model.is_file() or not manifest.is_file():
        return []

    split_made = manifest.stat().st_mtime
    model_made = model.stat().st_mtime
    if model_made >= split_made:
        return []

    days = (split_made - model_made) / 86400.0
    lines = [
        "WARNING: this model is older than the test split, so its score is NOT honest.",
        f"         model file  : {model.name} ({_stamp(model_made)})",
        f"         test carved : {_stamp(split_made)}, {days:.0f} days later",
        "         The model was trained while these test photos were still in train,",
        "         so it has already seen them. Re-train before quoting this number.",
    ]
    if allow_stale:
        lines.append("         Proceeding anyway (--allow-stale-model): treat it as diagnosis only.")
    return lines


def _stamp(seconds: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(seconds).strftime("%Y-%m-%d")


def resolve_score_dir(
    split: str = "test",
    allow_val: bool = False,
    override: str | Path | None = None,
) -> tuple[Path | None, list[str]]:
    """Return ``(folder, messages)``. ``folder`` is None when the run must stop.

    ``override`` wins over ``split`` so an ad-hoc folder can be scored - but if it
    is the watch set, the same rule applies.
    """
    messages: list[str] = []
    # An explicit --score-dir is an ad-hoc folder the caller named on purpose (the
    # real-world PlantDoc photos, or the holdout half of val). Even when an env var
    # such as FIELD_DATASET_DIR moves config.FIELD_VAL_DIR onto that exact path, the
    # watch-set rule is about the tomato_field watch set, not about this folder.
    explicit = override is not None

    if override is not None:
        folder = Path(override)
    elif split == "test":
        folder = config.FIELD_TEST_DIR
    elif split == "val":
        folder = config.FIELD_VAL_DIR
    else:
        return None, [f"Unknown split {split!r}. Choose one of: {', '.join(SPLITS)}."]

    is_watch_set = not explicit and folder.resolve() == config.FIELD_VAL_DIR.resolve()

    if is_watch_set:
        if not allow_val:
            return None, [
                f"That folder is the watch set: {folder}",
                "Early stopping watched these photos and the threshold sweep tuned on them,",
                "so a score from them is optimistic. Quote field/test instead:",
                "    python -m training.split_field_test --apply   (once)",
                "To score the watch set anyway - for diagnosis, not for a headline - add --allow-val.",
            ]
        messages.append("WARNING: scoring the WATCH SET, not the test set. This number is optimistic.")
        messages.append("         Do not quote it as field accuracy. Set --split test for the honest number.")
    elif not explicit and split == "test" and not folder.is_dir():
        return None, [
            f"Test folder not found: {folder}",
            "It is made once from the training photos:",
            "    python -m training.split_field_test            (dry run, shows the plan)",
            "    python -m training.split_field_test --apply    (moves the files)",
        ]

    if not folder.is_dir():
        return None, [f"Folder not found: {folder}"]

    return folder, messages
