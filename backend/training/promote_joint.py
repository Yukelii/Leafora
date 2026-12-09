"""Decide whether the new joint model may replace the model the app serves.

Two questions, in this order, and a NO to either one changes nothing:

1. **Does it fit the system?** The app loads its model with `compile=False` at
   startup and holds it in memory. So this checks that the file loads the same
   way, that it outputs exactly as many classes as `class_names.json` lists,
   that a plain float32 copy stays under the size ceiling, and that one forward
   pass finishes in a reasonable time on this machine.
2. **Is it actually better?** Both models are scored on the SAME held-out folder
   by the same code, and the new model must win by a margin - not a photo finish.

Nothing is overwritten unless both answers are yes. The old model is copied to
`models/exported/previous/` first, so promotion is reversible.

Usage (from `backend/`, inside the environment):

    python -m training.promote_joint                 # dry run: measure and print the verdict
    python -m training.promote_joint --apply         # copy the new model over the served name
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from training import config


def log(message: str) -> None:
    print(f"[leafora-promote] {message}", flush=True)


def app_fit_report(model_path: Path, class_names_path: Path) -> tuple[bool, list[str]]:
    """Can the app load this file? Returns (ok, lines to print)."""
    import tensorflow as tf

    lines: list[str] = []
    ok = True

    size = model_path.stat().st_size
    lines.append(f"file size: {size / 1e6:.1f} MB (ceiling {config.MODEL_MAX_BYTES / 1e6:.0f} MB)")
    if size > config.MODEL_MAX_BYTES:
        lines.append("  FAIL - bigger than the ceiling the app can rely on")
        ok = False

    # Exactly how the app loads it.
    started = time.perf_counter()
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        lines.append(f"  FAIL - the app could not load it: {exc}")
        return False, lines
    load_seconds = time.perf_counter() - started
    lines.append(f"loads with compile=False in {load_seconds:.1f}s")

    expected = len(json.loads(class_names_path.read_text(encoding="utf-8")))
    outputs = model.output_shape[-1] if isinstance(model.output_shape, tuple) else None
    lines.append(f"outputs {outputs} classes, class_names.json lists {expected}")
    if outputs != expected:
        lines.append("  FAIL - a mismatch would mislabel every prediction")
        ok = False

    # One forward pass, the way a request would run it.
    import numpy as np

    batch = np.zeros((1, config.IMAGE_SIZE, config.IMAGE_SIZE, 3), dtype="float32")
    started = time.perf_counter()
    model.predict(batch, verbose=0)
    one_inference = time.perf_counter() - started
    lines.append(f"first inference {one_inference:.2f}s (includes graph build)")
    if one_inference > 30.0:
        lines.append("  FAIL - too slow for a request on this machine")
        ok = False

    return ok, lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-model", type=Path, default=config.JOINT_MODEL_PATH)
    parser.add_argument("--served-model", type=Path, default=config.FIELD_MODEL_PATH)
    parser.add_argument("--score-dir", type=Path, default=config.FIELD_TEST_DIR,
                        help="Held-out folder both models are scored on.")
    parser.add_argument("--margin", type=float, default=1.0,
                        help="Points the new model must win by before it may replace the served one.")
    parser.add_argument("--apply", action="store_true",
                        help="Actually copy the new model over the served name.")
    args = parser.parse_args(argv)

    if not args.new_model.is_file():
        log(f"new model not found: {args.new_model} - run training.train_joint first")
        return 1
    if not args.served_model.is_file():
        log(f"served model not found: {args.served_model}")
        return 1
    if not args.score_dir.is_dir():
        log(f"scoring folder not found: {args.score_dir}")
        return 1

    log(f"new model    : {args.new_model}")
    log(f"served model : {args.served_model}")
    log(f"scored on    : {args.score_dir}")

    # --- 1. does it fit the system? -----------------------------------------
    log("Checking that the app can load the new model")
    fits, fit_lines = app_fit_report(args.new_model, config.CLASS_NAMES_PATH)
    for line in fit_lines:
        log(f"  {line}")
    if not fits:
        log("VERDICT: NO - the new model does not fit the app. Nothing was changed.")
        return 1

    # --- 2. is it better, measured the same way for both? -------------------
    from training import evaluate_field

    scores = {}
    for label, path in (("new", args.new_model), ("served", args.served_model)):
        log(f"Scoring the {label} model ...")
        code = evaluate_field.main([
            "--model", str(path),
            "--tag", f"promote_{label}",
            "--score-dir", str(args.score_dir),
            "--allow-stale-model",
        ])
        if code != 0:
            log(f"scoring the {label} model failed - nothing was changed")
            return 1
        summary = json.loads(
            (config.RESULTS_DIR / f"field_evaluation_promote_{label}.json").read_text(encoding="utf-8")
        )
        scores[label] = {
            "accuracy": summary["metrics"].get("accuracy", 0.0),
            "images": summary["field_validation_images"],
        }

    new_acc = scores["new"]["accuracy"] * 100
    served_acc = scores["served"]["accuracy"] * 100
    gain = new_acc - served_acc
    log(f"new model    : {new_acc:.2f}% on {scores['new']['images']} photos")
    log(f"served model : {served_acc:.2f}% on {scores['served']['images']} photos")
    log(f"gain         : {gain:+.2f} points (needs {args.margin:+.2f})")

    if gain < args.margin:
        log(f"VERDICT: NO - the new model did not win by {args.margin} points. "
            "The app keeps the model it serves today.")
        _write_verdict(new_acc, served_acc, gain, args, promoted=False)
        return 0

    # --- 3. promote, keeping the old model ----------------------------------
    log("VERDICT: YES - the new model is better and fits the app")
    if not args.apply:
        log("Dry run: add --apply to copy it over the served name.")
        _write_verdict(new_acc, served_acc, gain, args, promoted=False)
        return 0

    previous_dir = config.EXPORT_DIR / "previous"
    previous_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = previous_dir / f"{args.served_model.stem}_{stamp}{args.served_model.suffix}"
    shutil.copyfile(args.served_model, backup)
    log(f"old model backed up -> {backup}")

    shutil.copyfile(args.new_model, args.served_model)
    log(f"promoted -> {args.served_model}")
    log("Restart the backend so it loads the new model.")

    _write_verdict(new_acc, served_acc, gain, args, promoted=True)
    return 0


def _write_verdict(new_acc: float, served_acc: float, gain: float, args, promoted: bool) -> None:
    verdict = {
        "decided_at": datetime.now(timezone.utc).isoformat(),
        "new_model": str(args.new_model),
        "served_model": str(args.served_model),
        "scored_dir": str(args.score_dir),
        "new_accuracy": round(new_acc, 4),
        "served_accuracy": round(served_acc, 4),
        "gain_points": round(gain, 4),
        "required_margin": args.margin,
        "promoted": promoted,
    }
    path = config.RESULTS_DIR / "promotion_verdict.json"
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
