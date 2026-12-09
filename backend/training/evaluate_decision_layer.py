"""Measure the decision layer on real field photos.

Three questions this answers with numbers, not opinions:

1. Of the wrong confident answers the model gives, how many does the confidence
   gate convert into "uncertain" (i.e. stop telling the user a wrong disease)?
2. Which confidence/margin pair should the gate actually use? The shipped
   ``0.75 / 0.15`` was picked by hand, so this script sweeps the whole grid and
   reports what each pair buys in accuracy and what it costs in coverage.
3. How often is the symptom checklist alone right, when answers are supplied?

The checklist cannot be measured honestly without human answers, so this script
measures it with a *simulated* answerer that answers from the true label. Those
numbers are reported separately and labelled as an upper bound, never as
accuracy of the system.

The sweep is a trade, never a free win
--------------------------------------
A higher threshold refuses more photos. Coverage is the share of photos that
still get an answer; accuracy is how often those answers are right. Choosing an
operating point means choosing how many farmers get "retake the photo" instead
of a guess. The recommendation in the output is the widest coverage that still
reaches the target accuracy, and it is only a suggestion: the thresholds are not
changed for you.

Usage:
    python -m training.evaluate_decision_layer
    python -m training.evaluate_decision_layer --limit 400
    python -m training.evaluate_decision_layer --target-accuracy 0.95 --target-coverage 0.60
    python -m training.evaluate_decision_layer --no-sweep
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from app.decision.diagnosis import DiagnosisEngine, DiagnosisSettings
from app.decision.symptoms import ALL_CLASSES, QUESTIONS
from training.config import RESULTS_DIR, FIELD_VAL_DIR

#: Threshold grid the sweep walks. Coarse enough to read on screen, fine enough
#: to see where the accuracy cliff is.
SWEEP_CONFIDENCE = (0.50, 0.95, 0.05)
SWEEP_MARGIN = (0.00, 0.30, 0.05)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=str(settings.model_path),
        help="Exported model to evaluate (default: the one the API loads).",
    )
    parser.add_argument("--val-dir", default=None, help="Override the folder to score. The watch-set rule still applies.")
    parser.add_argument(
        "--split",
        choices=("test", "val"),
        default="test",
        help=(
            "Folder to score. 'test' is the held-out photos carved once out of train "
            "(the only honest number). 'val' is the watch set early stopping and the "
            "threshold sweep both touched, so it is optimistic - it needs --allow-val."
        ),
    )
    parser.add_argument(
        "--allow-val",
        action="store_true",
        help="Permit scoring the watch set (field/val). For tuning and diagnosis, never for a headline.",
    )
    parser.add_argument(
        "--allow-stale-model",
        action="store_true",
        help="Score a model older than the test split, knowing its number is not honest.",
    )
    parser.add_argument("--limit", type=int, default=0, help="0 means every image.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tag", default="decision_layer")
    parser.add_argument(
        "--target-accuracy",
        type=float,
        default=0.92,
        help="Accuracy the recommended operating point must reach (default 0.92).",
    )
    parser.add_argument(
        "--target-coverage",
        type=float,
        default=0.70,
        help="Share of photos that should still get an answer (default 0.70).",
    )
    parser.add_argument(
        "--no-sweep",
        action="store_true",
        help="Measure the shipped thresholds only, without writing the sweep file.",
    )
    return parser.parse_args()


def list_images(val_dir: Path) -> tuple[list[Path], list[str], list[str]]:
    paths: list[Path] = []
    labels: list[str] = []
    class_names = sorted(entry.name for entry in val_dir.iterdir() if entry.is_dir())
    for class_name in class_names:
        for file_path in sorted((val_dir / class_name).glob("*")):
            if file_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                paths.append(file_path)
                labels.append(class_name)
    return paths, labels, class_names


def _grid(limits: tuple[float, float, float]) -> list[float]:
    """Walk a start/stop/step triplet as whole steps, so no 0.7500001 sneaks in."""
    start, stop, step = limits
    count = int(round((stop - start) / step)) + 1
    return [round(start + index * step, 4) for index in range(count)]


def sweep_gate(
    photos: list[tuple[dict[str, float], str]],
    confidences: list[float],
    margins: list[float],
) -> list[dict[str, Any]]:
    """Re-decide every photo under every threshold pair, using the real gate.

    The gate itself is reused rather than re-implemented, so a sweep row always
    means exactly what the app would have done at those settings.
    """
    total = len(photos)
    rows: list[dict[str, Any]] = []
    for confidence in confidences:
        for margin in margins:
            engine = DiagnosisEngine(
                DiagnosisSettings(min_confidence=confidence, min_margin=margin)
            )
            answered = 0
            right = 0
            for photo, true_label in photos:
                verdict = engine.evaluate(photo)
                if verdict.status != "confident":
                    continue
                answered += 1
                if verdict.predicted_class == true_label:
                    right += 1
            rows.append(
                {
                    "min_confidence": confidence,
                    "min_margin": margin,
                    "answered": answered,
                    "coverage": round(answered / total, 6) if total else 0.0,
                    "answered_accuracy": round(right / answered, 6) if answered else 0.0,
                    "wrong_answered": answered - right,
                }
            )
    return rows


def choose_operating_point(
    rows: list[dict[str, Any]], target_accuracy: float, target_coverage: float
) -> dict[str, Any]:
    """Pick the pair the user should consider, and say honestly how it was picked.

    Preference order: both targets met (widest coverage wins), then accuracy
    target only (widest coverage), then coverage target only (highest accuracy),
    and finally the most accurate pair in the grid. The fallback never pretends
    a target was met: ``targets_met`` says which of them actually held.
    """
    usable = [row for row in rows if row["answered"] > 0]
    if not usable:
        return {"row": None, "reason": "No threshold pair answered a single photo."}

    both = [
        row
        for row in usable
        if row["answered_accuracy"] >= target_accuracy and row["coverage"] >= target_coverage
    ]
    if both:
        best = max(both, key=lambda r: (r["coverage"], r["answered_accuracy"]))
        met = {"answered_accuracy": True, "coverage": True}
        reason = (
            f"Widest coverage that still reaches {target_accuracy:.0%} accuracy "
            f"and {target_coverage:.0%} coverage."
        )
    else:
        accurate = [r for r in usable if r["answered_accuracy"] >= target_accuracy]
        wide = [r for r in usable if r["coverage"] >= target_coverage]
        if accurate:
            best = max(accurate, key=lambda r: (r["coverage"], r["min_confidence"]))
            met = {"answered_accuracy": True, "coverage": False}
            reason = (
                f"No pair reaches {target_coverage:.0%} coverage at "
                f"{target_accuracy:.0%} accuracy. This is the widest coverage that "
                f"holds the accuracy target."
            )
        elif wide:
            best = max(wide, key=lambda r: (r["answered_accuracy"], r["coverage"]))
            met = {"answered_accuracy": False, "coverage": True}
            reason = (
                f"No pair holds {target_accuracy:.0%} accuracy. This is the most "
                f"accurate pair that still answers {target_coverage:.0%} of photos."
            )
        else:
            best = max(usable, key=lambda r: (r["answered_accuracy"], r["coverage"]))
            met = {"answered_accuracy": False, "coverage": False}
            reason = (
                "Neither target is reachable at any threshold on this split. This is "
                "the most accurate pair available; the model, not the gate, is the "
                "limit here."
            )
    return {"row": best, "reason": reason, "targets_met": met}


def pareto_frontier(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the rows nobody beats: more coverage *and* more accuracy.

    This is the useful view of a sweep: every other row is a worse bargain than
    one of these, so the user only has to choose along this short line.

    The walk starts at the widest coverage and works inward, keeping a row only
    when it is more accurate than every row that covers more photos. Sorting the
    other way round would throw that staircase away.
    """
    ordered = sorted(rows, key=lambda r: r["coverage"], reverse=True)
    frontier: list[dict[str, Any]] = []
    best_accuracy = -1.0
    for row in ordered:
        if row["answered_accuracy"] > best_accuracy:
            frontier.append(row)
            best_accuracy = row["answered_accuracy"]
    return frontier


def find_row(rows: list[dict[str, Any]], confidence: float, margin: float) -> dict[str, Any] | None:
    for row in rows:
        if (
            abs(row["min_confidence"] - confidence) < 1e-9
            and abs(row["min_margin"] - margin) < 1e-9
        ):
            return row
    return None


def report_sweep(
    rows: list[dict[str, Any]],
    frontier: list[dict[str, Any]],
    choice: dict[str, Any],
    current: dict[str, Any] | None,
    split: str = "test",
) -> str:
    lines = [
        "=" * 70,
        "LEAFORA - CONFIDENCE GATE THRESHOLD SWEEP",
        "=" * 70,
        f"Threshold pairs scored         : {len(rows)}",
        f"Pairs on the useful frontier   : {len(frontier)}",
        "",
        "The front line (each row beats every row above it):",
        f"  {'coverage':>9}  {'accuracy':>9}  {'conf':>6}  {'margin':>7}  {'wrong let through':>17}",
    ]
    for row in frontier:
        lines.append(
            f"  {row['coverage'] * 100:8.1f}%  {row['answered_accuracy'] * 100:8.2f}%  "
            f"{row['min_confidence']:6.2f}  {row['min_margin']:7.2f}  "
            f"{row['wrong_answered']:17d}"
        )

    if current is not None:
        lines += [
            "",
            f"Shipped setting ({current['min_confidence']:.2f} / "
            f"margin {current['min_margin']:.2f}):",
            f"  {current['coverage'] * 100:.1f}% answered at "
            f"{current['answered_accuracy'] * 100:.2f}% accuracy "
            f"({current['wrong_answered']} wrong answers let through)",
        ]

    row = choice.get("row")
    if row is None:
        lines += ["", "RECOMMENDED: none - no pair answered a single photo."]
    else:
        lines += [
            "",
            f"RECOMMENDED: confidence {row['min_confidence']:.2f} / "
            f"margin {row['min_margin']:.2f}",
            f"  {choice['reason']}",
            f"  Answers {row['coverage'] * 100:.1f}% of photos at "
            f"{row['answered_accuracy'] * 100:.2f}% accuracy "
            f"({row['wrong_answered']} wrong answers let through)",
        ]
        if current is not None and current["answered_accuracy"] > 0:
            # Both numbers read as "recommended minus shipped": a minus means the
            # recommendation gives up something, a plus means it buys more.
            accuracy_change = (row["answered_accuracy"] - current["answered_accuracy"]) * 100
            coverage_change = (row["coverage"] - current["coverage"]) * 100
            lines.append(
                f"  Against the shipped setting: {accuracy_change:+.2f} points of accuracy, "
                f"{coverage_change:+.1f} points of coverage (plus = more photos answered)."
            )
    if split == "val":
        veredict = [
            "Reminder: this split is the one early stopping watched and the sweep",
            "tunes on, so every number here is optimistic. Re-measure on field/test",
            "before quoting any of it as the system's accuracy.",
        ]
    else:
        veredict = [
            "Reminder: this is the held-out test split - never trained on, never watched",
            "by early stopping. But this sweep DID tune the thresholds on it, so the",
            "recommended operating point is slightly optimistic. For a truly clean score",
            "use the shipped setting reported above, whose thresholds were fixed before",
            "this split was ever scored.",
        ]
    lines += [""] + veredict + ["=" * 70]
    return "\n".join(lines)


def main() -> int:
    args = parse_args()

    from training.eval_guard import check_model_precedes_split, resolve_score_dir

    # Tuning on the watch set is fine - that is what it is for. Quoting a field
    # accuracy from it is not, so this run has to say which one it is doing.
    val_dir, guard_messages = resolve_score_dir(
        split=args.split, allow_val=args.allow_val, override=args.val_dir
    )
    for message in guard_messages:
        print(f"[leafora-decision] {message}")
    if val_dir is None:
        return 1
    if not val_dir.is_dir():
        print(f"[leafora-decision] Field validation folder not found: {val_dir}")
        return 1

    import tensorflow as tf

    model_path = Path(args.model)
    print(f"[leafora-decision] Model: {model_path}")
    stale_messages = check_model_precedes_split(model_path, split=args.split)
    for message in stale_messages:
        print(f"[leafora-decision] {message}")
    if stale_messages and not args.allow_stale_model:
        print(
            "[leafora-decision] Stopping. Re-train on the current train folder, "
            "or pass --allow-stale-model for a diagnosis-only run."
        )
        return 1
    model = tf.keras.models.load_model(model_path, compile=False)
    class_names = list(ALL_CLASSES)

    paths, labels, found = list_images(val_dir)
    if found and sorted(found) != sorted(class_names):
        print(
            "[leafora-decision] WARNING: folder classes differ from the trained "
            f"classes.\nfolder={found}\ntrained={class_names}"
        )
    if args.limit:
        paths, labels = paths[: args.limit], labels[: args.limit]
    print(f"[leafora-decision] Images: {len(paths)}")

    def load(path: str, label: str) -> tuple[np.ndarray, str]:
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.image.resize(image, (256, 256))
        return tf.cast(image, tf.float32) / 255.0, label

    dataset = tf.data.Dataset.from_tensor_slices(
        ([str(p) for p in paths], labels)
    ).map(load, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    probabilities = model.predict(dataset, verbose=0)
    index_of = {name: index for index, name in enumerate(class_names)}

    gate = DiagnosisEngine(DiagnosisSettings())
    total = len(paths)
    correct = 0
    wrong_confident = 0
    wrong_turned_uncertain = 0
    right_confident = 0
    wrong_still_confident = 0
    per_class_wrong: dict[str, int] = {}
    photos: list[tuple[dict[str, float], str]] = []

    for probs, true_label in zip(probabilities, labels):
        photo = {name: float(probs[index_of[name]]) for name in class_names}
        photos.append((photo, true_label))
        verdict = gate.evaluate(photo)
        raw_top = max(photo, key=photo.get)
        if raw_top == true_label:
            correct += 1
        else:
            per_class_wrong[true_label] = per_class_wrong.get(true_label, 0) + 1
        if verdict.status == "confident":
            if verdict.predicted_class == true_label:
                right_confident += 1
            else:
                wrong_still_confident += 1
        elif raw_top != true_label:
            wrong_turned_uncertain += 1

    wrong_total = total - correct
    raw_accuracy = correct / total if total else 0.0
    answered = right_confident + wrong_still_confident
    answered_accuracy = right_confident / answered if answered else 0.0
    coverage = answered / total if total else 0.0

    summary: dict[str, Any] = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "val_dir": str(val_dir),
        "images": total,
        "raw_model_accuracy": round(raw_accuracy, 6),
        "with_gate": {
            "answered": answered,
            "coverage": round(coverage, 6),
            "answered_accuracy": round(answered_accuracy, 6),
            "right_confident": right_confident,
            "wrong_confident": wrong_still_confident,
            "wrong_turned_uncertain": wrong_turned_uncertain,
        },
        "gate_settings": {
            "min_confidence": gate.settings.min_confidence,
            "min_margin": gate.settings.min_margin,
        },
        "note": (
            "Measured on the field validation split. Early stopping monitored this "
            "same split during fine-tuning, so these are validation numbers, not a "
            "fully untouched test result."
        ),
    }

    lines = [
        "=" * 62,
        "LEAFORA - DECISION LAYER ON FIELD IMAGES",
        "=" * 62,
        f"Images                       : {total}",
        f"Raw model accuracy           : {raw_accuracy * 100:.2f}%",
        f"Wrong answers by the model   : {wrong_total}",
        "",
        f"After the confidence gate ({gate.settings.min_confidence:.2f} / "
        f"margin {gate.settings.min_margin:.2f}):",
        f"  Answers given              : {answered} ({coverage * 100:.1f}% of photos)",
        f"  Accuracy of those answers  : {answered_accuracy * 100:.2f}%",
        f"  Wrong and still answered   : {wrong_still_confident}",
        f"  Wrong, now 'uncertain'     : {wrong_turned_uncertain}",
        "=" * 62,
    ]
    print("\n".join(lines))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{args.tag}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[leafora-decision] Wrote {out_path}")

    if not args.no_sweep and photos:
        confidences = _grid(SWEEP_CONFIDENCE)
        margins = _grid(SWEEP_MARGIN)
        print(
            f"[leafora-decision] Sweeping {len(confidences)} confidence values x "
            f"{len(margins)} margins = {len(confidences) * len(margins)} pairs "
            f"over {len(photos)} photos..."
        )
        rows = sweep_gate(photos, confidences, margins)
        frontier = pareto_frontier(rows)
        choice = choose_operating_point(
            rows, args.target_accuracy, args.target_coverage
        )
        current = find_row(
            rows, gate.settings.min_confidence, gate.settings.min_margin
        )
        print(report_sweep(rows, frontier, choice, current, split=args.split))

        sweep_summary: dict[str, Any] = {
            "measured_at": datetime.now(timezone.utc).isoformat(),
            "model_path": str(model_path),
            "val_dir": str(val_dir),
            "images": total,
            "raw_model_accuracy": round(raw_accuracy, 6),
            "grid": {
                "min_confidence": confidences,
                "min_margin": margins,
            },
            "targets": {
                "answered_accuracy": args.target_accuracy,
                "coverage": args.target_coverage,
            },
            "sweep": rows,
            "frontier": frontier,
            "recommended": choice,
            "shipped": current,
            "note": (
                "Coverage is the share of photos that still get an answer; "
                "answered_accuracy is how often those answers are right. A higher "
                "threshold always buys accuracy with coverage, so this is a trade, "
                "not a free gain. "
                + (
                    "Measured on the watch set early stopping reads, so the numbers "
                    "are optimistic."
                    if args.split == "val"
                    else "Measured on the held-out test split. The shipped setting was "
                    "fixed before this split was scored, so it is the clean number; "
                    "the recommended one was picked by this sweep and is slightly "
                    "optimistic."
                )
            ),
        }
        sweep_path = RESULTS_DIR / f"{args.tag}_sweep.json"
        sweep_path.write_text(json.dumps(sweep_summary, indent=2), encoding="utf-8")
        print(f"[leafora-decision] Wrote {sweep_path}")

    # The checklist alone, simulated from the true label. Upper bound only.
    checklist = simulate_checklist_upper_bound(paths, labels)
    checklist_path = RESULTS_DIR / f"{args.tag}_checklist_upper_bound.json"
    checklist_path.write_text(json.dumps(checklist, indent=2), encoding="utf-8")
    print(
        "[leafora-decision] Checklist upper bound (simulated answers): "
        f"{checklist['accuracy'] * 100:.2f}% over {checklist['images']} images"
    )
    print(f"[leafora-decision] Wrote {checklist_path}")
    return 0


def best_option_for(class_name: str) -> dict[str, str]:
    """Pick the option each question would give if the true disease answered.

    This is why the result is an upper bound: a perfect answerer, not a farmer.
    """
    from app.decision.symptoms import score_answers

    answers: dict[str, str] = {}
    for question in QUESTIONS:
        best_key = ""
        best_score = -1.0
        for option in question.options:
            scores = score_answers({question.key: option.key})
            value = scores.get(class_name, 0.0)
            if value > best_score:
                best_score = value
                best_key = option.key
        if best_key:
            answers[question.key] = best_key
    return answers


def simulate_checklist_upper_bound(paths: list[Path], labels: list[str]) -> dict[str, Any]:
    from app.decision.symptoms import score_answers

    cache: dict[str, dict[str, str]] = {}
    correct = 0
    for label in labels:
        answers = cache.get(label)
        if answers is None:
            answers = best_option_for(label)
            cache[label] = answers
        scores = score_answers(answers)
        if max(scores, key=scores.get) == label:
            correct += 1
    return {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "images": len(labels),
        "accuracy": round(correct / len(labels), 6) if labels else 0.0,
        "warning": (
            "UPPER BOUND ONLY. Answers were simulated from the true label, so this "
            "measures whether the checklist is internally consistent, not whether a "
            "real user would be diagnosed correctly. Do not report as system accuracy."
        ),
    }


if __name__ == "__main__":
    raise SystemExit(main())
