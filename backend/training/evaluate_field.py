"""Measure a Leafora model on real (field) photos - the lab-vs-field gap.

Usage (from `backend/`, inside the virtual environment):

    python -m training.evaluate_field                      # the model the API serves
    python -m training.evaluate_field --model models/exported/leafora_densenet121.keras --tag lab_model

Why this exists: the lab-trained model scores ~93% on PlantVillage-style photos.
PlantVillage leaves are flat, evenly lit and photographed on a plain background;
a real phone photo is not. This script measures that difference instead of hiding
it, and writes the number to `training/results/`.

It never trains and never changes the model. It only reports.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from training import config

#: The only model a headline may be quoted from: the one the API actually serves.
#: Before this was fixed, the script defaulted to the lab model while the gate
#: sweep defaulted to the field model, so two scripts scored the same photos and
#: disagreed by 18 points (79.64% vs 98.13%). Both were right - about different models.
SERVED_MODEL_PATH = config.SERVED_MODEL_PATH


def log(message: str) -> None:
    print(f"[leafora-field] {message}", flush=True)


def build_report(y_true: list[int], y_pred: list[int], labels: list[int], names: list[str]):
    """Return (confusion matrix, report text) for the classes present.

    Uses scikit-learn when it is installed and falls back to plain numpy when it is
    not. That fallback exists because this measurement must not die on
    `ModuleNotFoundError: sklearn` - a scoring run that crashes after spending
    minutes loading the model tells you nothing.
    """
    import numpy as np

    index = {label: position for position, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        if actual in index and predicted in index:
            matrix[index[actual], index[predicted]] += 1

    try:
        from sklearn.metrics import classification_report, confusion_matrix

        return confusion_matrix(y_true, y_pred, labels=labels), classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=names,
            digits=4,
            zero_division=0,
        )
    except ImportError:
        log("scikit-learn not installed - building the report with numpy instead")

    lines = [
        f"{'':>16} {'precision':>9} {'recall':>9} {'f1-score':>9} {'support':>9}",
        "",
    ]
    correct_total = 0
    for position, name in enumerate(names):
        support = int(matrix[position].sum())
        predicted_total = int(matrix[:, position].sum())
        correct = int(matrix[position, position])
        correct_total += correct
        precision = correct / predicted_total if predicted_total else 0.0
        recall = correct / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        )
        lines.append(
            f"{name:>16} {precision:>9.4f} {recall:>9.4f} {f1:>9.4f} {support:>9d}"
        )

    total = len(y_true)
    accuracy = correct_total / total if total else 0.0
    lines.append("")
    lines.append(f"{'accuracy':>16} {'':>9} {'':>9} {accuracy:>9.4f} {total:>9d}")
    return matrix, "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=SERVED_MODEL_PATH)
    parser.add_argument("--class-names", type=Path, default=config.CLASS_NAMES_PATH)
    parser.add_argument(
        "--tag",
        default="lab_model",
        help="Used in the output file name: field_evaluation_<tag>.json",
    )
    parser.add_argument(
        "--split",
        choices=("test", "val"),
        default="test",
        help=(
            "Folder to score. 'test' is the held-out photos carved once out of train "
            "(the only honest number). 'val' is the watch set early stopping and the "
            "threshold sweep both touched, so it needs --allow-val."
        ),
    )
    parser.add_argument(
        "--allow-val",
        action="store_true",
        help="Permit scoring the watch set (field/val). For diagnosis, never for a headline.",
    )
    parser.add_argument(
        "--val-only",
        action="store_true",
        help=(
            "Score a folder that has only a val/ split. Without this, the folder must "
            "have both train/ and val/ (the fine-tune layout), and an empty train/ stops "
            "the run with 'No images found in directory'."
        ),
    )
    parser.add_argument(
        "--allow-stale-model",
        action="store_true",
        help="Score a model older than the test split, knowing its number is not honest.",
    )
    parser.add_argument(
        "--score-dir",
        type=Path,
        default=None,
        help=(
            "Score this folder instead of the split folder. Used for the holdout half of "
            "val, which no training step ever touched, so no watch-set warning applies."
        ),
    )
    args = parser.parse_args(argv)

    import numpy as np
    import tensorflow as tf

    from training.eval_guard import check_model_precedes_split, resolve_score_dir
    from training.preprocessing import (
        field_class_names,
        load_field_datasets,
        load_field_val_dataset,
    )

    if not args.model.exists():
        log(f"Model not found at {args.model}. Train one first.")
        return 1

    # One rule, one place: a score quoted from field/val is optimistic because
    # early stopping watched it and the threshold sweep tuned on it. The guard
    # points the run at field/test instead unless --allow-val says otherwise.
    score_dir, guard_messages = resolve_score_dir(
        split=args.split, allow_val=args.allow_val, override=args.score_dir
    )
    for message in guard_messages:
        log(message)
    if score_dir is None:
        return 1

    # The test folder is carved out of train AFTER any existing model was trained,
    # so a model older than the split has already seen those photos. That is only
    # true of the real test folder - an ad-hoc folder such as the holdout half of
    # val was never trained on by any model, so no warning applies there.
    if score_dir.resolve() == config.FIELD_TEST_DIR.resolve():
        stale_messages = check_model_precedes_split(args.model, split=args.split)
        for message in stale_messages:
            log(message)
        if stale_messages and not args.allow_stale_model:
            log("Stopping. Re-train on the current train folder, or pass --allow-stale-model.")
            return 1

    class_names = json.loads(args.class_names.read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(args.model, compile=False)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    if args.val_only or args.split == "test" or score_dir != config.FIELD_VAL_DIR:
        # A scoring folder holds photos, not a train split. Build only the val
        # dataset so an empty or absent train/ cannot stop the measurement.
        field_val = load_field_val_dataset(config.IMAGE_SIZE, config.BATCH_SIZE, score_dir)
        dataset_classes = field_class_names(score_dir)
    else:
        _, field_val = load_field_datasets(config.IMAGE_SIZE, config.BATCH_SIZE)
        dataset_classes = field_class_names()

    # Guard against silently mislabelled predictions: the folder order must match
    # the class order the model was trained with.
    if dataset_classes != class_names:
        log("Class order mismatch between the field folder and class_names.json:")
        log(f"  field folder : {dataset_classes}")
        log(f"  class_names  : {class_names}")
        return 1

    log(f"Model: {args.model}")
    log(f"Scored folder: {score_dir}")
    log(f"Images scored ({args.split}): {sum(1 for _ in field_val.unbatch())}")

    evaluation = model.evaluate(field_val, verbose=0)
    metrics = dict(zip(model.metrics_names, [float(v) for v in evaluation]))
    if "compile_metrics" in metrics:
        metrics["accuracy"] = metrics.pop("compile_metrics")

    y_true: list[int] = []
    y_pred: list[int] = []
    confidences: list[float] = []
    for images, labels in field_val:
        probabilities = model.predict(images, verbose=0)
        y_pred.extend(int(i) for i in np.argmax(probabilities, axis=1))
        y_true.extend(int(i) for i in np.argmax(np.asarray(labels), axis=1))
        confidences.extend(float(v) for v in np.max(probabilities, axis=1))

    labels_present = sorted(set(y_true) | set(y_pred))
    names_present = [class_names[i] for i in labels_present]
    matrix, report_text = build_report(y_true, y_pred, labels_present, names_present)

    per_class_accuracy = {}
    for index in labels_present:
        support = sum(1 for value in y_true if value == index)
        correct = sum(1 for t, p in zip(y_true, y_pred) if t == index and p == index)
        per_class_accuracy[class_names[index]] = {
            "support": support,
            "correct": correct,
            "accuracy": round(correct / support, 4) if support else None,
        }

    results_dir = config.RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / f"field_classification_report_{args.tag}.txt"
    report_path.write_text(report_text, encoding="utf-8")

    header = "true\\pred," + ",".join(names_present)
    rows = [header] + [
        names_present[i] + "," + ",".join(str(int(v)) for v in row)
        for i, row in enumerate(matrix)
    ]
    (results_dir / f"field_confusion_matrix_{args.tag}.csv").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )

    summary = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "field (real photos)",
        "field_val_dir": str(config.FIELD_VAL_DIR),
        "scored_dir": str(score_dir),
        "split": args.split,
        "score_is_optimistic": (
            score_dir.resolve() == config.FIELD_VAL_DIR.resolve()
            and args.score_dir is None
        ),
        "model_path": str(args.model),
        "model_version": config.MODEL_VERSION,
        "num_classes": len(class_names),
        "class_names": class_names,
        "field_validation_images": len(y_true),
        "metrics": metrics,
        "per_class": per_class_accuracy,
        "mean_confidence": round(float(np.mean(confidences)), 4) if confidences else None,
        "confusion_matrix": matrix.tolist(),
        "environment": {
            "python_version": __import__("sys").version.split()[0],
            "tensorflow_version": tf.__version__,
            "gpu_devices": [g.name for g in tf.config.list_physical_devices("GPU")],
        },
    }
    summary_path = results_dir / f"field_evaluation_{args.tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    log(report_text)
    log(f"FIELD ACCURACY: {metrics.get('accuracy', float('nan')) * 100:.2f}%")
    log(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
