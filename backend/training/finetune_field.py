"""Stage 2: fine-tune the lab-trained Leafora model on real (field) photos.

Usage (from `backend/`, inside the virtual environment):

    python -m training.finetune_field

Why this exists: the stage-1 model (the notebook's configuration, trained on
PlantVillage) scores well on lab photos and poorly on real phone photos. Stage 2
keeps every layer stage 1 learned, unfreezes the last DenseNet block, and lets the
field photos adjust it at a very low learning rate.

This is an ADDITION, not the notebook. It is reported separately:

    lab   accuracy  <- training/evaluate.py      (stage 1, the notebook's setup)
    field accuracy  <- training/evaluate_field.py

What it does:
    1. load the exported stage-1 model (so stage 1 is never overwritten)
    2. mix field photos with lab photos per batch (`FINETUNE_FIELD_SHARE`, default
       0.5), because 4 of the 10 classes have too few field photos to learn from alone
    3. unfreeze DenseNet from `?conv5_block16` onward, keep BatchNorm frozen
    4. Adam at 1e-5, categorical crossentropy, early stopping patience 3
    5. save to models/exported/leafora_densenet121_field.keras
       - unless `--keep-if-better` is passed and the run scores below its own starting
         point: then it goes to models/exported/candidates/ and the model the app
         loads is left alone. A run that collapses must not reach the phone photos.
    6. write training/results/finetune_metadata.json

Nothing is claimed as measured until it runs. The accuracy it prints is real.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import tensorflow as tf

from training import config


def log(message: str) -> None:
    print(f"[leafora-finetune] {message}", flush=True)


def mix_datasets(lab_data, field_data, field_share: float = 0.5):
    """Interleave lab and field batches so every epoch sees both domains.

    `field_share` is the share of the batches that come from real photos: 0.5 means
    one lab batch then one field batch, 0.35 means two lab batches then one field
    batch. It used to be fixed at one-of-each whatever the docstring said, which is
    why a run that meant 25% field actually trained half on real photos - twice the
    pull away from what stage 1 had learned, and it showed in the scores.
    """
    if not 0.0 < field_share <= 1.0:
        raise ValueError(f"field_share must be in (0, 1], got {field_share}")

    lab_batches = iter(lab_data.repeat())
    field_batches = iter(field_data.repeat())

    def generator():
        cycle: list[str] = []
        while True:
            if not cycle:
                # A fixed 8-batch cycle = the same ratio every epoch, not a lucky
                # average, and it lands within one step of any share between 0.1 and 1.0
                # (smaller windows could only give 1/2 or 1/3, so 0.6 became 0.5).
                window = 8
                field_in_window = min(window, max(1, round(window * field_share)))
                cycle = ["field"] * field_in_window + ["lab"] * (window - field_in_window)
            yield next(field_batches) if cycle.pop(0) == "field" else next(lab_batches)

    return tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(None, config.IMAGE_SIZE, config.IMAGE_SIZE, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(None, None), dtype=tf.float32),
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=config.EXPORTED_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=config.FINETUNE_EPOCHS)
    parser.add_argument(
        "--field-sample",
        type=float,
        default=config.FINETUNE_FIELD_SAMPLE,
        help="Share of field/train used for fine-tuning (the rest of field/train is unused).",
    )
    parser.add_argument("--unfreeze-from", default=config.FINETUNE_UNFREEZE_FROM)
    parser.add_argument(
        "--head-only",
        action="store_true",
        help=(
            "Train the classification head only and leave the DenseNet backbone frozen. "
            "The features stage 1 learned survive byte-for-byte, so this run cannot score "
            "invented habits: it either helps a little or does nothing."
        ),
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Train on untouched photos, the way stage 2 ran before image variation.",
    )
    parser.add_argument(
        "--augment-scale",
        type=float,
        default=1.0,
        help="Multiplies every variation strength (1.0 = training/augmentation.py defaults).",
    )
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument(
        "--keep-if-better",
        action="store_true",
        help=(
            "Export the fine-tuned model only when it beats the starting model on the "
            "same field photos. When it does not, the result is written to "
            "models/exported/candidates/ and the model the app loads is left untouched."
        ),
    )
    args = parser.parse_args(argv)

    import numpy as np

    from training.augmentation import augment, describe
    from training.preprocessing import (
        field_class_names,
        load_datasets,
        load_field_datasets,
        take_fraction,
    )

    tf.keras.utils.set_random_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    if not args.base_model.exists():
        log(f"Stage-1 model not found at {args.base_model}.")
        log("Run `python -m training.train` first, or pass --base-model.")
        return 1
    if not config.FIELD_TRAIN_DIR.is_dir():
        log(f"Field training folder not found: {config.FIELD_TRAIN_DIR}")
        return 1

    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    class_names = json.loads(config.CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    log(f"Class order ({len(class_names)} classes) from {config.CLASS_NAMES_PATH}")

    lab_train, _ = load_datasets(config.IMAGE_SIZE, config.BATCH_SIZE)
    field_train_full, field_val = load_field_datasets(config.IMAGE_SIZE, config.BATCH_SIZE)

    if field_class_names() != class_names:
        log("Class order mismatch between the field folder and class_names.json:")
        log(f"  field folder : {field_class_names()}")
        log(f"  class_names  : {class_names}")
        return 1

    field_train, kept, total = take_fraction(field_train_full, args.field_sample)
    log(f"Field fine-tune batches: {kept} of {total} ({args.field_sample:.0%} of field/train)")

    # Vary the training batches only. `field_val` is never passed through here,
    # so the accuracy measured below is still on untouched real photos.
    if config.AUGMENT_ENABLED and not args.no_augment:
        scale = args.augment_scale * config.AUGMENT_SCALE
        strength = (
            {key: value * scale for key, value in describe().items()} if scale != 1.0 else None
        )
        field_train = augment(
            field_train, config.IMAGE_SIZE, strength=strength, seed=config.RANDOM_SEED
        )
        lab_train = augment(
            lab_train, config.IMAGE_SIZE, strength=strength, seed=config.RANDOM_SEED
        )
        log(f"Image variation ON (scale {scale}): {describe(strength)}")
    else:
        log("Image variation OFF: training on untouched photos (the old behaviour)")

    model = tf.keras.models.load_model(args.base_model, compile=False)
    log(f"Loaded stage-1 model: {args.base_model}")

    # Measure the starting point before touching any weight, so "did it help?" is
    # answered by numbers on the same photos, not by hope.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.FINETUNE_LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    baseline = model.evaluate(field_val, verbose=0)
    baseline_accuracy = float(baseline[1])
    log(f"Starting field accuracy (stage-1 model, untouched): {baseline_accuracy * 100:.2f}%")

    # Unfreeze only the top of DenseNet; keep every BatchNorm frozen. Unfreezing
    # BatchNorm with batches this small would move the running statistics and
    # damage what stage 1 learned.
    conv_base = model.layers[0]
    if args.head_only:
        # The safe run: the backbone stays exactly as stage 1 left it and only the
        # small classifier at the top learns. Two runs that unfroze 205 DenseNet
        # layers both collapsed in the first epoch, so the backbone is where the
        # damage happened. This option removes that risk entirely.
        conv_base.trainable = False
        log("Head-only run: the DenseNet backbone stays frozen, only the classifier learns")
    else:
        conv_base.trainable = True
    unfreezing = False
    trainable_count = 0
    for layer in conv_base.layers:
        if args.head_only:
            layer.trainable = False
            continue
        if layer.name.startswith(args.unfreeze_from):
            unfreezing = True
        layer.trainable = unfreezing and not isinstance(
            layer, tf.keras.layers.BatchNormalization
        )
        if layer.trainable:
            trainable_count += 1
    if args.head_only:
        # The head is the layers after the backbone; report what it contains so
        # the log says what is actually being trained.
        #
        # BatchNorm in the head stays FROZEN even with --head-only. The measured
        # collapse: a head-only run scored 50.77% and its exported model 17.7%, and
        # putting those two BatchNorm layers' statistics back recovered 83.07% on
        # the same photos. Only 604 backbone tensors were byte-identical, so the
        # backbone was never the problem. Their running mean was rewritten 35-64%
        # from phone photos, which shifted the Dense inputs. Nothing to gain by
        # moving them.
        trainable_count = 0
        for layer in model.layers[1:]:
            layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
            if layer.trainable and layer.weights:
                trainable_count += 1
        log("Head-only run: head BatchNorm kept frozen, its Dense layers learn")
    log(f"Unfroze {trainable_count} " + ("head layers (backbone frozen)" if args.head_only else f"DenseNet layers from '{args.unfreeze_from}' onward"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.FINETUNE_LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    checkpoint_path = config.CHECKPOINT_DIR / "field_best.keras"
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    log(f"Fine-tuning up to {args.epochs} epochs (lr {config.FINETUNE_LEARNING_RATE}, patience {config.FINETUNE_PATIENCE})")
    started_at = datetime.now(timezone.utc)
    history = model.fit(
        mix_datasets(lab_train, field_train, config.FINETUNE_FIELD_SHARE),
        epochs=args.epochs,
        steps_per_epoch=len(field_train),
        validation_data=field_val,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config.FINETUNE_PATIENCE,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
                verbose=1,
            ),
        ],
        verbose=2,
    )
    finished_at = datetime.now(timezone.utc)
    duration = (finished_at - started_at).total_seconds()
    epochs_completed = len(history.history["loss"])
    log(f"Fine-tuning finished in {duration / 60:.1f} minutes over {epochs_completed} epochs")

    # ModelCheckpoint saved the epoch with the lowest field val_loss. The in-memory
    # model is whatever epoch the run stopped on, which can be a worse one - so the
    # checkpoint is what gets exported and measured. This is where the earlier run
    # lost accuracy: it exported the last epoch instead of the best one.
    if checkpoint_path.exists():
        model = tf.keras.models.load_model(checkpoint_path, compile=False)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=config.FINETUNE_LEARNING_RATE),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        log(f"Reloaded best checkpoint: {checkpoint_path}")

    field_metrics = model.evaluate(field_val, verbose=0)
    metrics = dict(zip(model.metrics_names, [float(v) for v in field_metrics]))
    if "compile_metrics" in metrics:
        metrics["accuracy"] = metrics.pop("compile_metrics")
    log(f"Field validation metrics after fine-tuning: {metrics}")

    # Set before the export decision below reads it.
    final_accuracy = float(metrics.get("accuracy", float("nan")))

    if not args.no_export:
        # The decision is made on the same photos as the baseline above, so "better"
        # means better, not a different folder scoring differently.
        improved = final_accuracy > baseline_accuracy
        if args.keep_if_better and not improved:
            destination = config.FINETUNE_CANDIDATE_PATH
            log(
                f"Not exported to {config.FINETUNED_MODEL_PATH.name}: "
                f"{final_accuracy * 100:.2f}% is below the starting {baseline_accuracy * 100:.2f}%."
            )
            log("The model the app loads was left exactly as it was.")
            log(f"This run is kept for reference at {destination}")
        else:
            destination = config.FINETUNED_MODEL_PATH

        destination.parent.mkdir(parents=True, exist_ok=True)
        model.save(destination)
        log(f"Saved fine-tuned model -> {destination}")

        metadata = {
            "model_version": f"{config.MODEL_VERSION}-field",
            "stage": 2,
            "base_model": str(args.base_model),
            "exported_at": finished_at.isoformat(),
            "note": (
                "Stage 2 is an addition to the notebook's configuration, reported "
                "separately from the lab accuracy of stage 1."
            ),
            "image_size": config.IMAGE_SIZE,
            "num_classes": len(class_names),
            "class_names": class_names,
            "learning_rate": config.FINETUNE_LEARNING_RATE,
            "optimizer": "Adam",
            "loss": "categorical_crossentropy",
            "epochs_requested": args.epochs,
            "epochs_completed": epochs_completed,
            "early_stopping": {"monitor": "val_loss", "patience": config.FINETUNE_PATIENCE},
            "unfreeze_from": args.unfreeze_from,
            "head_only": args.head_only,
            "export_path": str(destination),
            "exported_to_app_path": destination == config.FINETUNED_MODEL_PATH,
            "field_share": config.FINETUNE_FIELD_SHARE,
            "field_sample": args.field_sample,
            "augmentation": {
                "enabled": config.AUGMENT_ENABLED and not args.no_augment,
                "scale": args.augment_scale * config.AUGMENT_SCALE,
                "strength": describe(
                    None
                    if args.no_augment
                    else {
                        key: value * args.augment_scale * config.AUGMENT_SCALE
                        for key, value in describe().items()
                    }
                ),
                "applied_to": "train batches only; validation photos untouched",
            },
            "field_train_batches_used": kept,
            "batch_size": config.BATCH_SIZE,
            "field_val_dir": str(config.FIELD_VAL_DIR),
            "field_accuracy_before": round(baseline_accuracy, 4),
            "field_accuracy_after": round(float(metrics.get("accuracy", float("nan"))), 4),
            "field_accuracy_gain": round(
                float(metrics.get("accuracy", float("nan"))) - baseline_accuracy, 4
            ),
            "field_validation_metrics": metrics,
            "history": history.history,
            "training_seconds": round(duration, 1),
            "environment": {
                "python_version": __import__("sys").version.split()[0],
                "tensorflow_version": tf.__version__,
                "gpu_devices": [g.name for g in tf.config.list_physical_devices("GPU")],
            },
        }
        metadata_path = config.RESULTS_DIR / "finetune_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        log(f"Saved metadata -> {metadata_path}")

    log(f"FIELD ACCURACY BEFORE: {baseline_accuracy * 100:.2f}%")
    log(f"FIELD ACCURACY AFTER:  {final_accuracy * 100:.2f}%")
    log(f"CHANGE: {((final_accuracy - baseline_accuracy) * 100):+.2f} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
