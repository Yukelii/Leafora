"""Train ONE new model, from scratch, on lab and field photos together.

This is "Plan 2" from `kaggle/improvement-plan.md`. The two-stage design (train on
lab photos, then fine-tune on field photos) is what made every fine-tune collapse:
a head trained on plain grey backgrounds is then dragged by phone photos. Training
one model on both kinds of photo from the first epoch removes that cliff.

Why this run produces an honest number
--------------------------------------
The base is ImageNet weights, not one of our earlier models. Our earlier models were
written before the test photos were moved out of `train`, so they had already seen
them. A model trained from ImageNet has seen none of our photos at all, so its
score on `field/test` is the first number that can be quoted.

What it keeps from the app
--------------------------
* the same architecture (`app.ml.model.build_model`), so inference is unchanged
* 256x256 input, 10 classes, pixel / 255.0 - identical to `app/ml/preprocessing.py`
* class order taken from the dataset folders and checked against
  `app/ml/class_names.json`, so a label can never be silently swapped

Usage (from `backend/`, inside the environment):

    python -m training.train_joint --epochs 12 --field-share 0.5 --augment-scale 1.0
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from training import config
from training.augmentation import DEFAULT_STRENGTH, augment
from training.preprocessing import (
    count_images,
    discover_class_names,
    load_datasets,
    load_field_datasets,
    save_class_names,
)

tf = None  # set inside main(), after the argument parsing


def log(message: str) -> None:
    print(f"[leafora-joint] {message}", flush=True)


def environment_report() -> dict[str, object]:
    """Record the machine, because a run's result is only meaningful with it."""
    import tensorflow as tf_here

    gpus = tf_here.config.list_physical_devices("GPU")
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "tensorflow_version": tf_here.__version__,
        "gpu_devices": [g.name for g in gpus],
        "gpu_available": bool(gpus),
        "random_seed": config.RANDOM_SEED,
    }


def mix_datasets(lab, field, field_share: float, seed: int):
    """Batches from lab and field photos, in the requested proportion.

    Both inputs are repeated, so neither runs dry early - an epoch ends when the
    step count is used up, not when a source does. `steps` is worked out so that
    the source which would run out first still reaches the end of the epoch.
    """
    if not 0.0 < field_share < 1.0:
        raise ValueError(f"field_share must be in (0, 1), got {field_share}")

    lab_batches = int(lab.cardinality().numpy())
    field_batches = int(field.cardinality().numpy())
    if lab_batches <= 0 or field_batches <= 0:
        raise ValueError("a source has zero batches - check the photo folders")

    # How many steps each source could support at this share.
    steps = int(min(lab_batches / (1.0 - field_share), field_batches / field_share))
    if steps <= 0:
        raise ValueError("the requested share leaves no batches to train on")

    mixed = tf.data.Dataset.sample_from_datasets(
        [lab.repeat(), field.repeat()],
        weights=[1.0 - field_share, field_share],
        seed=seed,
    )
    return mixed.take(steps), steps


def combine_validation(lab_val, field_val):
    """Both validation folders as one set, so early stopping watches both worlds."""
    return lab_val.concatenate(field_val)


def freeze_backbone(model) -> int:
    """Freeze every DenseNet layer, keeping the head trainable. Returns the count."""
    frozen = 0
    for layer in model.layers[0].layers:
        if layer.trainable:
            layer.trainable = False
            frozen += 1
    return frozen


def find_block_start(backbone, block_name: str) -> int:
    """Index of the first backbone layer that belongs to `block_name`.

    Keras names DenseNet layers per sub-layer (`conv4_block1_0_bn`,
    `conv4_block1_1_conv`, ...), so there is no layer named exactly
    `conv4_block1`. The 2026-12-09 run asked for `conv4_block1`, matched
    nothing, and only failed in phase 2 - after 14 minutes of warm-up.
    """
    wanted = block_name.strip().lower()
    if not wanted or wanted == "none":
        raise ValueError("no unfreeze block was given")

    for index, layer in enumerate(backbone.layers):
        name = layer.name.lower()
        if name == wanted or name.startswith(wanted + "_"):
            return index

    blocks = sorted({re.match(r"conv\d+_block\d+", layer.name).group(0)
                     for layer in backbone.layers
                     if re.match(r"conv\d+_block\d+", layer.name)})
    raise ValueError(
        f"block {block_name!r} was not found in the backbone. "
        f"Valid block names: {', '.join(blocks) or 'none found'}"
    )


def unfreeze_from(model, block_name: str) -> int:
    """Unfreeze from `block_name` onward, with every Batch Normalization frozen.

    The frozen normalization layers are the lesson from the 2026-12-08 run: a
    trainable BatchNorm rewrites its stored statistics from field photos even
    though its weights look untouched, and that alone took a model from 83% to
    17.7%. Weights moving is intended here; statistics moving is not.
    """
    from tensorflow.keras.layers import BatchNormalization

    backbone = model.layers[0]
    start = find_block_start(backbone, block_name)
    unfrozen = 0
    for layer in backbone.layers[start:]:
        if isinstance(layer, BatchNormalization):
            continue
        layer.trainable = True
        unfrozen += 1
    return unfrozen


def main(argv: list[str] | None = None) -> int:
    global tf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=int(config.JOINT_EPOCHS),
                        help=f"Total epochs (config default {config.JOINT_EPOCHS}).")
    parser.add_argument("--field-share", type=float, default=config.JOINT_FIELD_SHARE,
                        help="Share of training batches from real (field) photos.")
    parser.add_argument("--augment-scale", type=float, default=config.AUGMENT_SCALE,
                        help="Multiplies every augmentation strength. 1.0 = full.")
    parser.add_argument("--warmup-epochs", type=int, default=config.JOINT_WARMUP_EPOCHS,
                        help="Epochs with the backbone frozen, before any unfreezing.")
    parser.add_argument("--unfreeze-from", default=config.JOINT_UNFREEZE_FROM,
                        help="Backbone block to unfreeze after the warm-up. 'none' to skip.")
    parser.add_argument("--label-smoothing", type=float, default=config.JOINT_LABEL_SMOOTHING,
                        help="Softens one-hot targets. 0 = off (config default "
                             f"{config.JOINT_LABEL_SMOOTHING}).")
    parser.add_argument("--no-export", action="store_true",
                        help="Train and measure, but do not write the model file.")
    args = parser.parse_args(argv)

    import tensorflow as tf_here
    import numpy as np

    tf = tf_here
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.ml.model import build_model
    from app.ml.inference import load_class_names

    tf.keras.utils.set_random_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    env = environment_report()
    log(f"TensorFlow {env['tensorflow_version']} on Python {env['python_version']}")
    log(f"GPU devices: {env['gpu_devices'] or 'none (CPU training)'}")

    # --- data ---------------------------------------------------------------
    lab_classes = discover_class_names(config.TRAIN_DIR)
    field_classes = discover_class_names(config.FIELD_TRAIN_DIR)
    if lab_classes != field_classes:
        raise SystemExit(
            "The two photo sets use different class folders - mixed batches would "
            f"carry wrong labels.\n  lab:   {lab_classes}\n  field: {field_classes}"
        )
    class_names = lab_classes

    # The app maps index -> label with this file. If it disagrees, every prediction
    # after training would be silently mislabelled.
    app_class_names = load_class_names(config.CLASS_NAMES_PATH)
    if app_class_names != class_names:
        raise SystemExit(
            "app/ml/class_names.json does not match the dataset class order.\n"
            f"  app:     {app_class_names}\n  dataset: {class_names}"
        )

    num_classes = len(class_names)
    log(f"Classes ({num_classes}): order matches app/ml/class_names.json")
    log(f"Lab   train {count_images(config.TRAIN_DIR):>6}  val {count_images(config.VAL_DIR):>6}")
    log(f"Field train {count_images(config.FIELD_TRAIN_DIR):>6}  val {count_images(config.FIELD_VAL_DIR):>6}")

    lab_train, lab_val = load_datasets(config.IMAGE_SIZE, config.BATCH_SIZE)
    field_train, field_val = load_field_datasets(config.IMAGE_SIZE, config.BATCH_SIZE)

    strength = None
    if args.augment_scale > 0:
        strength = {key: value * args.augment_scale for key, value in DEFAULT_STRENGTH.items()}
        lab_train = augment(lab_train, config.IMAGE_SIZE, strength, seed=config.RANDOM_SEED)
        field_train = augment(field_train, config.IMAGE_SIZE, strength, seed=config.RANDOM_SEED)

    train_ds, steps = mix_datasets(lab_train, field_train, args.field_share, config.RANDOM_SEED)
    val_ds = combine_validation(lab_val, field_val)
    log(f"Training batches per epoch: {steps} ({args.field_share:.0%} field, "
        f"{1 - args.field_share:.0%} lab)")
    log(f"Image variation: {'ON at scale ' + str(args.augment_scale) if strength else 'OFF'}")

    # --- model --------------------------------------------------------------
    model = build_model(num_classes=num_classes, image_size=config.IMAGE_SIZE)
    frozen = freeze_backbone(model)
    log(f"Started from ImageNet weights, backbone frozen ({frozen} layers)")

    # Fail in seconds, not after a whole phase 1: the block name must exist.
    if args.unfreeze_from.strip().lower() != "none":
        start = find_block_start(model.layers[0], args.unfreeze_from)
        trainable = [layer for layer in model.layers[0].layers[start:]
                     if not isinstance(layer, tf.keras.layers.BatchNormalization)]
        log(f"Phase 2 will unfreeze {len(trainable)} layers, starting at "
            f"'{model.layers[0].layers[start].name}' (BatchNorm stays frozen)")

    checkpoint_path = config.CHECKPOINT_DIR / "joint_best.keras"
    # Soft targets. The 2026-12-09 model was 73% accurate with a loss of 0.76:
    # it was confidently wrong on Early blight, Leaf Mold and Target Spot.
    # Smoothing stops the loss from pushing every wrong answer down to zero, so
    # the confused classes keep usable probabilities instead of 0.0 / 0.0.
    smoothing = max(0.0, min(0.2, float(args.label_smoothing)))
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=smoothing)
    if smoothing:
        log(f"Label smoothing: {smoothing}")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(config.RESULTS_DIR / "joint_training_log.csv")),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.JOINT_PATIENCE,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6,
        ),
    ]

    started = time.perf_counter()
    history_parts: dict[str, list[float]] = {}

    # Phase 1: head only. Cannot collapse, because nothing below the head moves.
    warmup = max(0, min(args.warmup_epochs, args.epochs))
    if warmup:
        log(f"Phase 1: {warmup} epochs, head only (lr {config.JOINT_HEAD_LEARNING_RATE})")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=config.JOINT_HEAD_LEARNING_RATE),
            loss=loss_fn,
            metrics=["accuracy"],
        )
        history = model.fit(train_ds, validation_data=val_ds, epochs=warmup,
                            callbacks=callbacks, verbose=2)
        for key, values in history.history.items():
            history_parts.setdefault(key, []).extend(float(v) for v in values)

    # Phase 2: let the top of the backbone learn too, slowly, BatchNorm frozen.
    remaining = args.epochs - warmup
    if remaining > 0 and args.unfreeze_from.lower() != "none":
        unfrozen = unfreeze_from(model, args.unfreeze_from)
        log(f"Phase 2: {remaining} epochs, unfroze {unfrozen} layers from "
            f"'{args.unfreeze_from}' (BatchNorm kept frozen, lr {config.JOINT_LEARNING_RATE})")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=config.JOINT_LEARNING_RATE),
            loss=loss_fn,
            metrics=["accuracy"],
        )
        # `fit` counts epochs from 1, not from `initial_epoch`, so passing
        # `remaining` here ran only 4 of the 7 announced epochs in the 2026-12-09
        # run and stopped while the loss was still falling. `epochs` is the last
        # epoch number to reach, so it must be `warmup + remaining`.
        history = model.fit(train_ds, validation_data=val_ds,
                            epochs=warmup + remaining,
                            initial_epoch=warmup, callbacks=callbacks, verbose=2)
        for key, values in history.history.items():
            history_parts.setdefault(key, []).extend(float(v) for v in values)

    duration = time.perf_counter() - started
    epochs_run = len(history_parts.get("loss", []))
    log(f"Training finished in {duration / 60:.1f} minutes over {epochs_run} epochs")

    # The checkpoint holds the best val_loss weights; prefer it over the last epoch.
    if checkpoint_path.is_file():
        log("Restoring the best-validation weights from the checkpoint")
        model = tf.keras.models.load_model(str(checkpoint_path), compile=False)
        # A model reloaded with compile=False carries no optimizer and no metric
        # list, so evaluate() refuses it with "You must call compile()". Compiling
        # it again also gives evaluate() the metric names recorded in the metadata.
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=config.JOINT_LEARNING_RATE),
            loss=loss_fn,
            metrics=["accuracy"],
        )

    log("Evaluating on the combined validation set (lab val + field val)")
    evaluation = model.evaluate(val_ds, verbose=0)
    metrics = dict(zip(model.metrics_names, [float(v) for v in evaluation]))
    if "compile_metrics" in metrics:
        metrics["accuracy"] = metrics.pop("compile_metrics")
    log(f"Validation metrics: {metrics}")

    (config.RESULTS_DIR / "joint_history.json").write_text(
        json.dumps(history_parts, indent=2) + "\n", encoding="utf-8"
    )

    if not args.no_export:
        save_class_names(class_names, config.CLASS_NAMES_PATH)
        model.save(config.JOINT_MODEL_PATH)
        saved_size = config.JOINT_MODEL_PATH.stat().st_size
        log(f"Saved model -> {config.JOINT_MODEL_PATH} ({saved_size / 1e6:.1f} MB)")
        # The app loads this file on startup and keeps it in memory. A file far
        # bigger than the 29-32 MB the earlier exports used means something got
        # saved that should not have been (augmentation layers, a larger backbone).
        if saved_size > config.MODEL_MAX_BYTES:
            raise SystemExit(
                f"the saved model is {saved_size / 1e6:.1f} MB, over the "
                f"{config.MODEL_MAX_BYTES / 1e6:.0f} MB ceiling the app can rely on"
            )

        metadata = {
            "model_version": config.JOINT_MODEL_VERSION,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "architecture": "DenseNet121 (ImageNet) + custom head",
            "trained_from_scratch": True,
            "trained_on": "lab photos + field photos, mixed in one fit",
            "image_size": config.IMAGE_SIZE,
            "num_classes": num_classes,
            "class_names": class_names,
            "batch_size": config.BATCH_SIZE,
            "epochs_requested": args.epochs,
            "epochs_completed": epochs_run,
            "warmup_epochs": warmup,
            "unfreeze_from": args.unfreeze_from,
            "field_share": args.field_share,
            "augment_scale": args.augment_scale,
            "lab_train_images": count_images(config.TRAIN_DIR),
            "lab_val_images": count_images(config.VAL_DIR),
            "field_train_images": count_images(config.FIELD_TRAIN_DIR),
            "field_val_images": count_images(config.FIELD_VAL_DIR),
            "validation_metrics": metrics,
            "training_seconds": round(duration, 1),
            "environment": env,
        }
        (config.RESULTS_DIR / "joint_model_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        log("Saved metadata -> results/joint_model_metadata.json")

    log("Done. A score on field/test is now the first honest number this project has.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
