"""Training-time image variation, so the model sees photos the way phones take them.

Why this file exists
--------------------
Stage 1 reproduces the notebook, and the notebook trains on jitter-free images:
every picture is flat, evenly lit, leaf centred, plain background. The measured
result is 95% on lab photos and 59% on real photos (`training/results/`).

A model trained only on one kind of picture learns that kind of picture. Give it
slight rotation, zoom, shift, brightness/contrast/colour changes and it is forced
to look at the shape of the spots instead of the exact pixel values it memorised.
That is what makes it hold up on the next real photo.

Where the variation is applied
------------------------------
Only to the TRAINING batches, and only while training runs:

    train  -> augment(...) -> model
    val    -> unchanged     -> model

Validation photos are never altered, so the accuracy printed afterwards is still
an honest number on untouched pictures. The augmentation layers are deliberately
NOT saved inside the exported model: inference in `app/ml/preprocessing.py` stays
exactly as it was, one image in, one prediction out.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    import tensorflow as tf

#: How strongly each transformation is applied. Chosen so the leaf still looks
#: like a leaf: a phone photo differs from a lab photo, but it is not a funhouse
#: mirror. Raise these only if field accuracy is low AND lab accuracy stays high.
DEFAULT_STRENGTH: dict[str, float] = {
    "rotation": 0.06,  # full turns; 0.06 = up to ~21 degrees either way
    "zoom": 0.18,  # up to 18% in, so leaves partly out of frame still classify
    "translation": 0.10,  # up to 10% shift, for leaves not centred in the shot
    "brightness": 0.25,  # shading, overcast sky, indoor light
    "contrast": 0.20,  # hazy phone lens vs crisp lab scan
    "saturation": 0.25,  # colour cast from auto white balance
    "hue": 0.03,  # small tint shift, keeps disease colour cues intact
}


def build_augmenter(image_size: int, strength: dict[str, float] | None = None) -> "tf.keras.Sequential":
    """Return the transformation stack. Layers are active only during training."""
    import tensorflow as tf
    from tensorflow import keras

    params = dict(DEFAULT_STRENGTH)
    if strength:
        params.update(strength)

    layers: list[keras.layers.Layer] = [
        # Leaves arrive at any angle in a real photo. Vertical flip is included
        # because disease spots carry no fixed top/bottom.
        keras.layers.RandomFlip("horizontal_and_vertical"),
        keras.layers.RandomRotation(
            factor=params["rotation"],
            fill_mode="reflect",
        ),
        keras.layers.RandomZoom(
            height_factor=(-params["zoom"] * 0.5, params["zoom"]),
            width_factor=(-params["zoom"] * 0.5, params["zoom"]),
            fill_mode="reflect",
        ),
        keras.layers.RandomTranslation(
            height_factor=params["translation"],
            width_factor=params["translation"],
            fill_mode="reflect",
        ),
        keras.layers.RandomBrightness(
            factor=params["brightness"],
            value_range=(0.0, 1.0),
        ),
        keras.layers.RandomContrast(factor=params["contrast"]),
    ]

    # RandomSaturation and RandomHue exist from TensorFlow 2.13 on. If this
    # install is older, the rest still runs rather than failing the whole job.
    saturation = getattr(keras.layers, "RandomSaturation", None)
    if saturation is not None:
        layers.append(saturation(factor=params["saturation"]))
    hue = getattr(keras.layers, "RandomHue", None)
    if hue is not None:
        layers.append(hue(factor=params["hue"]))

    return keras.Sequential(layers, name="leafora_train_augment")


def augment(
    dataset: "tf.data.Dataset",
    image_size: int,
    strength: dict[str, float] | None = None,
    seed: int | None = None,
) -> "tf.data.Dataset":
    """Apply the stack to every training batch.

    The augmenter is built once and held in the closure, so each epoch reuses the
    same layer weights instead of rebuilding them per batch. `num_parallel_calls`
    keeps the GPU fed while the CPU varies the pictures.
    """
    import tensorflow as tf

    augmenter = build_augmenter(image_size, strength)

    def apply(images, labels):
        return augmenter(images, training=True), labels

    return dataset.map(apply, num_parallel_calls=tf.data.AUTOTUNE)


def describe(strength: dict[str, float] | None = None) -> dict[str, float]:
    """The settings actually in use, for the metadata file."""
    return {**DEFAULT_STRENGTH, **(strength or {})}
