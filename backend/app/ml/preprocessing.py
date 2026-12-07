"""Image preprocessing for inference.

This must mirror training exactly:

    tf.keras.utils.image_dataset_from_directory(image_size=(256, 256), label_mode='categorical')
    train_data = train_data.map(lambda x, y: (x / 255.0, y))

So: decoded image -> RGB -> resize to 256x256 -> float32 -> divide by 255.0
-> add batch dimension -> shape (1, 256, 256, 3) with values in [0.0, 1.0].
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

#: Minimal size we accept before resizing. Anything smaller than this is very
#: likely not a usable leaf photo.
MIN_SIDE_PIXELS = 32

#: Largest width or height we accept. Bigger images need too much memory to decode.
MAX_SIDE_PIXELS = 6000

#: How much of each side a flanking (non-centre) view covers, e.g. 0.8 = 80%.
CROP_SHARE = 0.8

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SIGNATURE = b"\xff\xd8\xff"


class InvalidImageError(ValueError):
    """Raised when the uploaded bytes are not a usable image."""


def detect_image_type(image_bytes: bytes) -> str | None:
    """Read the first bytes of the file to find its real type.

    The type the client declares is not trusted; only the file content counts.
    Returns ``image/jpeg``, ``image/png``, ``image/webp`` or ``None``.
    """
    if image_bytes.startswith(_JPEG_SIGNATURE):
        return "image/jpeg"
    if image_bytes.startswith(_PNG_SIGNATURE):
        return "image/png"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    return None


def decode_and_prepare(image_bytes: bytes, image_size: int = 256) -> np.ndarray:
    """Turn raw upload bytes into a normalized batch of one image.

    Returns a ``float32`` array of shape ``(1, image_size, image_size, 3)``
    with every pixel value in ``[0.0, 1.0]``.

    Raises :class:`InvalidImageError` for empty, unreadable, undersized,
    oversized or corrupt input.
    """
    return decode_and_prepare_views(image_bytes, image_size=image_size, views=1)


def decode_and_prepare_views(
    image_bytes: bytes,
    image_size: int = 256,
    views: int = 1,
) -> np.ndarray:
    """Turn raw upload bytes into a normalized batch of one or more views.

    ``views=1`` gives the plain centre crop, identical to training: decode ->
    RGB -> resize to ``image_size`` -> ``float32`` -> divide by 255.0.

    ``views>1`` adds the four flanking crops (left, right, top, bottom), each
    covering 80% of the side. A real phone photo often has the leaf off-centre,
    partly cut off, or shadowed at one edge; the full-frame view then scores
    badly even when the leaf is perfectly diagnosable. Averaging several views
    means a single bad framing cannot decide the answer on its own.

    Returns ``(views, image_size, image_size, 3)``, float32, values in [0, 1].
    """
    if views < 1:
        raise ValueError(f"views must be at least 1, got {views}")
    if not image_bytes:
        raise InvalidImageError("The uploaded file is empty.")
    if detect_image_type(image_bytes) is None:
        raise InvalidImageError("The uploaded file is not a JPEG, PNG or WebP image.")

    # Open the file once. The size is read from the header before any pixels are
    # decoded, so an oversized image is refused cheaply.
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if min(width, height) < MIN_SIDE_PIXELS:
                raise InvalidImageError(
                    f"Image is too small ({width}x{height}). "
                    f"Minimum side is {MIN_SIDE_PIXELS}px."
                )
            if max(width, height) > MAX_SIDE_PIXELS:
                raise InvalidImageError(
                    f"Image is too large ({width}x{height}). "
                    f"Maximum side is {MAX_SIDE_PIXELS}px."
                )
            rgb = img.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("The uploaded file is not a readable image.") from exc

    crops = _crop_boxes(rgb.size, views)
    frames = [
        np.asarray(
            rgb.crop(box).resize((image_size, image_size), Image.BILINEAR),
            dtype="float32",
        )
        for box in crops
    ]

    for frame in frames:
        if frame.shape != (image_size, image_size, 3):
            raise InvalidImageError("The uploaded image could not be processed.")

    return np.stack(frames, axis=0) / 255.0


def _crop_boxes(
    size: tuple[int, int], views: int
) -> list[tuple[int, int, int, int]]:
    """Boxes to crop for a given number of views (PIL order: left, upper, right, lower).

    The first box is always the whole image, so ``views=1`` stays exactly the
    plain resize every existing caller and test expects.
    """
    width, height = size
    if views <= 1:
        return [(0, 0, width, height)]

    # Flanking crops cover CROP_SHARE of each side, centred on the middle of that
    # half. 0.8 keeps the leaf the dominant subject, unlike a tight zoom that can
    # land entirely on background.
    span_w = max(1, int(width * CROP_SHARE))
    span_h = max(1, int(height * CROP_SHARE))
    half_w = width // 2
    half_h = height // 2
    centre_x = max(0, (width - span_w) // 2)
    centre_y = max(0, (height - span_h) // 2)

    boxes = [(0, 0, width, height)]
    # left, right, top, bottom - in that order, up to `views - 1` of them.
    boxes += [
        (0, centre_y, span_w, centre_y + span_h),
        (width - span_w, centre_y, width, centre_y + span_h),
        (centre_x, 0, centre_x + span_w, span_h),
        (centre_x, height - span_h, centre_x + span_w, height),
    ]
    return boxes[:views]
