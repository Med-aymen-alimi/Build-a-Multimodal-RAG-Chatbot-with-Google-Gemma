"""Image validation and preprocessing."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from backend.core.exceptions import FileTooLargeError, UnsupportedFileTypeError

IMAGE_TYPES = ("png", "jpg", "jpeg", "webp")
_PIL_FORMATS = {"PNG", "JPEG", "WEBP"}


@dataclass(frozen=True)
class LoadedImage:
    image: Image.Image  # RGB, upright; what the models receive
    width: int
    height: int
    file_type: str


def load_image_bytes(data: bytes, max_pixels: int) -> LoadedImage:
    """Validate raw bytes as a PNG, JPEG or WEBP image and normalize it."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            image_format = probe.format
            width, height = probe.size
        if image_format not in _PIL_FORMATS:
            raise UnsupportedFileTypeError(f"Unsupported image format: {image_format}")
        # Checked from the header, before the pixels are decoded.
        if width * height > max_pixels:
            raise FileTooLargeError(
                f"The image has {width * height:,} pixels; the limit is {max_pixels:,}."
            )
        with Image.open(io.BytesIO(data)) as source:
            source.load()
            image = _to_rgb(ImageOps.exif_transpose(source))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise UnsupportedFileTypeError("The file is not a readable image.") from error

    return LoadedImage(
        image=image,
        width=image.width,
        height=image.height,
        file_type="jpg" if image_format == "JPEG" else image_format.lower(),
    )


def open_rgb(path: Path) -> Image.Image:
    """Load an already-validated image from local storage."""
    with Image.open(path) as source:
        return _to_rgb(ImageOps.exif_transpose(source))


def _to_rgb(image: Image.Image) -> Image.Image:
    # Put transparent diagrams on white; a plain convert() would turn the
    # transparent background black and hide dark lines and labels.
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")
