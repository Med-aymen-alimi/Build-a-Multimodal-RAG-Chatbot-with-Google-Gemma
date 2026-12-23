"""Image validation and preprocessing."""

import io

import pytest
from PIL import Image

from backend.core.exceptions import FileTooLargeError, UnsupportedFileTypeError
from backend.ingestion.image_loader import load_image_bytes


def encode(image: Image.Image, image_format: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.mark.parametrize(("image_format", "file_type"), [
    ("PNG", "png"), ("JPEG", "jpg"), ("WEBP", "webp"),
])
def test_supported_formats(image_format, file_type):
    loaded = load_image_bytes(encode(Image.new("RGB", (40, 20), "red"), image_format), 10_000)
    assert (loaded.width, loaded.height, loaded.file_type) == (40, 20, file_type)
    assert loaded.image.mode == "RGB"


def test_transparency_is_composited_on_white():
    data = encode(Image.new("RGBA", (4, 4), (0, 0, 0, 0)), "PNG")
    assert load_image_bytes(data, 10_000).image.getpixel((0, 0)) == (255, 255, 255)


def test_exif_orientation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    buffer = io.BytesIO()
    Image.new("RGB", (40, 20), "red").save(buffer, format="JPEG", exif=exif)
    loaded = load_image_bytes(buffer.getvalue(), 10_000)
    assert (loaded.width, loaded.height) == (20, 40)


def test_rejects_non_images_unsupported_formats_and_huge_images():
    with pytest.raises(UnsupportedFileTypeError):
        load_image_bytes(b"not an image", 10_000)
    with pytest.raises(UnsupportedFileTypeError):
        load_image_bytes(encode(Image.new("RGB", (4, 4)), "GIF"), 10_000)
    with pytest.raises(FileTooLargeError):
        load_image_bytes(encode(Image.new("RGB", (200, 200)), "PNG"), 10_000)
