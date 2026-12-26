"""Uploaded pictures are decoded only in the formats the gateway supports,
and on a Pillow without the 2026 multi-frame flaw (2.9.132)."""

import ast
import io
from pathlib import Path

import pytest
from PIL import Image

from backend.app.api.mesh_api import sniff_image
from backend.app.core.image_formats import DOCUMENT_FORMATS
from backend.app.dashboard.chat import (
    _generate_image_thumbnail,
    _generate_medium_thumbnail,
    _process_image,
)
from backend.app.services.email_service import shrink_image_for_email
from backend.app.services.ocr import _image_bytes_to_pages

APP = Path(__file__).resolve().parents[2]


def _picture(fmt, mode="RGB", size=(40, 30), **kw):
    buf = io.BytesIO()
    Image.new(mode, size, 90 if mode == "L" else (200, 10, 90)).save(buf, fmt, **kw)
    return buf.getvalue()


def _image_open_calls():
    for path in sorted(APP.rglob("*.py")):
        if "tests" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "open"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in ("Image", "PILImage")
            ):
                yield f"{path.relative_to(APP)}:{node.lineno}", node


def test_every_image_open_names_its_formats():
    calls = list(_image_open_calls())
    assert len(calls) >= 12, "the scan no longer finds the app's Image.open calls"
    bare = [where for where, node in calls if "formats" not in {k.arg for k in node.keywords}]
    assert not bare, f"Image.open without formats= tries every Pillow decoder: {bare}"


@pytest.mark.parametrize("fmt", DOCUMENT_FORMATS)
def test_supported_formats_still_decode(fmt):
    data = _picture(fmt)
    assert len(_image_bytes_to_pages(data, 10)) == 1
    for fn in (_generate_image_thumbnail, _generate_medium_thumbnail, _process_image):
        assert Image.open(io.BytesIO(fn(data))).size == (40, 30)


@pytest.mark.parametrize("fmt", ["PPM", "TGA", "PCX", "SGI", "ICO", "DDS", "IM"])
def test_other_formats_are_refused(fmt):
    data = _picture(fmt)
    Image.open(io.BytesIO(data)).load()  # Pillow itself can read it
    with pytest.raises(ValueError):
        _image_bytes_to_pages(data, 10)
    for fn in (_generate_image_thumbnail, _generate_medium_thumbnail, _process_image):
        with pytest.raises(OSError):
            fn(data)
    with pytest.raises(Exception):
        sniff_image(data)


def test_blog_email_passes_an_unsupported_picture_through_undecoded():
    data = _picture("TGA")
    assert shrink_image_for_email(data)[0] == data


def test_multi_frame_gif_and_tiff_still_give_every_page():
    for fmt in ("GIF", "TIFF"):
        frames = [Image.new("RGB", (20, 20), c) for c in ((255, 0, 0), (0, 255, 0), (0, 0, 255))]
        buf = io.BytesIO()
        frames[0].save(buf, fmt, save_all=True, append_images=frames[1:])
        assert len(_image_bytes_to_pages(buf.getvalue(), 10)) == 3


def test_a_later_frame_is_decoded_in_its_own_mode():
    """CVE-2026-96639: Pillow before 13 kept the first frame's storage, so a
    colour frame after a grey one was decoded into a buffer that was too small.
    Phones write this kind of file (MPO), and it opens as a JPEG."""
    buf = io.BytesIO()
    Image.new("L", (64, 64), 7).save(
        buf, "MPO", save_all=True, append_images=[Image.new("RGB", (64, 64), (200, 10, 90))]
    )
    first, second = (Image.open(io.BytesIO(p)) for p in _image_bytes_to_pages(buf.getvalue(), 10))
    assert first.mode == "L"
    assert second.mode == "RGB"
    assert all(abs(a - b) < 6 for a, b in zip(second.getpixel((30, 30)), (200, 10, 90)))


def test_a_32_bit_greyscale_tiff_still_reads():
    """Pillow 13 no longer saves mode "I" as PNG; values are clipped to 16 bits
    as before."""
    buf = io.BytesIO()
    picture = Image.new("I", (20, 10), 1234)
    picture.putpixel((0, 0), 70000)
    picture.save(buf, "TIFF")
    (page,) = _image_bytes_to_pages(buf.getvalue(), 10)
    decoded = Image.open(io.BytesIO(page))
    assert decoded.size == (20, 10)
    assert decoded.getpixel((5, 5)) == 1234
    assert decoded.getpixel((0, 0)) == 65535
