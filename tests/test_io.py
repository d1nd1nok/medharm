import numpy as np
import pytest

from medharm.data import load_image, resize_square, save_image, to_float01


@pytest.mark.parametrize("bits", [8, 16])
def test_png_roundtrip(tmp_path, bits):
    img = np.linspace(0, 1, 64 * 48, dtype=np.float32).reshape(64, 48)
    save_image(tmp_path / "x.png", img, bits=bits)
    back = load_image(tmp_path / "x.png")
    assert back.shape == img.shape and back.dtype == np.float32
    assert np.abs(back - img).max() <= 1 / (2**bits - 1)


def test_to_float01_uses_container_depth():
    # a 12-bit image in a 16-bit container must stay dark (raw heterogeneity is preserved)
    img12 = np.full((4, 4), 4095, np.uint16)
    assert to_float01(img12).max() == pytest.approx(4095 / 65535)


def test_rgba_is_converted_to_gray(tmp_path):
    import cv2

    rgba = np.zeros((10, 10, 4), np.uint8)
    rgba[..., :3] = 128
    rgba[..., 3] = 255
    cv2.imwrite(str(tmp_path / "rgba.png"), rgba)
    assert load_image(tmp_path / "rgba.png").shape == (10, 10)


def test_resize_square():
    assert resize_square(np.zeros((320, 390), np.float32), 256).shape == (256, 256)
