import numpy as np
import pytest
from PIL import Image

from vico.rl import config as rl_cfg
from vico.rl.reward import autocrop, ink_ratio, rescale_emb


def test_autocrop_trims_white_margins():
    img = Image.new('RGB', (40, 30), 'white')
    for x in range(10, 20):
        for y in range(5, 15):
            img.putpixel((x, y), (0, 0, 0))
    cropped = autocrop(img)
    assert cropped.size == (10, 10)


def test_ink_ratio_blank_vs_filled():
    blank = Image.new('RGB', (64, 64), 'white')
    filled = Image.new('RGB', (64, 64), 'black')
    assert ink_ratio(blank) == 0.0
    assert ink_ratio(filled) == pytest.approx(1.0)


def test_rescale_emb_floor():
    old_floor = rl_cfg.EMB_FLOOR
    try:
        rl_cfg.EMB_FLOOR = 0.7
        assert rescale_emb(0.7) == 0.0
        assert rescale_emb(1.0) == 1.0
        assert rescale_emb(0.4) == 0.0
        assert rescale_emb(0.85) == pytest.approx(0.5)
        rl_cfg.EMB_FLOOR = 0.0
        assert rescale_emb(0.3) == pytest.approx(0.3)
    finally:
        rl_cfg.EMB_FLOOR = old_floor


def test_ssim_identical_images():
    pytest.importorskip('cv2')
    from vico.rl.reward import ssim_gray, to_gray

    img = Image.new('RGB', (64, 64), 'white')
    arr = to_gray(img)
    assert ssim_gray(arr, arr) == pytest.approx(1.0)
    arr2 = np.zeros_like(arr)
    assert ssim_gray(arr, arr2) < 1.0
