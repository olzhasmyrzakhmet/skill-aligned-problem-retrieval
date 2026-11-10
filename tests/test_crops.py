import numpy as np
from PIL import Image

from pilot import config as C
from pilot.crops import in_bounds, make_crop


def _page(w=893, h=1263, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


def test_pixel_cap_applied():
    crop, qc = make_crop(_page(), (0, 0, 893, 1263))
    assert crop.width * crop.height <= C.PIXEL_CAP * 1.01
    assert crop.width * crop.height > C.PIXEL_CAP * 0.95
    assert qc["in_bounds"] and not qc["qc_flag"]


def test_small_crop_not_resized():
    crop, qc = make_crop(_page(), (10, 10, 310, 210))
    assert crop.size == (300, 200)


def test_qc_fires_on_blank_box():
    blank = Image.new("RGB", (893, 1263), "white")
    _, qc = make_crop(blank, (100, 100, 500, 400))
    assert qc["qc_flag"] and qc["gray_std"] < C.QC_MIN_STD


def test_qc_fires_on_tiny_and_extreme_aspect():
    assert make_crop(_page(), (0, 0, 50, 50))[1]["qc_flag"]  # area 2500 < 5000
    assert make_crop(_page(), (0, 0, 893, 50))[1]["qc_flag"]  # aspect ~17.9 > 8


def test_out_of_bounds_detected_and_clamped():
    assert in_bounds((0, 0, 895, 1265), (893, 1263))  # tolerance +2
    assert not in_bounds((0, 0, 900, 1263), (893, 1263))
    crop, qc = make_crop(_page(), (100, 1000, 800, 3330))
    assert not qc["in_bounds"]
    assert crop.height == 263 or crop.width * crop.height <= C.PIXEL_CAP * 1.01
