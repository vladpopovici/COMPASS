# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Tests for compass.processing.tissue on a synthetic H&E-like image."""

import numpy as np
import pytest

pytest.importorskip("skimage")
pytest.importorskip("sklearn")
pytest.importorskip("cv2")

from compass.processing.tissue import METHODS, detect_foreground, foreground_bbox  # noqa: E402


@pytest.fixture(scope="module")
def slide():
    """Near-white noisy background with a textured pink/purple ellipse."""
    rng = np.random.default_rng(0)
    img = np.full((300, 400, 3), 240, np.uint8)
    img += rng.integers(0, 10, img.shape, dtype=np.uint8)
    yy, xx = np.mgrid[:300, :400]
    blob = ((yy - 150) / 75) ** 2 + ((xx - 175) / 100) ** 2 < 1
    tex = rng.integers(0, 60, blob.shape)
    tissue = np.stack([180 - tex, 90 + tex // 2, 160 - tex // 3], -1)
    img[blob] = tissue[blob].astype(np.uint8)
    return img, blob


@pytest.mark.parametrize("method", ["simple-he", "simple", "htk"])
def test_detect_foreground_recovers_blob(slide, method):
    img, blob = slide
    mask, _ = detect_foreground(img, method=method)
    assert mask.dtype == bool and mask.shape == blob.shape
    assert (mask == blob).mean() > 0.98
    assert foreground_bbox(mask) == foreground_bbox(blob)


@pytest.mark.parametrize("method", sorted(METHODS))
def test_all_methods_return_masks(slide, method):
    img, _ = slide
    mask, th = detect_foreground(img, method=method.upper())  # case-insensitive
    assert mask.dtype == bool and mask.shape == img.shape[:2]
    assert th is None or np.isscalar(th)


def test_simple_he_estimates_threshold(slide):
    img, _ = slide
    _, th = detect_foreground(img, method="simple-he")
    assert 200 < th < 245
    _, th = detect_foreground(img, method="simple-he", g_th=210)
    assert th == 210


def test_unknown_method_and_kwarg(slide):
    img, _ = slide
    with pytest.raises(ValueError, match="unknown"):
        detect_foreground(img, method="nope")
    with pytest.raises(TypeError):
        detect_foreground(img, method="simple-he", bogus=1)


def test_foreground_bbox():
    mask = np.zeros((50, 60), bool)
    assert foreground_bbox(mask) is None
    mask[10:20, 5:25] = True        # main object, area 200
    mask[45, 58] = True             # speck
    assert foreground_bbox(mask) == (5, 10, 54, 36)
    assert foreground_bbox(mask, min_fraction=0.01) == (5, 10, 20, 10)


# ----------------------------------------------------------------------
# Tissue regions as polygons
# ----------------------------------------------------------------------

from compass.processing.tissue import mask_to_polygons, tissue_regions  # noqa: E402


def _blobs():
    m = np.zeros((100, 120), bool)
    m[10:61, 10:91] = True            # big blob: 51 x 81 pixels
    m[30:45, 40:60] = False           # big hole: 15 x 20
    m[20:23, 20:23] = False           # small hole: 3 x 3
    m[70:81, 100:111] = True          # small blob: 11 x 11
    m[95, 5] = True                   # a single pixel
    return m


def test_mask_to_polygons_edges_holes_and_filters():
    polys = mask_to_polygons(_blobs(), 2.0, 2.0, min_area=1000, hole_area=100)
    assert len(polys) == 1            # the 11x11 blob (484) and the pixel are below min_area
    p = polys[0]
    assert p.bounds == pytest.approx((20, 20, 182, 122))     # pixel edges: [10, 91) x [10, 61), x2
    assert len(p.interiors) == 1                             # small hole (36) filled, big one (1200) kept
    assert p.interiors[0].bounds == pytest.approx((80, 60, 120, 90))
    assert p.area == pytest.approx(2 * 2 * (51 * 81 - 15 * 20), rel=1e-3)   # small hole filled


def test_mask_to_polygons_keeps_everything_when_unfiltered_and_sorts():
    polys = mask_to_polygons(_blobs(), 1.0, 1.0)
    areas = [q.area for q in polys]
    assert areas == sorted(areas, reverse=True)
    assert len(polys) == 2 and len(polys[0].interiors) == 2      # a lone pixel has no contour


def test_mask_to_polygons_simplification_and_empty():
    yy, xx = np.mgrid[:200, :200]
    disk = (yy - 100) ** 2 + (xx - 100) ** 2 < 80 ** 2
    fine = mask_to_polygons(disk)[0]
    coarse = mask_to_polygons(disk, tolerance=3.0)[0]
    assert len(coarse.exterior.coords) < len(fine.exterior.coords) / 3
    assert fine.hausdorff_distance(coarse) <= 3.0 + 1e-6
    assert mask_to_polygons(np.zeros((10, 10), bool)) == []


class _Raster:
    """Duck-typed pyramid: level k is the image subsampled by 2**k, mpp0 = 2 um."""
    def __init__(self, img, nlevels=3, mpp0=2.0):
        self.imgs = [img[::2 ** k, ::2 ** k] for k in range(nlevels)]
        self.nlevels, self.mpp0 = nlevels, mpp0

    def get_mpp_for_level(self, k):
        return self.mpp0 * 2 ** k

    def shape(self, k):
        from compass.core import ImageShape
        h, w = self.imgs[k].shape[:2]
        return ImageShape(width=w, height=h)

    def get_plane(self, k):
        return self.imgs[k]


def test_tissue_regions_on_pyramid(slide):
    img = slide[0]
    r = tissue_regions(_Raster(img), work_mpp=4.0, tolerance_um=4.0, min_area_mm2=0.01)
    assert r["info"]["work_level"] == 1 and r["info"]["work_mpp"] == 4.0
    assert len(r["pieces"]) == 1
    piece = r["pieces"][0]
    # the ellipse: centre (175, 150), radii (100, 75), in level-0 pixels
    x0, y0, x1, y1 = piece["bbox"].bounds
    assert (x0, y0, x1, y1) == pytest.approx((75, 75, 275, 225), abs=8)
    assert piece["outline"].area == pytest.approx(np.pi * 100 * 75, rel=0.08)
    assert piece["area_um2"] == pytest.approx(piece["outline"].area * 4.0)
    assert piece["bbox"].equals(__import__("shapely").box(x0, y0, x1, y1))
    # a high minimum area removes everything
    assert tissue_regions(_Raster(img), work_mpp=4.0, min_area_mm2=10.0)["pieces"] == []


# ---- td++ ----------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tdpp_slide():
    """8 um/px: lighting falling from 250 to 228 across, dust, a tissue disc with fat-cell holes (40 um) and a lumen
    (400 um), a small detached fragment, a dark grey '+' mark."""
    rng = np.random.default_rng(1)
    h, w = 260, 400
    light = np.linspace(250, 228, w)[None, :, None] * np.ones((h, 1, 3))
    img = light + rng.normal(0, 1.5, (h, w, 3))
    yy, xx = np.mgrid[:h, :w]
    disc = ((yy - 130) / 100) ** 2 + ((xx - 150) / 110) ** 2 < 1
    lumen = ((yy - 130) / 25) ** 2 + ((xx - 120) / 25) ** 2 < 1
    fat = np.zeros((h, w), bool)
    for cy, cx in [(90, 180), (170, 200), (120, 220)]:
        fat |= (yy - cy) ** 2 + (xx - cx) ** 2 < 2.5 ** 2
    tissue = disc & ~lumen & ~fat
    tex = rng.integers(0, 40, (h, w))
    stain = np.stack([200 - tex, 110 + tex // 2, 175 - tex // 3], -1).astype(float)
    img[tissue] = stain[tissue] * light[tissue] / 250
    frag = (yy - 40) ** 2 + (xx - 330) ** 2 < 4 ** 2                   # ~0.003 mm^2, far away
    img[frag] = stain[frag]
    plus = (((abs(yy - 200) < 3) & (abs(xx - 340) < 15)) | ((abs(xx - 340) < 3) & (abs(yy - 200) < 15)))
    img[plus] = 25
    smear = (xx < 30) & (abs(yy - 60) < 25)                            # grey dirt at the edge (coverslip), ~0.1 mm^2
    img[smear] = (light[smear] * 0.6 + rng.normal(0, 3, (int(smear.sum()), 3)))
    for _ in range(30):                                                # dust specks of 1 pixel
        img[rng.integers(0, h), rng.integers(260, w)] = 150
    return np.clip(img, 0, 255).astype(np.uint8), {"disc": disc, "lumen": lumen, "fat": fat, "frag": frag,
                                                   "plus": plus, "smear": smear}


def test_tdpp_masks(tdpp_slide):
    from compass.processing.tissue import TDPP_DEFAULTS, tdpp_masks
    img, t = tdpp_slide
    r = tdpp_masks(img, 8.0)
    m, dark = r["tissue"], r["dark"]
    expected = t["disc"] & ~t["lumen"]                                 # fat cells filled, lumen kept as background
    assert (m == expected).mean() > 0.98
    assert m[t["fat"]].all() and not m[t["lumen"]][len(m[t["lumen"]]) // 2]
    assert not m[t["frag"]].any() and not m[:, 266:].any()             # fragment, dust and "+" gone
    assert dark[t["plus"]].mean() > 0.9 and not dark[t["disc"]].any()
    info = r["info"]
    assert info["dark_mm2"] > 0 and info["params"]["od_low"] == TDPP_DEFAULTS["od_low"]
    assert info["tissue_mm2"] == pytest.approx(expected.sum() * 64e-6, rel=0.05)
    with pytest.raises(TypeError, match="unknown"):
        tdpp_masks(img, 8.0, od_lo=0.1)
    # the grey smear is large enough to be kept as a piece, but it is unstained: an artifact
    big = tdpp_masks(img, 8.0, min_area_mm2=0.01)
    assert big["grey"][t["smear"]].mean() > 0.9 and not big["tissue"][t["smear"]].any()
    assert big["info"]["grey_mm2"] > 0 and not big["grey"][t["disc"]].any()
    # the fragment survives a lax fragment rule
    lax = tdpp_masks(img, 8.0, keep_frac=0.0, min_area_mm2=0.001, speck_mm2=0.001)["tissue"]
    assert lax[t["frag"]].mean() > 0.5


def test_tdpp_through_detect_foreground(tdpp_slide):
    img, t = tdpp_slide
    mask, th = detect_foreground(img, method="td++", mpp=8.0)
    assert th is None and ((mask == (t["disc"] & ~t["lumen"])).mean() > 0.98)


class _RegionRaster(_Raster):
    def get_region_px(self, x0, y0, width, height, level=0):
        return self.imgs[level][y0:y0 + height, x0:x0 + width]


def test_tdpp_tissue_regions_with_blur():
    """Level 0 at 2 um/px: a sharp textured slab, its right third blurred; td++ keeps the sharp part, reports the
    blurred one as an artifact."""
    from compass.processing.tissue import tissue_regions
    rng = np.random.default_rng(2)
    h, w = 1200, 1600
    img = np.full((h, w, 3), 245, np.uint8)
    slab = np.zeros((h, w), bool)
    slab[200:1000, 200:1400] = True
    tex = rng.integers(0, 90, (h, w))
    stain = np.stack([225 - tex // 3, 90 + tex, 200 - tex // 3], -1).clip(0, 255).astype(np.uint8)   # pink, H&E-like
    img[slab] = stain[slab]
    import cv2
    blurred = cv2.GaussianBlur(img, (0, 0), 6)
    img[:, 1000:] = blurred[:, 1000:]
    r = tissue_regions(_RegionRaster(img, nlevels=3, mpp0=2.0), method="td++", work_mpp=8.0, tolerance_um=4.0,
                       blur_mpp=2.0, blur_block_um=200.0)
    assert len(r["pieces"]) == 1 and r["info"]["blocks_blurred"] > 0
    x0, y0, x1, y1 = r["pieces"][0]["outline"].bounds
    assert x0 == pytest.approx(200, abs=40)
    sharp = r["pieces"][0]["outline"].intersection(__import__("shapely").box(0, 0, 1000, 1200)).area
    assert r["pieces"][0]["outline"].area < 1.1 * sharp                   # the blurred third is cut (a rim may stay)
    kinds = {a["kind"] for a in r["artifacts"]}
    assert kinds == {"blur"} and r["info"]["blur_mm2"] > 0
    off = tissue_regions(_RegionRaster(img, nlevels=3, mpp0=2.0), method="td++", work_mpp=8.0, blur=False)
    assert off["pieces"][0]["outline"].bounds[2] > 1300 and off["artifacts"] == []


def test_tdpp_weak_evidence():
    """Faint mucin (an eosin tint) and fat (faint membranes) inside tissue are kept; glass with its own pink tint,
    as some scanners give it, is no tissue."""
    from compass.processing.tissue import tdpp_masks
    rng = np.random.default_rng(3)
    h, w = 260, 400
    yy, xx = np.mgrid[:h, :w]
    glass = np.array([249.0, 241.0, 247.0])                            # pink-tinted glass
    img = glass + rng.normal(0, 1.2, (h, w, 3))
    disc = ((yy - 130) / 100) ** 2 + ((xx - 170) / 130) ** 2 < 1
    pool = ((yy - 110) / 22) ** 2 + ((xx - 130) / 35) ** 2 < 1        # mucin: ~0.02 green OD above the glass
    fat = ((yy - 160) / 25) ** 2 + ((xx - 220) / 30) ** 2 < 1         # fat: membranes 1 px, 14 levels, every 6 px
    tissue = disc & ~pool & ~fat
    tex = rng.integers(0, 40, (h, w))
    img[tissue] = np.stack([200 - tex, 110 + tex // 2, 175 - tex // 3], -1)[tissue]
    img[pool] = glass * [0.995, 0.95, 0.99] + rng.normal(0, 1.2, (int(pool.sum()), 3))
    memb = fat & ((yy % 6 == 0) | (xx % 6 == 0))
    img[memb] -= 14.0                                                 # OD < od_low (0.03)
    img = np.clip(img, 0, 255).astype(np.uint8)
    r = tdpp_masks(img, 8.0)
    m = r["tissue"]
    assert m[pool].mean() > 0.95 and m[fat].mean() > 0.95
    assert not m[~ndimage_dilate(disc, 6)].any()                       # tinted glass stays background
    assert r["info"]["weak_mm2"] > 0
    off = tdpp_masks(img, 8.0, tint_low=9.0, texture_low=0.0)["tissue"]
    assert off[pool].mean() < 0.5 and off[fat].mean() < 0.5


def ndimage_dilate(mask, n):
    from scipy import ndimage
    return ndimage.binary_dilation(mask, iterations=n)
