# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Tissue (foreground) detection in whole-slide images.

numpy in, numpy out: every detector takes an H x W x 3 RGB image (usually a
low-resolution level of the pyramid) and returns a boolean mask of the same
height/width, ``True`` on tissue. Ported from ``compass.legacy.tissue``.

Typical use, e.g. to find the region worth keeping on a slide::

    mask, _ = detect_foreground(thumbnail, method="simple-he")
    x0, y0, w, h = foreground_bbox(mask)   # in thumbnail pixels
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

__all__ = ["detect_foreground", "foreground_bbox", "mask_to_polygons", "tissue_regions",
           "tdpp_masks", "tdpp_foreground", "blur_blocks", "TDPP_DEFAULTS", "METHODS"]

from collections.abc import Callable

import cv2
import numpy as np
import skimage.morphology as skm
from scipy import ndimage, signal
from scipy.optimize import fmin_slsqp
from scipy.stats import norm
from shapely import affinity
from shapely.geometry import Polygon, box
from skimage import color
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import KernelDensity

from .stain import rgb2he

# A detector returns (mask, threshold); threshold is None for the methods
# that do not use a single intensity threshold.
DetectorResult = tuple[np.ndarray, float | None]


def detect_foreground(img: np.ndarray, method: str = "fast-he",
                      **kwargs) -> DetectorResult:
    """Detect the foreground (tissue) in an RGB slide image.

    Args:
        img: H x W x 3 RGB image (uint8). The ``simple`` method also accepts
            a single-channel H x W image.
        method: one of

            - ``"fast-he"``: fixed threshold on the G plane plus morphology;
              H&E slides. See :func:`he_fast_foreground`.
            - ``"simple-he"``: G-plane threshold estimated by 2-means
              clustering, refined with H/E stain rules; H&E slides. See
              :func:`he_simple_foreground`.
            - ``"td++"``: optical density against the local background, hysteresis,
              holes and fragments rules, dark artifacts removed; see
              :func:`tdpp_masks` (the out-of-focus check needs the pyramid:
              :func:`tissue_regions`).
            - ``"simple"``: robust threshold on the L plane (Lab space),
              assuming a bimodal distribution. See :func:`simple_foreground`.
            - ``"htk"``: Gaussian-mixture model of the grey-level histogram,
              from HistomicsTK. See :func:`htk_foreground`.
            - ``"fesi"``: after Bug et al., "Foreground Extraction for
              Histopathological Whole Slide Imaging", BVM 2015, pp. 419-424.
              See :func:`fesi_foreground`.
        kwargs: method-specific parameters, passed through to the detector
            (see its docstring). Unknown names raise ``TypeError``.

    Returns:
        ``(mask, threshold)``: boolean H x W mask (``True`` = tissue) and the
        threshold used (``simple``, ``simple-he``) or ``None``.
    """
    try:
        detector = METHODS[method.lower()]
    except KeyError:
        raise ValueError(f"unknown foreground detection method {method!r}; "
                         f"expected one of {sorted(METHODS)}") from None
    return detector(img, **kwargs)


def foreground_bbox(mask: np.ndarray,
                    min_fraction: float = 0.0) -> tuple[int, int, int, int] | None:
    """Bounding box of the ``True`` pixels of a 2D mask, as
    ``(x0, y0, width, height)``; ``None`` if the mask is empty.

    Args:
        mask: 2D boolean mask.
        min_fraction: ignore connected components smaller than this
            fraction of the largest one (dust, debris, pen specks that would
            otherwise stretch the box to the slide edges); 0 keeps all.
    """
    if min_fraction > 0:
        labels, n = ndimage.label(mask)
        if n > 1:
            areas = np.bincount(labels.ravel())[1:]
            keep = np.flatnonzero(areas >= min_fraction * areas.max()) + 1
            mask = np.isin(labels, keep)
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1])
    x0, x1 = int(cols[0]), int(cols[-1])
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def _check_rgb(img: np.ndarray) -> None:
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an H x W x 3 RGB image, got {img.shape}")


def _kmeans_threshold(values: np.ndarray, max_samples: int = 100_000) -> int:
    """95% of the brighter of two k-means centres: separates a bright
    background mode from the darker foreground. Fitted on a random
    subsample of at most ``max_samples`` values (fitting all pixels of a
    multi-megapixel overview takes minutes for the same answer)."""
    values = values.reshape(-1, 1)
    if values.shape[0] > max_samples:
        values = np.random.default_rng(0).choice(values, max_samples, replace=False)
    vq = MiniBatchKMeans(n_clusters=2, random_state=0)
    centres = vq.fit(values).cluster_centers_
    return int(np.round(0.95 * centres.max()))


def he_fast_foreground(img: np.ndarray, g_th: int = 220, ker_size: int = 33,
                       min_area: int = 150) -> DetectorResult:
    """Fast foreground detection in H&E slides: fixed threshold on the G(reen)
    plane, hole filling, erosion, small-object removal.

    Args:
        img: H x W x 3 RGB image.
        g_th: G-plane values above this are background.
        ker_size: edge of the square structuring element for the erosion.
        min_area: smallest object (pixels) to keep.
    """
    _check_rgb(img)
    g = img[..., 1]
    mask = (g > 0) & (g <= g_th)
    mask = ndimage.binary_fill_holes(mask)
    kr = cv2.getStructuringElement(cv2.MORPH_RECT, (int(ker_size), int(ker_size)))
    mask = cv2.erode(mask.astype(np.uint8), kr).astype(bool)
    mask = skm.remove_small_objects(mask, min_size=min_area)
    return mask, None


def he_simple_foreground(img: np.ndarray, g_th: float | None = None,
                         min_area: int = 150, fill_holes: bool = True) -> DetectorResult:
    """Foreground detection in H&E slides: G-plane threshold (estimated by
    2-means clustering unless given) plus a few hand-picked stain rules — a
    tissue pixel needs some H or E signal (above their 5th percentile) and
    a residual stain component below its median.

    Args:
        img: H x W x 3 RGB image.
        g_th: G-plane threshold; ``None`` or 0 estimates it from the image.
        min_area: smallest object (pixels) to keep.
        fill_holes: fill all holes of the final mask (default); pass False to
            keep them, e.g. when the caller applies its own hole policy.
    """
    _check_rgb(img)
    if not g_th:
        g_th = _kmeans_threshold(img[..., 1])

    mask = img[..., 1] < g_th
    mask = skm.binary_closing(mask, skm.disk(3))
    mask = skm.remove_small_objects(mask, min_size=min_area)

    h, e, b = rgb2he(img)
    mask &= (h > np.percentile(h, 5)) | (e > np.percentile(e, 5))
    mask &= b < np.percentile(b, 50)

    if fill_holes:
        mask = ndimage.binary_fill_holes(mask)
    return mask, g_th


def simple_foreground(img: np.ndarray, th: float | None = None,
                      min_area: int = 150,
                      background_is_white: bool = True) -> DetectorResult:
    """Foreground detection on the L plane (Lab space) of an RGB image, or
    directly on a single-channel image, with a robust threshold.

    Args:
        img: H x W x 3 RGB or H x W grey-level image.
        th: threshold; ``None`` or 0 estimates it from the image.
        min_area: smallest object (pixels) to keep.
        background_is_white: if True the tissue is darker than the
            background, otherwise brighter.
    """
    if img.ndim > 2:
        img = color.rgb2lab(img)[..., 0]
    if not th:
        th = _kmeans_threshold(img)

    mask = img < th if background_is_white else img > th
    mask = skm.binary_closing(mask, skm.disk(3))
    mask = skm.remove_small_objects(mask, min_size=min_area)
    mask = ndimage.binary_fill_holes(mask)
    mask = skm.binary_opening(mask, skm.disk(5))
    return mask, th


def fesi_foreground(img: np.ndarray, laplace_ker: int = 5, gauss_ker: int = 15,
                    gauss_sigma: float = 4.0, morph_open_ker: int = 9,
                    morph_open_iter: int = 7, morph_blur: int = 15,
                    min_area: int = 150) -> DetectorResult:
    """FESI foreground detection (Bug et al., BVM 2015): thresholded,
    smoothed Laplacian of the grey-level image, then morphological cleanup.

    Args:
        img: H x W x 3 RGB image.
        laplace_ker: aperture of the Laplacian.
        gauss_ker: Gaussian kernel size.
        gauss_sigma: Gaussian sigma.
        morph_open_ker: edge of the square kernel for the opening.
        morph_open_iter: number of opening iterations.
        morph_blur: median blur kernel size.
        min_area: smallest object (pixels) to keep.
    """
    _check_rgb(img)
    grey = cv2.cvtColor(np.ascontiguousarray(img, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    lap = cv2.convertScaleAbs(cv2.Laplacian(grey, cv2.CV_16S, ksize=laplace_ker))
    smooth = cv2.GaussianBlur(lap, (gauss_ker, gauss_ker), gauss_sigma)
    _, mk = cv2.threshold(smooth, smooth.mean(), 255, cv2.THRESH_BINARY)
    mk = cv2.medianBlur(mk, morph_blur)
    mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN,
                          np.ones((morph_open_ker, morph_open_ker), np.uint8),
                          iterations=morph_open_iter)

    mask = skm.remove_small_objects(mk > 0, min_size=min_area)
    mask = ndimage.binary_fill_holes(mask)
    mask = skm.binary_erosion(mask, skm.disk(5))
    mask = skm.binary_opening(mask, skm.disk(5))
    return mask, None


def htk_foreground(img: np.ndarray, bandwidth: float = 2, bgnd_std: float = 2.5,
                   tissue_std: float = 30, min_peak_width: float = 10,
                   max_peak_width: float = 25, fraction: float = 0.10,
                   min_tissue_prob: float = 0.05,
                   rng: np.random.Generator | int | None = None) -> DetectorResult:
    """Foreground detection by a two-Gaussian mixture model of the
    grey-level histogram. Adapted from HistomicsTK's ``simple_mask``
    (https://github.com/DigitalSlideArchive/HistomicsTK).

    Args:
        img: H x W x 3 RGB image (uint8).
        bandwidth: KDE bandwidth for smoothing the grey-level histogram.
        bgnd_std: background Gaussian std, used if its estimation fails.
        tissue_std: tissue Gaussian std, used if its estimation fails.
        min_peak_width, max_peak_width: peak widths searched in the KDE
            histogram to initialize the fit.
        fraction: fraction of pixels sampled to build the model.
        min_tissue_prob: minimum probability for a tissue pixel.
        rng: seed or generator for the pixel sampling.
    """
    _check_rgb(img)
    rng = np.random.default_rng(rng)

    grey = (255 * color.rgb2gray(img)).astype(np.uint8)
    n = int(fraction * grey.size)
    sample = rng.choice(grey.ravel(), n)[:, np.newaxis]

    # kernel-density smoothed histogram, flipped so that the (bright)
    # background mode is on the left
    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(sample)
    x_hist = np.linspace(0, 255, 256)
    y_hist = np.exp(kde.score_samples(x_hist[:, np.newaxis]))
    y_hist = np.flipud(y_hist / y_hist.sum())

    # initial means: highest peak is background, highest of the rest tissue
    peaks = signal.find_peaks_cwt(y_hist, np.arange(min_peak_width, max_peak_width))
    bg_peak = peaks[0]
    if len(peaks) > 1:
        tissue_peak = peaks[y_hist[peaks[1:]].argmax() + 1]
    else:  # no second peak: initial guess at 2/3 of the range
        tissue_peak = x_hist[int(np.round(0.66 * x_hist.size))].item()

    bg_scale = _estimate_variance(x_hist, y_hist, bg_peak)
    if bg_scale == -1:
        bg_scale = bgnd_std
    tissue_scale = _estimate_variance(x_hist, y_hist, tissue_peak)
    if tissue_scale == -1:
        tissue_scale = tissue_std

    mix = y_hist[bg_peak] * (bg_scale * (2 * np.pi) ** 0.5)

    def gaussian_mixture(x, mu1, mu2, sigma1, sigma2, p):
        return (p * norm(loc=mu1, scale=sigma1).pdf(x)
                + (1 - p) * norm(loc=mu2, scale=sigma2).pdf(x))

    def residuals(params, y, x):
        return np.sum((y - gaussian_mixture(x, *params)) ** 2)

    mu_bg, mu_tissue, sigma_bg, sigma_tissue, p = fmin_slsqp(
        residuals, [bg_peak, tissue_peak, bg_scale, tissue_scale, mix],
        args=(y_hist, x_hist),
        bounds=[(0, 255), (0, 255), (np.spacing(1), 10), (np.spacing(1), 50), (0, 1)],
        iprint=0)

    background = norm(loc=mu_bg, scale=sigma_bg)
    tissue = norm(loc=mu_tissue, scale=sigma_tissue)

    # maximum-likelihood threshold, beyond the background mean
    diff = (1 - p) * tissue.pdf(x_hist) - p * background.pdf(x_hist)
    candidates = np.flatnonzero(diff >= 0)
    ml = x_hist[candidates[x_hist[candidates] > mu_bg][0]]

    # tissue limits (min_prob, 1 - min_prob), back in un-flipped grey levels
    endpoints = np.sort(255 - np.asarray(tissue.interval(1 - min_tissue_prob / 2)))
    ml = 255 - ml

    mask = (grey <= ml) & (grey >= endpoints[0]) & (grey <= endpoints[1])
    return mask, None


def _estimate_variance(x: np.ndarray, y: np.ndarray, peak: float) -> float:
    """Std of a histogram peak from its full width at half maximum (FWHM),
    tracing down both sides of ``peak``; if one side cannot be traced the
    FWHM is taken as twice the other half-width. Returns -1 if neither side
    can be traced. Adapted from HistomicsTK.
    """
    peak = int(peak)
    half = y[peak] / 2

    left = peak
    while left >= 0 and y[left] > half:
        left -= 1
    right = peak
    while right < y.size and y[right] > half:
        right += 1

    def left_crossing():
        slope = (y[left + 1] - y[left]) / (x[left + 1] - x[left])
        return (half - y[left]) / slope + x[left]

    def right_crossing():
        slope = (y[right] - y[right - 1]) / (x[right] - x[right - 1])
        return (half - y[right]) / slope + x[right]

    left_ok, right_ok = left != -1, right != y.size
    if left_ok and right_ok:
        return (right_crossing() - left_crossing()) / 2.355
    if right_ok:
        return 2 * (right_crossing() - x[peak]) / 2.355
    if left_ok:
        return 2 * (x[peak] - left_crossing()) / 2.355
    return -1


# ----------------------------------------------------------------------
# td++: stricter tissue detection with artifact removal
# ----------------------------------------------------------------------

#: Defaults of td++ (lengths in microns, areas in mm^2, optical densities in log10 units).
TDPP_DEFAULTS: dict = {
    "bg_block_um": 500.0,    # block size for the local background (uneven lighting)
    "od_low": 0.03,          # hysteresis: tissue grows into pixels with max-channel OD >= od_low ...
    "od_high": 0.15,         # ... from seeds with OD >= od_high
    "tint_low": 0.01,        # weak evidence: eosin tint (green OD above red/blue) >= this, over ~tint_um (mucin) ...
    "tint_um": 15.0,         # ... smoothing radius of the tint
    "texture_low": 2.0,      # weak evidence: band-pass grey-level energy >= this (fat-cell membranes); 0: off
    "texture_um": 22.0,      # smoothing radius of the texture energy
    "weak_open_um": 24.0,    # weak-only areas thinner than about twice this are dropped (the rim of stained tissue)
    "open_um": 0.0,          # radius of an opening against hairlines (0: none; it erases fat-cell membranes)
    "close_um": 32.0,        # radius of the closing that rejoins broken fat-cell membranes and loose stroma
    "speck_mm2": 0.005,      # objects smaller than this are dropped (dust, debris)
    "hole_area_mm2": 0.05,   # holes smaller than this are filled (fat cells); larger ones are background
    "keep_frac": 0.005,      # a piece is kept only if >= keep_frac of the largest piece ...
    "min_area_mm2": 0.25,    # ... and >= min_area_mm2
    "dark_od": 0.8,          # dark artifact: mean OD >= dark_od ...
    "dark_chroma": 0.35,     # ... and colourless: (max - min) / mean channel OD <= dark_chroma (ink, marker crosses)
    "dark_min_mm2": 0.01,    # smallest dark artifact
    "dark_margin_um": 24.0,  # margin cut around a dark artifact (its lighter rim)
    "grey_chroma": 0.4,      # unstained piece: median OD chroma of its stained pixels below this (dirt, coverslip edge)
    "blur": True,            # out-of-focus blocks (needs the pyramid: tissue_regions only)
    "blur_mpp": 2.0,         # resolution of the blur check
    "blur_block_um": 500.0,  # block size of the blur check
    "blur_rel": 0.2,         # a block is blurred when its Laplacian variance < blur_rel x the slide's median
    "blur_min_tissue": 0.5,  # only blocks with at least this tissue fraction are judged
}


def _od(img: np.ndarray, block_px: int) -> np.ndarray:
    """Optical density of each channel relative to the *local* background: per block, the 90th percentile of the
    bright, colourless pixels (grey >= 200, saturation < 0.15) whose tint (green below red and blue) is at most
    6 levels above the slide's glass (the most common tint of such pixels; glass is pink-tinted on some slides): so
    faintly stained mucin is no glass. Blocks without enough of them are filled from the nearest block with glass;
    the result is smoothed and resized to the image. Corrects uneven lighting before thresholding. Pure white pixels
    (all channels >= 254: the area a scanner did not scan, filled in) are no background sample and get OD 0, so the
    scanned glass next to them does not look like faint tissue."""
    f = img.astype(np.float32)
    h, w = f.shape[:2]
    grey = f.mean(2)
    sat = (f.max(2) - f.min(2)) / np.maximum(f.max(2), 1.0)
    unscanned = f.min(2) >= 254
    cand = (grey >= 200) & (sat < 0.15) & ~unscanned
    tint = np.minimum(f[..., 0], f[..., 2]) - f[..., 1]
    if cand.any():
        t = np.clip(np.round(tint[cand]).astype(np.int64) + 64, 0, 191)
        glass_tint = int(np.argmax(np.bincount(t, minlength=192))) - 64
        cand &= tint <= glass_tint + 6.0
    nby, nbx = max(1, -(-h // block_px)), max(1, -(-w // block_px))
    bg = np.full((nby, nbx, 3), np.nan, np.float32)
    for by in range(nby):
        for bx in range(nbx):
            sl = (slice(by * block_px, (by + 1) * block_px), slice(bx * block_px, (bx + 1) * block_px))
            c = cand[sl]
            if c.sum() >= 0.1 * c.size or (c.sum() >= 50 and c.sum() >= 0.5 * (~unscanned[sl]).sum()):
                bg[by, bx] = np.percentile(f[sl][c], 90, axis=0)
    ok = ~np.isnan(bg[..., 0])
    if not ok.any():
        bg[:] = 255.0
    elif not ok.all():                      # nearest block with glass (tissue-dense blocks have none)
        idx = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        bg = bg[idx[0], idx[1]]
    if nby > 1 or nbx > 1:
        bg = cv2.GaussianBlur(bg, (3, 3), 0, borderType=cv2.BORDER_REPLICATE)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR) if (nby, nbx) != (h, w) else bg
    bg = np.maximum(bg.reshape(h, w, 3), 1.0)
    od = -np.log10(np.clip((f + 1.0) / (bg + 1.0), 1e-3, 1.0))
    od[unscanned] = 0.0
    return od


def _keep_pieces(mask: np.ndarray, min_px: float, keep_frac: float) -> tuple[np.ndarray, int]:
    """Components >= max(min_px, keep_frac x the largest); -> (mask, number dropped)."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask, 0
    areas = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    keep = areas >= max(min_px, keep_frac * areas.max())
    return keep[lab - 1] & (lab > 0), int((~keep).sum())


def tdpp_masks(img: np.ndarray, mpp: float, **params) -> dict:
    """td++ on an RGB image at ``mpp`` microns per pixel (the 8 um/px level, typically).

    1. optical density against the local background (uneven lighting);
    2. tissue by hysteresis: seeds with max-channel OD >= ``od_high`` grown into pixels with OD >= ``od_low`` or
       weak evidence: an eosin tint >= ``tint_low`` (green OD above the mean of red and blue, smoothed over
       ``tint_um``: faint mucin) or a band-pass grey-level energy >= ``texture_low`` (smoothed over ``texture_um``:
       the membranes of fat cells); weak evidence counts only where it connects to tissue, and areas of weak evidence
       alone are opened with ``weak_open_um`` (the band-pass and the smoothing leave a thin rim around stained tissue);
    3. closing (``close_um``: broken fat-cell membranes, loose stroma), optional opening (``open_um``), objects
       < ``speck_mm2`` dropped;
    4. holes < ``hole_area_mm2`` filled (fat cells), larger ones stay background, also inside the tissue;
    5. dark artifacts (marker crosses, ink, burnt or folded tissue): mean OD >= ``dark_od`` and colourless
       (OD chroma <= ``dark_chroma``), >= ``dark_min_mm2``, widened by ``dark_margin_um``, cut out;
    6. fragments: pieces < ``keep_frac`` of the largest or < ``min_area_mm2`` dropped;
    7. unstained pieces (dirt on the glass, the coverslip's edge): a piece whose stained pixels (OD >= ``od_high``)
       are colourless, median OD chroma < ``grey_chroma`` (H&E tissue, fat included, is about 0.7 to 1.2), is
       dropped as an artifact.

    Returns ``{"tissue": mask, "dark": mask, "grey": mask, "info": {...}}`` (masks of the image's shape; ``tissue``
    already without the artifacts).
    """
    _check_rgb(img)
    p = {**TDPP_DEFAULTS, **params}
    unknown = set(params) - set(TDPP_DEFAULTS)
    if unknown:
        raise TypeError(f"td++: unknown parameters {sorted(unknown)}")
    px_area = (mpp / 1000.0) ** 2                                  # mm^2 per pixel
    n_px = lambda mm2: max(1, round(mm2 / px_area))
    od = _od(img, max(8, round(p["bg_block_um"] / mpp)))
    odmax, odmean = od.max(2), od.mean(2)
    unscanned = img.min(2) >= 254
    w = (~unscanned).astype(np.float32)

    def smooth(a, um):                      # normalised: unscanned pixels carry no weight
        s = max(um / mpp / 2.0, 0.5)
        return ndimage.gaussian_filter(a * w, s) / np.maximum(ndimage.gaussian_filter(w, s), 1e-3)

    # weak evidence is faint by definition: both signals are clipped to faint amplitudes before smoothing, so the
    # strong edges of stained tissue do not spread a halo over the glass
    tl, xl = p["tint_low"], p["texture_low"]
    tint = smooth(np.clip(od[..., 1] - 0.5 * (od[..., 0] + od[..., 2]), -4 * tl, 4 * tl), p["tint_um"])
    low = (odmax >= p["od_low"]) | (tint >= tl)
    texture = np.zeros_like(odmax)
    if xl > 0:
        g = img.mean(2, dtype=np.float32)
        dog = ndimage.gaussian_filter(g, 0.7) - ndimage.gaussian_filter(g, 2.0)
        texture = np.sqrt(smooth(np.clip(dog, -3 * xl, 3 * xl) ** 2, p["texture_um"]))
        # the edge of an unscanned (filled-in white) area is no texture
        texture[ndimage.binary_dilation(unscanned, iterations=max(3, round(p["texture_um"] / mpp)))] = 0.0
        low |= texture >= xl
    low &= ~unscanned
    lab, n = ndimage.label(low)
    seeded = np.zeros(n + 1, bool)
    seeded[np.unique(lab[(odmax >= p["od_high"]) & low])] = True
    seeded[0] = False
    tissue = seeded[lab]
    r = round(p["weak_open_um"] / mpp)
    if r >= 1:
        strong = tissue & (odmax >= p["od_low"])
        tissue = strong | skm.binary_opening(tissue & ~strong, skm.disk(r))
    r = round(p["open_um"] / mpp)
    if r >= 1:
        tissue = skm.binary_opening(tissue, skm.disk(r))
    r = round(p["close_um"] / mpp)
    if r >= 1:
        tissue = skm.binary_closing(tissue, skm.disk(r))
    tissue = skm.remove_small_objects(tissue, min_size=n_px(p["speck_mm2"]))
    tissue = skm.remove_small_holes(tissue, area_threshold=n_px(p["hole_area_mm2"]))
    chroma = (od.max(2) - od.min(2)) / (odmean + 1e-3)
    dark = (odmean >= p["dark_od"]) & (chroma <= p["dark_chroma"])
    dark = skm.remove_small_objects(dark, min_size=n_px(p["dark_min_mm2"]))
    m = round(p["dark_margin_um"] / mpp)
    if m >= 1 and dark.any():
        dark = skm.binary_dilation(dark, skm.disk(m))
    before = int(tissue.sum())
    tissue = skm.remove_small_objects(tissue & ~dark, min_size=n_px(p["speck_mm2"]))
    tissue, n_drop = _keep_pieces(tissue, n_px(p["min_area_mm2"]), p["keep_frac"])
    grey = np.zeros_like(tissue)
    lab, _ = ndimage.label(tissue)
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        piece = lab[sl] == k
        stained = piece & (odmax[sl] >= p["od_high"])
        sel = stained if stained.sum() >= 20 else piece
        if np.median(chroma[sl][sel]) < p["grey_chroma"]:
            grey[sl] |= piece
    tissue &= ~grey
    info = {"method": "td++", "params": p, "work_mpp": float(mpp),
            "weak_mm2": round(float((tissue & (odmax < p["od_low"])).sum()) * px_area, 4),
            "tissue_mm2_before_artifacts": round(before * px_area, 4),
            "dark_mm2": round(float(dark.sum()) * px_area, 4), "grey_mm2": round(float(grey.sum()) * px_area, 4),
            "fragments_dropped": n_drop, "tissue_mm2": round(float(tissue.sum()) * px_area, 4)}
    return {"tissue": tissue, "dark": dark, "grey": grey, "info": info}


def tdpp_foreground(img: np.ndarray, mpp: float = 8.0, **params) -> DetectorResult:
    """:func:`tdpp_masks` as a detector (mask of tissue without dark artifacts; no blur check, which needs the
    pyramid)."""
    params = {k: v for k, v in params.items() if k != "blur"}
    return tdpp_masks(img, mpp, blur=False, **params)["tissue"], None


def blur_blocks(raster, tissue: np.ndarray, sx: float, sy: float, *, blur_mpp: float = 2.0,
                block_um: float = 500.0, rel: float = 0.2, min_tissue: float = 0.5) -> tuple[np.ndarray, dict]:
    """Out-of-focus blocks of the tissue: the pyramid level closest to ``blur_mpp`` is read block by block (blocks
    of ``block_um``) where the work-level ``tissue`` mask covers at least ``min_tissue`` of the block; the variance
    of the grey-level Laplacian over the tissue pixels is compared with the median over all judged blocks; blocks
    below ``rel`` x that median are blurred. ``sx, sy``: level-0 pixels per work-level pixel. Returns (blur mask
    at the work level, info)."""
    mpp0 = float(raster.get_mpp_for_level(0))
    k = min(range(raster.nlevels), key=lambda lv: abs(np.log(raster.get_mpp_for_level(lv) / blur_mpp)))
    mpp_k = float(raster.get_mpp_for_level(k))
    wk, hk = raster.shape(k).width, raster.shape(k).height
    w0 = raster.shape(0).width
    fk = (w0 / wk)                                  # level-0 pixels per level-k pixel
    bw = max(2, round(block_um / (sx * mpp0)))  # block size in work pixels
    h, w = tissue.shape
    blocks, scores = [], []
    for y in range(0, h, bw):
        for x in range(0, w, bw):
            t = tissue[y:y + bw, x:x + bw]
            if t.mean() < min_tissue:
                continue
            x0, y0 = int(x * sx / fk), int(y * sy / fk)
            x1, y1 = min(wk, int((x + t.shape[1]) * sx / fk)), min(hk, int((y + t.shape[0]) * sy / fk))
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            reg = np.asarray(raster.get_region_px(x0, y0, x1 - x0, y1 - y0, level=k))[..., :3]
            grey = reg.astype(np.float32).mean(2)
            lap = cv2.Laplacian(grey, cv2.CV_32F, ksize=3)
            tm = cv2.resize(t.astype(np.uint8), (lap.shape[1], lap.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            if tm.sum() < 16:
                continue
            blocks.append((y, x, t.shape))
            scores.append(float(lap[tm].var()))
    blur = np.zeros_like(tissue, dtype=bool)
    med = float(np.median(scores)) if scores else 0.0
    n = 0
    for (y, x, shp), v in zip(blocks, scores):
        if med > 0 and v < rel * med:
            blur[y:y + shp[0], x:x + shp[1]] = tissue[y:y + shp[0], x:x + shp[1]]
            n += 1
    return blur, {"blur_level": int(k), "blur_mpp": mpp_k, "blocks_judged": len(scores), "blocks_blurred": n,
                  "laplacian_var_median": round(med, 3)}


METHODS: dict[str, Callable[..., DetectorResult]] = {
    "fast-he": he_fast_foreground,
    "simple-he": he_simple_foreground,
    "simple": simple_foreground,
    "fesi": fesi_foreground,
    "htk": htk_foreground,
    "td++": tdpp_foreground,
}


# ----------------------------------------------------------------------
# Tissue regions as polygons
# ----------------------------------------------------------------------

def mask_to_polygons(mask: np.ndarray, sx: float = 1.0, sy: float = 1.0, *,
                     min_area: float = 0.0, hole_area: float = 0.0,
                     tolerance: float = 0.0) -> list[Polygon]:
    """Polygons of the connected components of a boolean mask.

    Contours are traced with OpenCV, widened by half a pixel and shifted by
    (0.5, 0.5), so that a polygon follows the pixel *edges* (pixel ``i`` spans
    ``[i, i + 1]``). The polygons are scaled by ``(sx, sy)``; ``min_area``,
    ``hole_area`` (square units) and ``tolerance`` (Douglas-Peucker
    simplification) are all in these scaled coordinates. Holes smaller than
    ``hole_area`` are filled, larger ones kept; components smaller than
    ``min_area`` are dropped.

    Returns:
        polygons sorted by decreasing area, in scaled coordinates.
    """
    m = np.ascontiguousarray(mask.astype(np.uint8))
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    xy = lambda c: c[:, 0, :].astype(float)
    out: list[Polygon] = []
    for i, c in enumerate(contours):
        if hier[i][3] != -1 or len(c) < 3:           # not an outer contour
            continue
        holes = []
        j = hier[i][2]
        while j != -1:
            if len(contours[j]) >= 3:
                h = Polygon(xy(contours[j]))
                if h.area * sx * sy >= hole_area:
                    holes.append(xy(contours[j]))
            j = hier[j][0]
        poly = Polygon(xy(c), holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        poly = affinity.translate(poly.buffer(0.5, join_style="mitre"), 0.5, 0.5)
        polys = [poly] if poly.geom_type == "Polygon" else list(getattr(poly, "geoms", []))
        for q in polys:
            q = affinity.scale(q, sx, sy, origin=(0, 0))
            if q.is_empty or q.area < min_area:
                continue
            if tolerance > 0:
                q = q.simplify(tolerance, preserve_topology=True)
            if not q.is_empty and q.geom_type == "Polygon":
                out.append(q)
    return sorted(out, key=lambda q: -q.area)


def tissue_regions(raster, *, method: str = "simple-he", work_mpp: float = 8.0,
                   tolerance_um: float = 10.0, min_area_mm2: float | None = None,
                   hole_area_mm2: float | None = None, **detector_kwargs) -> dict:
    """Tissue pieces of an imported pyramid: an outline polygon and a
    bounding box per piece, in level-0 pixel coordinates.

    The tissue is detected on the pyramid level whose resolution is closest to
    ``work_mpp`` (microns per pixel), see :func:`detect_foreground`
    (``simple-he`` keeps holes here so that ``hole_area_mm2`` decides). Holes
    below ``hole_area_mm2`` are filled, pieces below ``min_area_mm2`` dropped,
    the outlines simplified with ``tolerance_um`` (Douglas-Peucker).

    ``method="td++"`` (:func:`tdpp_masks`) takes its parameters as keyword
    arguments (``TDPP_DEFAULTS``; ``min_area_mm2`` and ``hole_area_mm2``
    default to td++'s 0.25 and 0.02 mm^2 instead of 0.25 and 0.1), adds the
    out-of-focus check on the pyramid (:func:`blur_blocks`, unless
    ``blur=False``) and returns the removed artifacts too (dark, unstained "grey" pieces, blurred blocks).

    Returns:
        ``{"pieces": [{"outline": Polygon, "bbox": Polygon, "area_um2": float}],
        "artifacts": [{"kind": "dark" | "grey" | "blur", "polygon": Polygon, "area_um2": float}],
        "info": {...}}``, pieces sorted by decreasing area (``artifacts`` empty
        except for td++); ``info`` has the working level and resolution, the
        threshold and the parameters.
    """
    mpp0 = float(raster.get_mpp_for_level(0))
    levels = range(raster.nlevels)
    k = min(levels, key=lambda lv: abs(np.log(raster.get_mpp_for_level(lv) / work_mpp)))
    mpp_k = float(raster.get_mpp_for_level(k))
    w0, h0 = raster.shape(0).width, raster.shape(0).height
    wk, hk = raster.shape(k).width, raster.shape(k).height
    sx, sy = w0 / wk, h0 / hk

    img = np.asarray(raster.get_plane(k))[..., :3]
    kwargs = dict(detector_kwargs)
    um2 = lambda mm2: mm2 * 1e6 / (mpp0 * mpp0)       # mm^2 -> level-0 px^2
    artifacts, extra = [], {}
    if method == "td++":
        min_area_mm2 = TDPP_DEFAULTS["min_area_mm2"] if min_area_mm2 is None else min_area_mm2
        hole_area_mm2 = TDPP_DEFAULTS["hole_area_mm2"] if hole_area_mm2 is None else hole_area_mm2
        res = tdpp_masks(img, mpp_k, min_area_mm2=min_area_mm2, hole_area_mm2=hole_area_mm2, **kwargs)
        p = res["info"]["params"]
        mask, th, extra = res["tissue"], None, dict(res["info"])
        blur = np.zeros_like(mask)
        if p["blur"] and mask.any():
            blur, binfo = blur_blocks(raster, mask, sx, sy, blur_mpp=p["blur_mpp"], block_um=p["blur_block_um"],
                                      rel=p["blur_rel"], min_tissue=p["blur_min_tissue"])
            extra.update(binfo)
            px_area = (mpp_k / 1000.0) ** 2
            extra["blur_mm2"] = round(float(blur.sum()) * px_area, 4)
            mask, n2 = _keep_pieces(mask & ~blur, max(1, round(min_area_mm2 / px_area)), p["keep_frac"])
            extra["fragments_dropped"] += n2
            extra["tissue_mm2"] = round(float(mask.sum()) * px_area, 4)
        for kind, m in (("dark", res["dark"]), ("grey", res["grey"]), ("blur", blur)):
            for q in mask_to_polygons(m, sx, sy, tolerance=tolerance_um / mpp0):
                artifacts.append({"kind": kind, "polygon": q, "area_um2": float(q.area * mpp0 * mpp0)})
    else:
        min_area_mm2 = 0.25 if min_area_mm2 is None else min_area_mm2
        hole_area_mm2 = 0.1 if hole_area_mm2 is None else hole_area_mm2
        if method == "simple-he":
            kwargs.setdefault("fill_holes", False)
        mask, th = detect_foreground(img, method=method, **kwargs)

    polys = mask_to_polygons(mask, sx, sy, min_area=um2(min_area_mm2),
                             hole_area=um2(hole_area_mm2),
                             tolerance=tolerance_um / mpp0)
    pieces = []
    for p in polys:
        x0, y0, x1, y1 = p.bounds
        pieces.append({"outline": p, "bbox": box(x0, y0, x1, y1),
                       "area_um2": float(p.area * mpp0 * mpp0)})
    info = {"method": method, "threshold": None if th is None else float(th),
            "work_level": int(k), "work_mpp": mpp_k, "mask_size": [int(wk), int(hk)],
            "tolerance_um": tolerance_um, "min_area_mm2": min_area_mm2,
            "hole_area_mm2": hole_area_mm2, **{k: v for k, v in extra.items() if k not in ("method", "work_mpp")}}
    return {"pieces": pieces, "artifacts": artifacts, "info": info}
