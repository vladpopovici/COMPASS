# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Label images (BMP, PNG) <-> COMPASS object maps.

Read with Pillow, imported lazily: it returns the indices of palette images,
where OpenCV and libvips return their colors.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import logging
import re
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from os import PathLike
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..core.labelmap import MAX_LABEL, LabelMap, LabelTable, write_label_map
from ..core.zarr_raster import ZarrRaster

logger = logging.getLogger(__name__)

#: largest label image read or written, in pixels
MAX_PIXELS = 4_000_000_000
_ROWS = 2048

Color = str | Sequence[int]


class ImportedMap(NamedTuple):
    """Result of :func:`image2map`."""
    map: LabelMap
    report: dict


@contextmanager
def _large_images(limit: int):
    """Pillow refuses images above ~180 Mpx by default; label images may be
    larger. Applies the given limit instead, for the duration."""
    from PIL import Image
    before = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = limit
    try:
        yield Image
    finally:
        Image.MAX_IMAGE_PIXELS = before


def _rgb(color: Color) -> int:
    """A color, "#rrggbb" or (r, g, b), as one integer."""
    if isinstance(color, str):
        if not re.fullmatch(r"#?[0-9a-fA-F]{6}", color):
            raise ValueError(f"color {color!r} is not #rrggbb")
        return int(color.lstrip("#"), 16)
    r, g, b = (int(v) for v in color)
    if not all(0 <= v <= 255 for v in (r, g, b)):
        raise ValueError(f"color {color!r} outside 0..255")
    return r << 16 | g << 8 | b


def _hex(color: int) -> str:
    return f"#{int(color):06x}"


def _some(values: Sequence[object], n: int = 8) -> str:
    return ", ".join(str(v) for v in values[:n]) + (f", ... ({len(values)} in total)" if len(values) > n else "")


def _from_values(a: np.ndarray, remap: Mapping[int, int] | None, warn: list[str]) -> np.ndarray:
    """Labels from the values of a single-channel image."""
    if a.dtype == bool:
        a = a.astype(np.uint8)
    if a.dtype.kind not in "ui":
        raise ValueError(f"cannot take labels from {a.dtype} pixels")
    if a.size and a.min() < 0:
        raise ValueError("negative pixel values")
    top = int(a.max()) if a.size else 0
    if top > 2 ** 24:
        raise ValueError(f"pixel values up to {top}: not a label image")
    lut = np.arange(max(top, MAX_LABEL) + 1, dtype=np.int64)
    for old, new in (remap or {}).items():
        if not 0 <= int(new) <= MAX_LABEL:
            raise ValueError(f"remap: label {new} outside 0..{MAX_LABEL}")
        if 0 <= int(old) < lut.size:
            lut[int(old)] = int(new)
    values = np.flatnonzero(np.bincount(a.ravel(), minlength=1)) if top <= 0xFFFF else np.unique(a)
    high = values[lut[values] > MAX_LABEL]
    if high.size:
        raise ValueError(f"values above {MAX_LABEL}: {_some(high.tolist())}; give each a label with remap")
    if not remap and values.tolist() in ([0, MAX_LABEL], [MAX_LABEL]):
        warn.append("the image is a 0/255 mask: its region has label 255 (remap 255 to 1 for label 1)")
    return lut.astype(np.uint8)[a]


def _from_colors(a: np.ndarray, colors: Mapping[int, Color] | None, background: Color,
                 warn: list[str]) -> tuple[np.ndarray, dict[int, str]]:
    """Labels from an (h, w, 3) image, and the color of each label."""
    present = np.zeros(1 << 24, dtype=bool)
    pack = lambda b: b[..., 0].astype(np.uint32) << 16 | b[..., 1].astype(np.uint32) << 8 | b[..., 2]
    for y in range(0, a.shape[0], _ROWS):
        present[pack(a[y:y + _ROWS])] = True
    found = np.flatnonzero(present)
    bg = _rgb(background)
    if colors is None:
        rest = found[found != bg]
        if rest.size > MAX_LABEL:
            raise ValueError(f"{rest.size} colors, at most {MAX_LABEL} are possible: smoothed edges or lossy "
                             "compression? Save the labels without interpolation, or list the colors")
        if rest.size == found.size:
            warn.append(f"no pixel has the background color {_hex(bg)}: every color became a region")
        table = {i: int(c) for i, c in enumerate(rest, start=1)}
    else:
        table = {int(k): _rgb(c) for k, c in colors.items()}
        if any(not 0 <= k <= MAX_LABEL for k in table):
            raise ValueError(f"colors: labels must be within 0..{MAX_LABEL}")
        if len(set(table.values())) != len(table):
            raise ValueError("colors: two labels have the same color")
        if 0 not in table and bg not in table.values():
            table[0] = bg
        unknown = np.setdiff1d(found, list(table.values()))
        if unknown.size:
            raise ValueError(f"colors without a label: {_some([_hex(c) for c in unknown])}")
    lut = np.zeros(1 << 24, dtype=np.uint8)
    for k, c in table.items():
        lut[c] = k
    out = np.empty(a.shape[:2], dtype=np.uint8)
    for y in range(0, a.shape[0], _ROWS):
        out[y:y + _ROWS] = lut[pack(a[y:y + _ROWS])]
    return out, {k: _hex(c) for k, c in table.items() if k > 0}


def read_label_image(path: str | Path | PathLike, *,
                     colors: Mapping[int, Color] | None = None,
                     background: Color = "#000000",
                     remap: Mapping[int, int] | None = None,
                     max_pixels: int = MAX_PIXELS) -> tuple[np.ndarray, dict[int, str], list[str]]:
    """Read a BMP or PNG label image: (labels, color per label where the image
    has one, warnings). See :func:`image2map` for the arguments."""
    if colors is not None and remap is not None:
        raise ValueError("give colors or remap, not both")
    warn: list[str] = []
    with _large_images(max_pixels) as Image, Image.open(path) as im:
        if im.format not in ("PNG", "BMP"):
            raise ValueError(f"{Path(path).name}: {im.format}, expected PNG or BMP")
        if im.width * im.height > max_pixels:
            raise ValueError(f"{Path(path).name}: {im.width} x {im.height} is above max_pixels")
        mode = im.mode
        if mode == "P" and colors is None:
            palette = im.getpalette("RGB") or []
            labels = _from_values(np.asarray(im), remap, warn)
            used = [k for k in np.flatnonzero(np.bincount(labels.ravel())).tolist() if k > 0]
            own = {} if remap else {k: _hex(_rgb(palette[3 * k:3 * k + 3])) for k in used if 3 * k + 3 <= len(palette)}
            return labels, own, warn
        if mode in ("1", "L", "I;16", "I;16B", "I") and colors is None:
            return _from_values(np.asarray(im), remap, warn), {}, warn
        if mode == "LA":
            a = np.asarray(im)
            return _from_values(np.where(a[..., 1] == 0, 0, a[..., 0]).astype(np.uint8), remap, warn), {}, warn
        if mode in ("RGBA", "RGBX") or (mode == "P" and "transparency" in im.info):
            a = np.array(im.convert("RGBA"))
            clear = a[..., 3] == 0
            if clear.any():                       # transparent: background
                bg = _rgb(background)
                a[clear, :3] = (bg >> 16, bg >> 8 & 255, bg & 255)
            a = a[..., :3]
        else:
            a = np.asarray(im.convert("RGB"))
    if colors is None and np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2]):
        return _from_values(a[..., 0], remap, warn), {}, warn      # greys saved as RGB
    if remap is not None:
        raise ValueError("remap is for greyscale and palette images; this one has colors")
    labels, own = _from_colors(a, colors, background, warn)
    return labels, own, warn


def _placement(size: tuple[int, int], raster: ZarrRaster, space: str) -> tuple[float, float, float, str]:
    """How an image of (width, height) lies on level 0 of the pyramid:
    (level-0 pixels per image pixel, x and y of the image's corner at level 0,
    description)."""
    iw, ih = size
    fits: dict[str, tuple[float, float, float, str]] = {}
    shape = raster.shape(0)
    for lv in range(raster.nlevels):
        s = raster.shape(lv)
        if abs(s.width - iw) <= 1 and abs(s.height - ih) <= 1:
            fits["pyramid"] = (float(raster.between_level_scaling_factor(lv, 0)), 0.0, 0.0, f"pyramid level {lv}")
            break
    record = raster.info.get("import") or {}
    source, transform = record.get("source", {}), record.get("transform", {})
    if source.get("width") and source.get("height") and transform.get("matrix"):
        (sx, _, tx), (_, _, ty) = transform["matrix"]
        d = 1
        while source["width"] / d >= max(iw - 1, 1):
            if abs(source["width"] / d - iw) <= 1 and abs(source["height"] / d - ih) <= 1:
                fits["source"] = (d * sx, tx, ty, f"whole source slide, reduced x{d}")
                break
            d *= 2
    if space != "auto":
        fits = {k: v for k, v in fits.items() if k == space}
    if not fits:
        levels = ", ".join(f"{raster.shape(k).width} x {raster.shape(k).height}" for k in range(raster.nlevels))
        raise ValueError(f"the image is {iw} x {ih}, which is no level of the "
                         f"{shape.width} x {shape.height} slide ({levels})"
                         + (f" nor of its {source['width']} x {source['height']} source" if source.get("width") else "")
                         + "; give downsample and offset")
    if len(fits) == 2 and fits["pyramid"][:3] != fits["source"][:3]:
        raise ValueError(f"the image could be {fits['pyramid'][3]} or the {fits['source'][3]}; "
                         "choose with space='pyramid' or 'source'")
    return next(iter(fits.values()))


def image2map(src_path: str | Path | PathLike,
              dst_path: str | Path | PathLike,
              raster: ZarrRaster, *,
              labels: LabelTable | None = None,
              colors: Mapping[int, Color] | None = None,
              background: Color = "#000000",
              remap: Mapping[int, int] | None = None,
              space: str = "auto",
              downsample: float | None = None,
              offset: tuple[float, float] = (0.0, 0.0),
              overwrite: bool = False,
              max_pixels: int = MAX_PIXELS) -> ImportedMap:
    """Convert a label image (BMP, PNG) to an object map of a slide.

    The image is enlarged to the slide's full size without interpolation. Its
    size says where it belongs: a level of the pyramid, or a power-of-two
    reduction of the whole source slide the pyramid was cropped from (through
    the import record). Any other size needs ``downsample``.

    What the pixels mean depends on the image:

    - greyscale and palette images: the value (palette index) is the label;
    - RGB images: ``colors`` gives the color of each label, or every color
      except ``background`` gets a label, in the order of its #rrggbb code.
      Transparent pixels are background.

    Args:
        src_path: the image.
        dst_path: the map to write (see :func:`compass.core.map_path`).
        raster: the slide's pyramid.
        labels: names (and colors) of the labels, as in
            :func:`compass.core.write_label_map`.
        colors: label -> "#rrggbb" or (r, g, b); all colors of the image must
            be listed (or be the background).
        background: the color of label 0 in RGB images.
        remap: value -> label, for greyscale and palette images; values that
            are not listed stay as they are.
        space: "pyramid" or "source", if the size fits both.
        downsample: level-0 pixels per image pixel; replaces the matching by
            size.
        offset: with ``downsample``, the level-0 position (x, y) of the
            image's top left corner. Outside the image the map is 0.
        overwrite: replace an existing label map.
        max_pixels: refuse larger images (they are read into memory).

    Returns:
        the map, and a report: ``placement``, ``labels`` (table),
        ``warnings``.
    """
    if space not in ("auto", "pyramid", "source"):
        raise ValueError("space must be 'auto', 'pyramid' or 'source'")
    src_path = Path(src_path)
    img, own, warn = read_label_image(src_path, colors=colors, background=background, remap=remap,
                                      max_pixels=max_pixels)
    ih, iw = img.shape
    if downsample is None:
        if tuple(offset) != (0.0, 0.0):
            raise ValueError("offset needs downsample")
        scale, ox, oy, where = _placement((iw, ih), raster, space)
        edge = where.startswith("pyramid")
    else:
        if downsample <= 0:
            raise ValueError("downsample must be positive")
        scale, (ox, oy) = float(downsample), (float(offset[0]), float(offset[1]))
        where, edge = f"x{scale:g} at ({ox:g}, {oy:g})", False

    w, h = raster.shape(0).width, raster.shape(0).height
    cols = np.floor((np.arange(w) + 0.5 - ox) / scale).astype(np.int64)
    rows = np.floor((np.arange(h) + 0.5 - oy) / scale).astype(np.int64)
    if edge:     # level sizes are rounded: the last pixels may lack a partner
        cols, rows = np.minimum(cols, iw - 1), np.minimum(rows, ih - 1)

    def read(x: int, y: int, bw: int, bh: int) -> np.ndarray:
        out = np.zeros((bh, bw), dtype=np.uint8)
        c, r = cols[x:x + bw], rows[y:y + bh]
        ci, ri = np.flatnonzero((c >= 0) & (c < iw)), np.flatnonzero((r >= 0) & (r < ih))
        if ci.size and ri.size:
            c, r = c[ci], r[ri]
            win = img[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
            if win.any():
                out[ri[0]:ri[-1] + 1, ci[0]:ci[-1] + 1] = win[:, c - c[0]][r - r[0]]
        return out

    if not (((cols >= 0) & (cols < iw)).any() and ((rows >= 0) & (rows < ih)).any()):
        raise ValueError(f"placed {where}, the image lies outside the slide")
    table: dict[int, dict[str, str]] = {k: {"color": c} for k, c in own.items()}
    for k, v in (labels or {}).items():
        table.setdefault(int(k), {}).update({"name": v} if isinstance(v, str) else v)
    made = write_label_map(dst_path, read, raster, labels=table, overwrite=overwrite,
                           source={"type": "image", "name": src_path.name, "width": iw, "height": ih,
                                   "downsample": scale, "offset": [ox, oy], "placement": where,
                                   **({"remap": {str(k): int(v) for k, v in remap.items()}} if remap else {})})
    for m in warn:
        logger.warning("%s: %s", src_path.name, m)
    return ImportedMap(made, {"placement": where, "labels": made.labels, "warnings": warn})


def map2image(lmap: LabelMap, dst_path: str | Path | PathLike, *,
              level: int = 0, overwrite: bool = False, max_pixels: int = MAX_PIXELS) -> Path:
    """Export a level of a map as a palette image (``.png`` or ``.bmp``): the
    pixel values are the labels, shown in the colors of the label table."""
    dst_path = Path(dst_path)
    if dst_path.suffix.lower() not in (".png", ".bmp"):
        raise ValueError(f"{dst_path.name}: expected .png or .bmp")
    if dst_path.exists() and not overwrite:
        raise FileExistsError(dst_path)
    if not 0 <= level < lmap.nlevels:
        raise ValueError(f"level {level} not in 0..{lmap.nlevels - 1}")
    s = lmap.shape(level)
    if s.width * s.height > max_pixels:
        raise ValueError(f"level {level} is {s.width} x {s.height}: choose a lower resolution level")
    palette = [0, 0, 0]
    for k in range(1, MAX_LABEL + 1):
        c = _rgb(lmap.label_color(k))
        palette += [c >> 16, c >> 8 & 255, c & 255]
    from PIL import Image
    im = Image.fromarray(lmap.get_plane(level))       # greyscale, then relabelled as palette indices
    im.putpalette(palette)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst_path)
    return dst_path
##
