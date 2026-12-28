# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Object maps: single-channel ``uint8`` pyramids with the shape of a slide,
whose pixels name the region they belong to (0: background or not covered,
1..255: regions), typically the result of a segmentation.

A map is a file of its own beside the slide, ``<slide>.<name>.map.zarr``, in
the raster layout of :mod:`compass.core.zarr_raster` plus a ``label_map``
group attribute with a name and a color per label. Every level has the shape
of the slide's level, so pixel (x, y) is the same place in both.

- :class:`LabelMap`, :func:`write_label_map`, :func:`set_label_table`
- pixels: :func:`read_region`, :func:`set_region`, :func:`set_region_zarr`
- annotations: :func:`trace_polygons`, :func:`map_to_layer`,
  :func:`layer_to_map`

Guide: docs/maps.md.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import colorsys
import json
import re
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, NamedTuple

import geopandas as gpd
import numpy as np
import polars as pl
import shapely
import zarr

from .annot import AnnotationStore
from .maptrace import fill_edges, polygon_edges, trace_blocks
from .pyramid import PyramidalRaster
from .zarr_raster import ZarrRaster, box_downsample, create_level_array, write_pyramid_attrs

LABEL_MAP_VERSION = 1
MAP_SUFFIX = ".map.zarr"
MAX_LABEL = 255
_LARGE = 4096     # px; see layer_to_map

#: what a label table may be given as: label -> name, or label -> {"name", "color"}
LabelTable = Mapping[int, str | Mapping[str, str]]
#: labels by number or name
Labels = int | str | Sequence[int | str]

_COLOR = re.compile(r"#[0-9a-fA-F]{6}")


# ---- label tables ------------------------------------------------------------

def default_color(label: int) -> str:
    """A fixed, well separated color per label (golden-ratio hue steps)."""
    rgb = colorsys.hsv_to_rgb((label * 0.618034) % 1.0, 0.75 if label % 2 else 0.55, 0.9)
    return "#" + "".join(f"{round(255 * v):02x}" for v in rgb)


def _label_table(labels: LabelTable) -> dict[int, dict[str, str]]:
    """Check and complete a label table: names are unique, colors #rrggbb."""
    out: dict[int, dict[str, str]] = {}
    for k in sorted(labels, key=int):
        v = labels[k]
        entry = {"name": v} if isinstance(v, str) else dict(v)
        k = int(k)
        if not 1 <= k <= MAX_LABEL:
            raise ValueError(f"label {k} outside 1..{MAX_LABEL} (0 is the background)")
        name = str(entry.get("name") or f"label {k}")
        color = str(entry.get("color") or default_color(k))
        if not _COLOR.fullmatch(color):
            raise ValueError(f"label {k}: color {color!r} is not #rrggbb")
        out[k] = {"name": name, "color": color.lower()}
    names = [v["name"] for v in out.values()]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"label names used more than once: {', '.join(twice)}")
    return out


# ---- the map -----------------------------------------------------------------

class LabelMap(ZarrRaster):
    """An object map, read-only. Everything :class:`ZarrRaster` offers, plus
    the label table. Single-channel ``uint8`` pyramids written without a table
    open too; their labels are called ``label 1``, ``label 2``, ..."""

    def __init__(self, path: str | Path | PathLike):
        super().__init__(path)
        base = self._levels[0]
        if base.dtype != np.uint8 or self.nchannels != 1:
            raise ValueError(f"{path}: not a label map ({self.nchannels} channel(s) of {base.dtype})")
        record = self.info.get("label_map", {})
        if int(record.get("version", 1)) > LABEL_MAP_VERSION:
            raise ValueError(f"{path}: label map version {record['version']} is newer than this code")
        self._labels = _label_table(record.get("labels", {}))

    @property
    def labels(self) -> dict[int, dict[str, str]]:
        """The label table: label -> {"name", "color"}. Labels can be listed
        without occurring in the map, and the other way round."""
        return {k: dict(v) for k, v in self._labels.items()}

    def label_name(self, label: int) -> str:
        entry = self._labels.get(int(label))
        return entry["name"] if entry else f"label {int(label)}"

    def label_color(self, label: int) -> str:
        entry = self._labels.get(int(label))
        return entry["color"] if entry else default_color(int(label))

    def resolve(self, labels: Labels) -> np.ndarray:
        """Label numbers for numbers and/or names (0 is allowed)."""
        items = [labels] if isinstance(labels, (int, str, np.integer)) else list(labels)
        by_name = {v["name"]: k for k, v in self._labels.items()}
        out = []
        for it in items:
            if isinstance(it, str):
                if it not in by_name:
                    raise ValueError(f"unknown label name {it!r}. Available: {', '.join(by_name) or 'none'}")
                it = by_name[it]
            if not 0 <= int(it) <= MAX_LABEL:
                raise ValueError(f"label {it} outside 0..{MAX_LABEL}")
            out.append(int(it))
        return np.unique(np.array(out, dtype=np.uint8))

    def get_region_px(self, x0: int, y0: int, width: int, height: int,
                      level: int = 0, as_type=np.uint8) -> np.ndarray:
        """Labels of a region, always (height, width)."""
        a = super().get_region_px(x0, y0, width, height, level, as_type)
        return a[..., 0] if a.ndim == 3 else a

    def get_plane(self, level: int = 0, as_type=np.uint8) -> np.ndarray:
        a = super().get_plane(level, as_type)
        return a[..., 0] if a.ndim == 3 else a

    def check_aligned(self, raster: PyramidalRaster, level: int = 0) -> None:
        """Raise ValueError unless ``level`` has the same shape in both."""
        if level >= raster.nlevels or level >= self.nlevels or self.shape(level) != raster.shape(level):
            raise ValueError(f"the map and the image differ at level {level}: "
                             f"{_size(self, level)} and {_size(raster, level)}")

    def blocks(self, level: int = 0) -> Iterator[tuple[int, int, np.ndarray]]:
        """(x0, y0, labels) of every shard-sized block of a level."""
        self._check_level(level)
        arr = self._levels[level]
        sy, sx = (arr.shards or arr.chunks)[:2]
        w, h = int(self.widths[level]), int(self.heights[level])
        for y in range(0, h, sy):
            for x in range(0, w, sx):
                yield x, y, self.get_region_px(x, y, min(sx, w - x), min(sy, h - y), level)

    def label_stats(self, level: int = 0) -> pl.DataFrame:
        """One row per label that occurs: ``label``, ``name``, ``pixels`` (at
        ``level``), ``area_um2`` and the bounding box ``x0, y0, x1, y1`` in
        pixels of ``level`` (x1, y1 exclusive). Background is left out."""
        count = np.zeros(MAX_LABEL + 1, dtype=np.int64)
        lo = np.full((MAX_LABEL + 1, 2), np.iinfo(np.int64).max)
        hi = np.zeros((MAX_LABEL + 1, 2), dtype=np.int64)
        for x, y, b in self.blocks(level):
            for k in _values(b):
                if k == 0:
                    continue
                m = b == k
                count[k] += np.count_nonzero(m)
                rows, cols = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
                lo[k] = np.minimum(lo[k], (x + cols[0], y + rows[0]))
                hi[k] = np.maximum(hi[k], (x + cols[-1] + 1, y + rows[-1] + 1))
        ks = np.flatnonzero(count[1:]) + 1
        px = float(self.get_mpp_for_level(level)) ** 2
        return pl.DataFrame({"label": ks.astype(np.int64), "name": [self.label_name(k) for k in ks],
                             "pixels": count[ks], "area_um2": count[ks] * px,
                             "x0": lo[ks, 0], "y0": lo[ks, 1], "x1": hi[ks, 0], "y1": hi[ks, 1]},
                            schema_overrides={"name": pl.String})


def _values(b: np.ndarray) -> np.ndarray:
    """The values that occur in a uint8 block; fast for uniform blocks, which
    are most of a map."""
    if b.size == 0 or b.min() == b.max():
        return b.ravel()[:1]
    present = np.zeros(MAX_LABEL + 1, dtype=bool)
    present[b.ravel()] = True
    return np.flatnonzero(present)


def _size(r: PyramidalRaster, level: int) -> str:
    return f"{r.shape(level).width} x {r.shape(level).height}" if level < r.nlevels else "no such level"


def map_path(slide: str | Path | PathLike, name: str) -> Path:
    """Where the map ``name`` of a slide belongs: ``<slide>.<name>.map.zarr``
    beside ``<slide>.zarr``."""
    slide = Path(slide)
    if not name or "/" in name or "\\" in name:
        raise ValueError(f"not a map name: {name!r}")
    return slide.with_name(f"{slide.name.removesuffix('.zarr')}.{name}{MAP_SUFFIX}")


def find_maps(slide: str | Path | PathLike) -> dict[str, Path]:
    """The maps beside a slide: name -> path."""
    slide = Path(slide)
    prefix = slide.name.removesuffix(".zarr") + "."
    return {p.name[len(prefix):-len(MAP_SUFFIX)]: p for p in sorted(slide.parent.iterdir())
            if p.name.startswith(prefix) and p.name.endswith(MAP_SUFFIX)
            and len(p.name) > len(prefix) + len(MAP_SUFFIX)}


# ---- writing -----------------------------------------------------------------

def write_label_map(path: str | Path | PathLike,
                    data: np.ndarray | Callable[[int, int, int, int], np.ndarray],
                    like: PyramidalRaster,
                    *,
                    labels: LabelTable | None = None,
                    source: Mapping[str, Any] | None = None,
                    chunk_size: int = 512,
                    shard_factor: int = 8,
                    overwrite: bool = False) -> LabelMap:
    """Write a map for the slide ``like``, with the same levels.

    Lower levels take every n-th pixel; labels are never averaged. Blocks that
    are all background are not stored.

    Args:
        path: destination; see :func:`map_path` for the usual name.
        data: the level-0 labels, or a function ``data(x, y, w, h)`` returning
            the (h, w) labels of a block (for maps too large for memory).
        like: the slide; gives shape, levels and resolution.
        labels: the label table, ``{1: "tumor"}`` or ``{1: {"name": "tumor",
            "color": "#d62728"}}``. Labels in the data but not in the table
            are added to it with default names.
        source: where the map comes from (JSON-serializable), kept in the
            attributes.
        overwrite: replace an existing *label map*. Any other store at
            ``path`` is never replaced.
    """
    path = Path(path)
    table = _label_table(labels or {})
    w, h = like.shape(0).width, like.shape(0).height
    if callable(data):
        read = data
    else:
        data = np.asarray(data)
        if data.shape != (h, w):
            raise ValueError(f"the labels are {data.shape[1::-1]}, the image is {(w, h)} (width, height)")
        if data.dtype != np.uint8:
            if data.dtype.kind not in "bui" or (data.size and (data.min() < 0 or data.max() > MAX_LABEL)):
                raise ValueError(f"labels must be integers in 0..{MAX_LABEL}")
        array = data
        read = lambda x, y, bw, bh: array[y:y + bh, x:x + bw].astype(np.uint8)
    if path.exists():
        if not overwrite:
            raise FileExistsError(path)
        if not _is_label_map(path):
            raise ValueError(f"{path} exists and is not a label map: not replacing it")

    path.parent.mkdir(parents=True, exist_ok=True)
    # written beside the destination and moved there when complete: a failure
    # leaves an existing map as it was, and ``data`` may read from that map
    partial = path.with_name(f".{path.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)
    try:
        root = zarr.create_group(str(partial))
        seen = np.zeros(MAX_LABEL + 1, dtype=bool)
        above = None
        for lv in range(like.nlevels):
            lw, lh = like.shape(lv).width, like.shape(lv).height
            arr = create_level_array(root, lv, (lh, lw), np.uint8, chunk_size=chunk_size,
                                     shard_factor=shard_factor, fill_value=0)
            sy, sx = arr.shards
            for y in range(0, lh, sy):
                for x in range(0, lw, sx):
                    bw, bh = min(sx, lw - x), min(sy, lh - y)
                    if above is None:
                        b = np.asarray(read(x, y, bw, bh))
                        if b.shape != (bh, bw) or b.dtype != np.uint8:
                            raise ValueError(f"data({x}, {y}, {bw}, {bh}) returned {b.dtype} {b.shape}")
                        seen[_values(b)] = True
                    else:
                        b = _every_nth(above, x, y, bw, bh, lw, lh)
                    if b.any():
                        arr[y:y + bh, x:x + bw] = b
            above = arr

        for k in np.flatnonzero(seen[1:]) + 1:
            if int(k) not in table:
                table[int(k)] = {"name": _free_name(f"label {k}", table), "color": default_color(int(k))}
        base = like.level_info(0) if isinstance(like, ZarrRaster) else {}
        mpp = like.native_resolution
        write_pyramid_attrs(root, like.nlevels, mpp_x=base.get("mpp_x", mpp), mpp_y=base.get("mpp_y", mpp),
                            objective_power=like.native_magnification, mag_step=_mag_step(like),
                            channel_names=["label"], ndim=2)
        root.attrs["label_map"] = {"version": LABEL_MAP_VERSION,
                                   "labels": {str(k): table[k] for k in sorted(table)},
                                   "source": dict(source or {})}
        if path.exists():
            shutil.rmtree(path)
        partial.rename(path)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return LabelMap(path)


def _mag_step(r: PyramidalRaster) -> float:
    return float(r.between_level_scaling_factor(1, 0))


def _every_nth(above: zarr.Array, x: int, y: int, w: int, h: int, lw: int, lh: int) -> np.ndarray:
    """Block of a level, taken from the level above without interpolation."""
    ah, aw = above.shape[:2]
    fx, fy = max(1, round(aw / lw)), max(1, round(ah / lh))
    if abs(aw - fx * lw) <= fx and abs(ah - fy * lh) <= fy:      # integer step, up to rounding
        cols, rows = np.arange(x, x + w) * fx, np.arange(y, y + h) * fy
    else:
        cols = np.arange(x, x + w) * aw // lw
        rows = np.arange(y, y + h) * ah // lh
    cols, rows = np.minimum(cols, aw - 1), np.minimum(rows, ah - 1)
    b = above[int(rows[0]):int(rows[-1]) + 1, int(cols[0]):int(cols[-1]) + 1]
    return b[np.ix_(rows - rows[0], cols - cols[0])]


def _free_name(name: str, table: Mapping[int, Mapping[str, str]]) -> str:
    taken = {v["name"] for v in table.values()}
    while name in taken:
        name += "'"
    return name


def _is_label_map(path: Path) -> bool:
    try:
        return "label_map" in zarr.open_group(str(path), mode="r").attrs
    except (OSError, ValueError, KeyError):
        return False


def set_label_table(path: str | Path | PathLike, labels: LabelTable) -> None:
    """Rename or recolor labels of an existing map, in place; labels that are
    not given keep their entry. The pixels are not touched."""
    if not _is_label_map(Path(path)):
        raise ValueError(f"{path} is not a label map")
    root = zarr.open_group(str(path), mode="r+")
    record = dict(root.attrs["label_map"])
    table = {int(k): dict(v) for k, v in record.get("labels", {}).items()}
    for k, v in labels.items():
        table.setdefault(int(k), {}).update({"name": v} if isinstance(v, str) else v)
    record["labels"] = {str(k): v for k, v in _label_table(table).items()}
    root.attrs["label_map"] = record


# ---- pixels ------------------------------------------------------------------

class Region(NamedTuple):
    """Pixels of an image under some labels (:func:`read_region`)."""
    pixels: np.ndarray     # (h, w[, c]); background where the mask is False
    mask: np.ndarray       # (h, w) bool
    x0: int                # position of the crop, in pixels of ``level``
    y0: int
    level: int


def read_region(raster: PyramidalRaster, lmap: LabelMap, labels: Labels, *,
                level: int = 0,
                bbox: tuple[int, int, int, int] | None = None,
                border: int = 0,
                background: int | float = 0) -> Region:
    """The part of an image that lies under one or more labels.

    Args:
        labels: label numbers and/or names.
        level: pyramid level to read (of both; their shapes must agree).
        bbox: (x0, y0, width, height) at ``level``; default: the smallest box
            that holds all pixels of the labels. That box can be most of the
            slide: choose ``level`` accordingly.
        border: extra pixels around the default box.
        background: value of the pixels outside the labels.
    """
    lmap.check_aligned(raster, level)
    ks = lmap.resolve(labels)
    w, h = lmap.shape(level).width, lmap.shape(level).height
    if bbox is None:
        lo, hi = [w, h], [0, 0]
        for x, y, b in lmap.blocks(level):
            m = np.isin(b, ks)
            rows, cols = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
            if rows.size:
                lo = [min(lo[0], x + int(cols[0])), min(lo[1], y + int(rows[0]))]
                hi = [max(hi[0], x + int(cols[-1]) + 1), max(hi[1], y + int(rows[-1]) + 1)]
        if hi[0] == 0:
            raise ValueError(f"no pixel with label {', '.join(map(str, ks))} at level {level}")
        x0, y0 = max(0, lo[0] - border), max(0, lo[1] - border)
        bw, bh = min(w, hi[0] + border) - x0, min(h, hi[1] + border) - y0
    else:
        x0, y0, bw, bh = (int(v) for v in bbox)
    mask = np.isin(lmap.get_region_px(x0, y0, bw, bh, level), ks)
    pixels = np.array(raster.get_region_px(x0, y0, bw, bh, level))
    pixels[~mask] = background
    return Region(pixels, mask, x0, y0, level)


def set_region(image: np.ndarray, label_image: np.ndarray, labels: int | Sequence[int],
               value: Any, *, inplace: bool = False) -> np.ndarray:
    """``image[label_image == label] = value``, with checks.

    Args:
        image: (h, w[, c]) array.
        label_image: (h, w) labels of the same pixels.
        labels: one or more label numbers (0: the background).
        value: a number, or one number per channel; must fit the image's type.
        inplace: change ``image`` itself instead of a copy.
    """
    if label_image.ndim != 2 or image.shape[:2] != label_image.shape:
        raise ValueError(f"image {image.shape} and labels {label_image.shape} do not match")
    v = _pixel_value(value, image.dtype, image.shape[2] if image.ndim == 3 else 1)
    out = image if inplace else image.copy()
    out[np.isin(label_image, labels)] = v if image.ndim == 3 else v[0]
    return out


def _pixel_value(value: Any, dtype: np.dtype, nchannels: int) -> np.ndarray:
    v = np.atleast_1d(np.asarray(value))
    if v.ndim != 1 or v.size not in (1, nchannels):
        raise ValueError(f"value {value!r}: expected one number or {nchannels}")
    out = v.astype(dtype)
    if not np.array_equal(out, v) and np.issubdtype(dtype, np.integer):
        raise ValueError(f"value {value!r} does not fit {dtype}")
    return np.broadcast_to(out, nchannels)


def set_region_zarr(raster: ZarrRaster, lmap: LabelMap, values: Mapping[int | str, Any],
                    path: str | Path | PathLike) -> ZarrRaster:
    """A copy of a whole slide with the pixels of some labels set to new
    values, block by block. The slide itself is not changed.

    Lower levels are recomputed (box average) where the level above changed
    and copied elsewhere.

    Args:
        values: label (number or name) -> value, as in :func:`set_region`.
        path: destination, must not exist.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    lmap.check_aligned(raster)
    step = round(_mag_step(raster))
    if raster.nlevels > 1 and abs(step - _mag_step(raster)) > 1e-6:
        raise ValueError("only integer steps between levels are supported")
    dtype = raster.storage["0"].dtype
    todo = [(int(k), _pixel_value(v, dtype, raster.nchannels))
            for key, v in values.items() for k in lmap.resolve(key)]

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        root = zarr.create_group(str(path))
        old_above = new_above = None
        for lv in range(raster.nlevels):
            old = raster.storage[str(lv)]
            cy, cx = old.chunks[:2]
            sy, sx = (old.shards or old.chunks)[:2]
            new = root.create_array(name=str(lv), shape=old.shape, dtype=old.dtype, chunks=old.chunks,
                                    shards=old.shards, compressors=old.compressors, fill_value=old.fill_value)
            h, w = old.shape[:2]
            for y in range(0, h, sy):
                for x in range(0, w, sx):
                    bh, bw = min(sy, h - y), min(sx, w - x)
                    b = np.array(old[y:y + bh, x:x + bw])
                    if lv == 0:
                        lab = lmap.get_region_px(x, y, bw, bh)
                        for k, v in todo:
                            m = lab == k
                            if m.any():
                                b[m] = v if b.ndim == 3 else v[0]
                    else:
                        win = (slice(step * y, step * (y + bh)), slice(step * x, step * (x + bw)))
                        was, now = old_above[win], new_above[win]
                        diff = was != now
                        diff = diff.any(axis=2) if diff.ndim == 3 else diff
                        if diff.any():
                            th, tw = now.shape[0] // step, now.shape[1] // step
                            hit = (diff[:th * step, :tw * step].reshape(th, step, tw, step).any(axis=(1, 3)))
                            b[:th, :tw][hit] = box_downsample(now, step)[hit]
                    new[y:y + bh, x:x + bw] = b
            new.attrs.update(dict(old.attrs))
            old_above, new_above = old, new
        root.attrs.update(raster.info)
        root.attrs["set_region"] = {"map": lmap.path.name,
                                    "values": {str(k): v.tolist() for k, v in todo}}
    except BaseException:
        shutil.rmtree(path, ignore_errors=True)
        raise
    return ZarrRaster(path)


# ---- map -> polygons ---------------------------------------------------------

def _iter_polygons(source: LabelMap | np.ndarray, labels: Labels | None, level: int, min_area: float,
                   hole_area: float, tolerance: float, block: int
                   ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if isinstance(source, LabelMap):
        w, h = source.shape(level).width, source.shape(level).height
        scale = float(source.between_level_scaling_factor(level, 0))
        ks = None if labels is None else source.resolve(labels)
        get = lambda x, y, bw, bh: source.get_region_px(x, y, bw, bh, level)
    else:
        if source.ndim != 2 or source.dtype != np.uint8 or level != 0:
            raise ValueError("expected a (h, w) uint8 array and level 0")
        h, w = source.shape
        scale = 1.0
        ks = None if labels is None else np.atleast_1d(np.asarray(labels))
        get = lambda x, y, bw, bh: source[y:y + bh, x:x + bw]
    keep = np.arange(MAX_LABEL + 1, dtype=np.uint8)
    if ks is not None:
        keep[~np.isin(keep, ks)] = 0
    read = get if ks is None else (lambda x, y, bw, bh: keep[get(x, y, bw, bh)])
    for geoms, labs in trace_blocks(read, w, h, block=block, min_area=min_area / scale ** 2,
                                    hole_area=hole_area / scale ** 2):
        if scale != 1.0:
            geoms = shapely.transform(geoms, lambda xy: xy * scale)
        if tolerance > 0:
            geoms = shapely.simplify(geoms, tolerance, preserve_topology=True)
        yield geoms, labs


def trace_polygons(source: LabelMap | np.ndarray, labels: Labels | None = None, *,
                   level: int = 0,
                   min_area: float = 0.0,
                   hole_area: float = 0.0,
                   tolerance: float = 0.0,
                   block: int = 4096) -> gpd.GeoDataFrame:
    """The regions of a map as polygons: one per 4-connected region of equal
    label, holes included, following the pixel edges exactly.

    Args:
        source: a map, or a (h, w) uint8 array.
        labels: only these labels (default: all but 0).
        level: trace this level (faster, coarser).
        min_area: drop smaller regions.
        hole_area: fill smaller holes.
        tolerance: simplify the outlines by up to this much (Douglas-Peucker);
            0 keeps them exact. Simplified neighbours may overlap or part.
        block: block edge in pixels, a compromise of speed and memory.

    Returns:
        columns ``label`` and ``geometry``. Coordinates, areas and tolerance
        are in level-0 pixels (squared), whatever the ``level``.
    """
    parts = list(_iter_polygons(source, labels, level, min_area, hole_area, tolerance, block))
    geoms = np.concatenate([g for g, _ in parts]) if parts else np.empty(0, dtype=object)
    labs = np.concatenate([k for _, k in parts]) if parts else np.empty(0, dtype=np.uint8)
    return gpd.GeoDataFrame({"label": labs.astype(np.int64)}, geometry=gpd.GeoSeries(geoms))


def _table_key(layer: str) -> str:
    return f"label_table:{layer}"


def map_to_layer(lmap: LabelMap, store: AnnotationStore, layer: str = "regions", *,
                 labels: Labels | None = None,
                 level: int = 0,
                 min_area: float = 0.0,
                 hole_area: float = 0.0,
                 tolerance: float = 0.0,
                 block: int = 4096) -> dict[str, int]:
    """Add a map to an annotation store as a new layer: a group per label,
    named as in the label table, and a polygon per connected region.

    The label numbers and colors are kept in the store's metadata, so that
    :func:`layer_to_map` gives back the same labels; without ``min_area``,
    ``hole_area`` and ``tolerance`` (see :func:`trace_polygons`) and from level
    0 it gives back the same pixels.

    A store that has no image size or resolution yet takes the map's.

    Returns:
        group name -> number of polygons.
    """
    if layer in store.get_layer_names():
        raise ValueError(f"the store has a layer {layer!r} already")
    shape = store.image_shape
    if shape is not None and shape != lmap.shape(0):
        raise ValueError(f"the store is for an image of {shape.width} x {shape.height}, "
                         f"the map has {_size(lmap, 0)}")
    wanted = None if labels is None else set(lmap.resolve(labels).tolist())
    table = {k: v for k, v in lmap.labels.items() if wanted is None or k in wanted}
    counts: dict[str, int] = {}
    with store.batch():
        if shape is None:
            store.image_shape = lmap.shape(0)
        if store.mpp is None:
            store.mpp = lmap.native_resolution
        store.add_layer(layer)
        for v in table.values():
            store.add_group(v["name"], layer=layer)
            counts[v["name"]] = 0
        for geoms, labs in _iter_polygons(lmap, labels, level, min_area, hole_area, tolerance, block):
            for k in np.unique(labs).tolist():
                if k not in table:
                    table[k] = {"name": _free_name(lmap.label_name(k), table), "color": lmap.label_color(k)}
                name = table[k]["name"]
                g = geoms[labs == k]
                store.add_objects(gpd.GeoSeries(g), layer=layer, group=name)
                counts[name] = counts.get(name, 0) + g.size
        store.set_meta({_table_key(layer): json.dumps({str(k): table[k] for k in sorted(table)})})
    return counts


# ---- polygons -> map ---------------------------------------------------------

class LayerMap(NamedTuple):
    """Result of :func:`layer_to_map`."""
    map: LabelMap
    labels: dict[str, int]     # group name -> label
    overlap_px: int            # pixels claimed by more than one group
    skipped: dict[str, int]    # points and lines left out, by type


def layer_to_map(store: AnnotationStore, layer: str, like: PyramidalRaster,
                 path: str | Path | PathLike, *,
                 labels: Mapping[str, int] | Sequence[str] | None = None,
                 point_radius: float = 0.0,
                 line_width: float = 0.0,
                 overwrite: bool = False) -> LayerMap:
    """Draw a layer into a new map of the slide ``like``: each group becomes a
    label. A pixel belongs to an object if its center lies inside.

    Args:
        labels: which groups to draw and as what: group name -> label, or the
            group names in order (labels 1, 2, ...). Where groups overlap, the
            later one in this order wins. Default: all groups, with the
            labels they had if the layer came from a map, else numbered in
            the order of the store.
        point_radius: draw points as disks of this radius (pixels); 0 leaves
            them out.
        line_width: draw lines this wide (pixels); 0 leaves them out.
        overwrite: replace an existing label map at ``path``.

    What a map cannot hold is lost: objects of one group that touch become one
    region, and object names and scalar data are dropped.
    """
    lid = store.get_layer_id(layer)
    gids = {r["name"]: r["group_id"] for r in store.get_groups(lid).iter_rows(named=True)}
    raw = store.meta.get(_table_key(layer))
    known = {v["name"]: (int(k), v["color"]) for k, v in json.loads(raw).items()} if raw else {}
    if labels is None:
        assign = {g: known[g][0] for g in gids if g in known}
        free = (k for k in range(1, len(gids) + MAX_LABEL + 1) if k not in set(assign.values()))
        assign = {g: assign[g] if g in assign else next(free) for g in gids}
    elif isinstance(labels, Mapping):
        assign = {str(g): int(k) for g, k in labels.items()}
    else:
        if isinstance(labels, str):
            raise TypeError("labels: a mapping or a sequence of group names")
        assign = {str(g): i for i, g in enumerate(labels, start=1)}
    missing = [g for g in assign if g not in gids]
    if missing:
        raise ValueError(f"no group {', '.join(missing)} in layer {layer!r}. Available: {', '.join(gids)}")
    if not assign:
        raise ValueError(f"layer {layer!r} has no groups")
    if max(assign.values()) > MAX_LABEL or min(assign.values()) < 1:
        raise ValueError(f"{len(assign)} groups need labels within 1..{MAX_LABEL}; choose groups with labels=")
    if len(set(assign.values())) != len(assign):
        raise ValueError("groups cannot share a label")
    shape = store.image_shape
    if shape is not None and shape != like.shape(0):
        raise ValueError(f"the store is for an image of {shape.width} x {shape.height}, "
                         f"the slide has {_size(like, 0)}")

    # ids per type left out, over all blocks (an object can be in several)
    skipped: dict[str, set[int]] = {}
    overlap = 0
    reach = max(point_radius, line_width / 2, 0.0)

    def areas(gdf: gpd.GeoDataFrame) -> np.ndarray:
        geoms, types = gdf.geometry.to_numpy().copy(), gdf["type"].astype(str).to_numpy()
        for kinds, r in ((("POINT", "POINTSET"), point_radius), (("POLYLINE",), line_width / 2)):
            m = np.isin(types, kinds)
            if r > 0:
                geoms[m] = shapely.buffer(geoms[m], r)
            else:
                for t in np.unique(types[m]):
                    skipped.setdefault(t, set()).update(gdf.index[types == t].tolist())
        return geoms

    # objects larger than a block would be decoded again for each block they
    # reach: their edges are prepared once
    bb = store.get_bboxes(lid)
    large = bb.filter((pl.col("max_x") - pl.col("min_x") > _LARGE)
                      | (pl.col("max_y") - pl.col("min_y") > _LARGE))["object_id"].to_numpy()
    large_edges = {}
    if large.size:
        for group in assign:
            ids = np.intersect1d(store.get_object_ids_in_group(gids[group]), large)
            if ids.size:
                large_edges[group] = polygon_edges(areas(store.get_objects(ids)))

    def draw(x: int, y: int, w: int, h: int) -> np.ndarray:
        nonlocal overlap
        out = np.zeros(w * h, dtype=np.uint8)
        twice = np.zeros(0, dtype=np.int64)
        roi = (x - reach, y - reach, x + w + reach, y + h + reach)
        for group, k in assign.items():
            hits = []
            if group in large_edges:
                hits.append(fill_edges(large_edges[group], x, y, w, h))
                ids = store.get_object_ids_in_roi(lid, roi, [gids[group]])
                small = store.get_objects(ids[~np.isin(ids, large)])
            else:
                small = store.get_objects_in_roi(lid, roi, [gids[group]])
            if not small.empty:
                hits.append(fill_edges(polygon_edges(areas(small)), x, y, w, h))
            for at in hits:
                other = at[(out[at] != 0) & (out[at] != k)]
                if other.size:
                    twice = np.union1d(twice, other)
                out[at] = k
        overlap += twice.size
        return out.reshape(h, w)

    table = {k: {"name": g, **({"color": known[g][1]} if g in known else {})} for g, k in assign.items()}
    made = write_label_map(path, draw, like, labels=table, overwrite=overwrite,
                           source={"type": "annotation layer", "layer": layer,
                                   "store": store.path.name if store.path else ":memory:"})
    if skipped:                    # objects outside the slide are not counted
        skipped = {t: ids for t, ids in skipped.items() if ids}
    return LayerMap(made, assign, overlap, {t: len(ids) for t, ids in sorted(skipped.items())})
##
