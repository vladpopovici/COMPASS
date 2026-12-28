# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""The ``compass-map`` command: object maps of slides.

    compass-map info S-001.regions.map.zarr                       labels, areas, boxes
    compass-map import seg.png --slide S-001.zarr --name regions  -> S-001.regions.map.zarr
    compass-map export S-001.regions.map.zarr seg.png --level 3   palette image
    compass-map to-layer S-001.regions.map.zarr S-001.ann.sqlite --layer regions
    compass-map from-layer S-001.ann.sqlite --layer regions --slide S-001.zarr --name regions
    compass-map paint S-001.zarr S-001.regions.map.zarr --set artefact=255 --out S-001-clean.zarr

Slides are never changed: paint writes a new one. Existing files are replaced only with
--force, and only if they are maps or images; to-layer adds a layer to an existing store.

Exit status: 0 ok, 1 failed, 2 usage error.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import argparse
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from ..core import AnnotationStore, LabelMap, ZarrRaster, layer_to_map, map_path, map_to_layer, set_region_zarr
from .mapimage import image2map, map2image


def _pair(text: str) -> tuple[str, str]:
    key, eq, value = text.rpartition("=")
    if not eq or not key or not value:
        raise argparse.ArgumentTypeError(f"expected A=B, got {text!r}")
    return key, value


def _int_pair(text: str) -> tuple[int, int]:
    try:
        a, b = (int(v) for v in _pair(text))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected two numbers, A=B, got {text!r}") from None
    return a, b


def _label_text(text: str) -> tuple[int, str]:
    key, eq, value = text.partition("=")
    if not eq or not value or not key.strip().isdigit():
        raise argparse.ArgumentTypeError(f"expected LABEL=TEXT, got {text!r}")
    return int(key), value


def _pixel(text: str) -> tuple[str, list[int]]:
    key, value = _pair(text)
    try:
        return key, [int(v) for v in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected LABEL=V or LABEL=R,G,B, got {text!r}") from None


def _xy(text: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Y, got {text!r}") from None
    return x, y


def build_parser() -> argparse.ArgumentParser:
    raw = argparse.RawDescriptionHelpFormatter
    p = argparse.ArgumentParser(prog="compass-map", description=__doc__, formatter_class=raw, allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=text, description=text[:1].upper() + text[1:] + ".", allow_abbrev=False)

    def new_map(c: argparse.ArgumentParser) -> None:
        c.add_argument("--slide", type=Path, required=True, metavar="ZARR", help="the slide's pyramid")
        g = c.add_mutually_exclusive_group(required=True)
        g.add_argument("--name", help="write <slide>.NAME.map.zarr beside the slide")
        g.add_argument("--out", type=Path, metavar="ZARR", help="write here")
        c.add_argument("--force", action="store_true", help="replace an existing map")

    c = command("info", "show the labels of a map, their areas and bounding boxes")
    c.add_argument("map", type=Path)
    c.add_argument("--level", type=int, default=0, help="count at this level; lower resolution is faster (default: 0)")

    c = command("import", "convert a BMP or PNG label image to a map")
    c.add_argument("image", type=Path)
    new_map(c)
    c.add_argument("--label", dest="labels", type=_label_text, action="append", default=[], metavar="N=NAME",
                   help="name of a label (repeatable)")
    c.add_argument("--color", dest="colors", type=_label_text, action="append", default=[], metavar="N=#RRGGBB",
                   help="RGB images: the color of a label (repeatable; default: a label for every color)")
    c.add_argument("--background", default="#000000", metavar="#RRGGBB", help="RGB images: the background color")
    c.add_argument("--remap", type=_int_pair, action="append", default=[], metavar="VALUE=N",
                   help="greyscale and palette images: label for a value (repeatable)")
    c.add_argument("--space", choices=["auto", "pyramid", "source"], default="auto",
                   help="what the image shows, if its size leaves that open")
    c.add_argument("--downsample", type=float, metavar="F", help="level-0 pixels per image pixel, for other sizes")
    c.add_argument("--offset", type=_xy, default=(0.0, 0.0), metavar="X,Y",
                   help="with --downsample: the image's corner at level 0")

    c = command("export", "write a level of a map as a palette image (.png, .bmp)")
    c.add_argument("map", type=Path)
    c.add_argument("image", type=Path)
    c.add_argument("--level", type=int, default=0)
    c.add_argument("--force", action="store_true", help="replace an existing image")

    c = command("to-layer", "add a map to an annotation store as polygons, one group per label")
    c.add_argument("map", type=Path)
    c.add_argument("store", type=Path, help="the .ann.sqlite file; made if it does not exist")
    c.add_argument("--layer", default="regions", help="name of the new layer (default: %(default)s)")
    c.add_argument("--label", dest="labels", action="append", metavar="N|NAME", help="only this label (repeatable)")
    c.add_argument("--level", type=int, default=0, help="trace this level (default: 0, exact)")
    c.add_argument("--min-area", type=float, default=0.0, metavar="PX", help="drop smaller regions")
    c.add_argument("--hole-area", type=float, default=0.0, metavar="PX", help="fill smaller holes")
    c.add_argument("--tolerance", type=float, default=0.0, metavar="PX", help="simplify the outlines")

    c = command("from-layer", "draw an annotation layer into a map, one label per group")
    c.add_argument("store", type=Path)
    c.add_argument("--layer", required=True)
    new_map(c)
    c.add_argument("--group", dest="groups", action="append", metavar="NAME[=N]",
                   help="only this group, as label N (repeatable; later ones win where groups overlap)")
    c.add_argument("--point-radius", type=float, default=0.0, metavar="PX", help="draw points as disks")
    c.add_argument("--line-width", type=float, default=0.0, metavar="PX", help="draw lines this wide")

    c = command("paint", "copy a slide with the pixels of some labels set to a value")
    c.add_argument("slide", type=Path)
    c.add_argument("map", type=Path)
    c.add_argument("--set", dest="values", type=_pixel, action="append", required=True, metavar="LABEL=V|R,G,B",
                   help="label (number or name) and its new pixel value (repeatable)")
    c.add_argument("--out", type=Path, required=True, metavar="ZARR", help="the new slide; must not exist")
    return p


def _label(text: str) -> int | str:
    return int(text) if text.isdigit() else text


def _show(lmap: LabelMap, level: int = 0) -> None:
    s = lmap.shape(0)
    print(f"{lmap.path.name}: {s.width} x {s.height} px, {lmap.nlevels} levels, {lmap.native_resolution:g} um/px")
    stats = lmap.label_stats(level)
    rows = [(str(r["label"]), r["name"], lmap.label_color(r["label"]), f"{r['area_um2'] / 1e6:.4f}",
             f"{r['x0']},{r['y0']} {r['x1'] - r['x0']}x{r['y1'] - r['y0']}") for r in stats.iter_rows(named=True)]
    absent = sorted(set(lmap.labels) - set(stats["label"].to_list()))
    head = ("label", "name", "color", "mm2", "box" if level == 0 else f"box (level {level})")
    width = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
    for r in [head, *rows]:
        print("  " + "  ".join(v.ljust(w) for v, w in zip(r, width)).rstrip())
    if absent:
        print("  no pixels: " + ", ".join(f"{k} ({lmap.label_name(k)})" for k in absent))


def _groups(items: list[str] | None, store: AnnotationStore, layer: str) -> dict[str, int] | None:
    if not items:
        return None
    names = set(store.get_groups(store.get_layer_id(layer))["name"].to_list())
    out: dict[str, int] = {}
    for it in items:
        name, eq, k = it.rpartition("=")
        if it in names or not eq or not k.isdigit():
            out[it] = next(n for n in range(1, len(items) + 257) if n not in out.values())
        else:
            out[name] = int(k)
    return out


def _run(a: argparse.Namespace) -> None:
    if a.cmd == "info":
        _show(LabelMap(a.map), a.level)
    elif a.cmd == "import":
        res = image2map(a.image, a.out or map_path(a.slide, a.name), ZarrRaster(a.slide),
                        labels=dict(a.labels), colors=dict(a.colors) or None, background=a.background,
                        remap=dict(a.remap) or None, space=a.space, downsample=a.downsample, offset=a.offset,
                        overwrite=a.force)
        for w in res.report["warnings"]:
            print(f"warning: {w}", file=sys.stderr)
        print(f"placed as: {res.report['placement']}")
        _show(res.map)
    elif a.cmd == "export":
        print(map2image(LabelMap(a.map), a.image, level=a.level, overwrite=a.force))
    elif a.cmd == "to-layer":
        lmap = LabelMap(a.map)
        new = not a.store.exists()
        try:
            with AnnotationStore(str(a.store), mode="w" if new else "r+") as st:
                counts = map_to_layer(lmap, st, a.layer, labels=[_label(v) for v in a.labels] if a.labels else None,
                                      level=a.level, min_area=a.min_area, hole_area=a.hole_area,
                                      tolerance=a.tolerance)
        except BaseException:
            if new:
                a.store.unlink(missing_ok=True)
            raise
        for g, n in counts.items():
            print(f"{a.layer}/{g}: {n} polygon{'' if n == 1 else 's'}")
    elif a.cmd == "from-layer":
        with AnnotationStore(str(a.store)) as st:
            res = layer_to_map(st, a.layer, ZarrRaster(a.slide), a.out or map_path(a.slide, a.name),
                               labels=_groups(a.groups, st, a.layer), point_radius=a.point_radius,
                               line_width=a.line_width, overwrite=a.force)
        if res.overlap_px:
            print(f"warning: groups overlap on {res.overlap_px} pixels; the later group won", file=sys.stderr)
        for t, n in res.skipped.items():
            print(f"warning: {n} {t} object{'' if n == 1 else 's'} left out", file=sys.stderr)
        _show(res.map)
    elif a.cmd == "paint":
        values = {}
        for k, v in a.values:
            values[_label(k)] = v
        print(set_region_zarr(ZarrRaster(a.slide), LabelMap(a.map), values, a.out).path)


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        _run(a)
    except FileExistsError as e:
        print(f"error: {e} exists already", file=sys.stderr)
        return 1
    except (ValueError, KeyError, OSError, RuntimeError, sqlite3.Error) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
