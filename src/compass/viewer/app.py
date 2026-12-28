# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

"""Standalone viewer entry point:

    python -m compass.viewer slide.zarr

One Qt process, one ``QMainWindow``; the :class:`SlideCanvas` is the
central widget, and analytical panels will attach as dock widgets around
it (docs/architecture.md section 6). Logging is configured here, per
entry point — never at import time.
"""

import argparse
import html
import logging
import sys
import threading
from pathlib import Path

from ..core.storage import S3Location, as_location
from .state import DEFAULT_MAX_OBJECTS

#: tile reader threads; reads from a bucket mostly wait for the network
WORKERS_LOCAL, WORKERS_REMOTE = 2, 8

#: main-window shortcuts (the canvas' own keys live in navigation.CANVAS_KEYS)
APP_KEYS: list[tuple[str, str]] = [
    ("q, Ctrl+Q", "quit"),
    ("F11", "toggle fullscreen"),
    ("i", "show/hide the info bar and overview thumbnail"),
    ("a", "show/hide the annotations and their panel"),
    ("[, ]", "thinner / wider annotation outlines"),
    (", .", "fade / restore the image (opacity -/+ 10 %)"),
    ("p", "fill polygon annotations (translucent, in the outline colour)"),
    ("b", "light / dark background"),
    ("v", "show/hide the View panel (width, opacity, background)"),
    ("?, F1", "show this help"),
]


def format_value(values, channel_names=None, max_channels: int = 8) -> str:
    """Pixel value text: "RGB (r, g, b)" for RGB, else "name=v ..."."""
    fmt = lambda v: f"{v:.0f}" if float(v).is_integer() else f"{v:.4g}"
    names = list(channel_names or [])
    if len(values) == 3 and names in ([], ["R", "G", "B"]):
        return "RGB (" + ", ".join(fmt(v) for v in values) + ")"
    if len(names) != len(values):
        names = [f"ch{i}" for i in range(len(values))]
    items = [f"{n}={fmt(v)}" for n, v in zip(names, values)]
    if len(items) > max_channels:
        items = items[:max_channels] + ["…"]
    return " ".join(items)


def format_info(state, raster) -> str:
    """Info-bar text: level, zoom, resolution on screen, cursor, value."""
    scale = state.scale  # screen px per level-0 px
    mpp0 = raster.native_resolution
    parts = [f"level {state.current_level}",
             f"zoom {scale:.3g}x (≈{raster.native_magnification * scale:.3g}x objective)",
             f"{mpp0 / scale:.3g} µm/screen px"]
    if state.cursor is not None:
        x, y = state.cursor
        parts.append(f"cursor ({x:.0f}, {y:.0f}) px = ({x * mpp0:.1f}, {y * mpp0:.1f}) µm")
    if state.cursor_value is not None:
        parts.append(format_value(state.cursor_value,
                                  getattr(raster, "channel_names", None))
                     + f" @ level {state.cursor_value_level}")
    return "   |   ".join(parts)


def help_html() -> str:
    from .navigation import MOUSE_HELP, help_rows
    sections = [("Keyboard", [*help_rows(), *APP_KEYS]), ("Mouse", MOUSE_HELP)]
    body = ""
    for title, rows in sections:
        body += f"<tr><td colspan=2><br><u>{title}</u></td></tr>"
        body += "".join(f"<tr><td><b>{html.escape(k)}</b></td>"
                        f"<td>&nbsp;&nbsp;{html.escape(d)}</td></tr>" for k, d in rows)
    return f"<table>{body}</table>"


def prefetch_indexes(raster, stop: threading.Event) -> None:
    """Body of the prefetch thread. Only a speed-up: tiles read what they
    need themselves, and report their own errors."""
    try:
        n = raster.prefetch_indexes(stop)
        logging.getLogger(__name__).debug("%d shard indexes prefetched", n)
    except Exception:
        logging.getLogger(__name__).debug("prefetching shard indexes failed", exc_info=True)


def positive_int(text: str) -> int:
    """argparse type: an integer >= 1."""
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="compass.viewer",
        description="COMPASS whole-slide viewer")
    parser.add_argument("slide", type=as_location,
                        help="pyramidal Zarr store (see compass.connector.wsi2zarr): "
                             "a local path or s3://bucket/key")
    parser.add_argument("--tile-size", type=int, default=512,
                        help="tile edge in pixels (default: 512, "
                             "matching the ingestion chunk size)")
    parser.add_argument("--cache-mb", type=int, default=768,
                        help="decoded-tile RAM budget in MB (default: 768)")
    parser.add_argument("--workers", type=positive_int, default=None,
                        help=f"tile reader threads (default: {WORKERS_LOCAL}, "
                             f"or {WORKERS_REMOTE} for a slide on S3)")
    parser.add_argument("--annot", type=Path, action="append", default=[], metavar="FILE",
                        help="annotation store (.ann.sqlite) to draw over the slide; "
                             "repeat for several")
    parser.add_argument("--show-annot", action="store_true",
                        help="start with every annotation group shown "
                             "(default: none; tick them in the Annotations panel)")
    parser.add_argument("--colors", type=Path, metavar="TOML",
                        help="group colours: a [colors] table or [[group]] entries "
                             "with name and color (a vocabulary file works)")
    parser.add_argument("--annot-width", type=float, default=None, metavar="PX",
                        help="annotation outline width in screen pixels "
                             "(default: the saved setting, else 2)")
    parser.add_argument("--max-objects", type=positive_int, default=DEFAULT_MAX_OBJECTS,
                        metavar="N",
                        help="do not load annotation groups with more than N objects "
                             "(default: %(default)s); each group is loaded whole, so "
                             "a high limit costs memory and start-up time")
    parser.add_argument("--no-settings", action="store_true",
                        help="ignore and do not save the display settings "
                             "(annotation width, image opacity, background)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="log tile traffic to stderr")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="{asctime} {name} {levelname}: {message}", style="{")

    from vispy import app as vispy_app
    vispy_app.use_app("pyside6")

    from PySide6 import QtCore, QtGui, QtWidgets

    from ..core import ZarrRaster
    from .canvas import SlideCanvas

    qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])

    overlay = None
    if args.annot:
        from .overlay import load_overlay, read_colors
        missing = [str(p) for p in args.annot if not p.is_file()]
        if missing:
            parser.error(f"annotation store not found: {', '.join(missing)}")
        try:
            colors = read_colors(args.colors) if args.colors else None
            overlay = load_overlay(args.annot, colors, max_objects=args.max_objects)
        except (OSError, ValueError) as e:
            parser.error(str(e))
        for w in overlay.warnings:
            print(f"warning: {w}", file=sys.stderr)
        if not overlay.groups:
            print("warning: no annotation group to show", file=sys.stderr)
    elif args.colors or args.show_annot:
        parser.error("--colors and --show-annot need at least one --annot")

    try:
        raster = ZarrRaster(args.slide)
    except (OSError, ValueError, ImportError) as e:
        parser.error(str(e))
    stop_prefetch, prefetch = threading.Event(), None
    if isinstance(args.slide, S3Location):
        prefetch = threading.Thread(target=prefetch_indexes, args=(raster, stop_prefetch),
                                    name="index-prefetch", daemon=True)
        prefetch.start()
    workers = args.workers or (WORKERS_REMOTE if isinstance(args.slide, S3Location) else WORKERS_LOCAL)
    canvas = SlideCanvas(raster,
                         tile_size=args.tile_size,
                         cache_bytes=args.cache_mb * 2 ** 20,
                         max_workers=workers)

    win = QtWidgets.QMainWindow()
    win.setWindowTitle(f"COMPASS — {args.slide.name}")
    win.setCentralWidget(canvas.native)

    # display settings: command line > saved by the last session > defaults
    from .state import ANNOT_WIDTH_MAX, ANNOT_WIDTH_MIN
    from .view_panel import (ViewPanel, load_settings, nudge_opacity, nudge_width,
                             save_settings, toggle_background, toggle_fill)
    if not args.no_settings:
        load_settings(canvas.state)
    if args.annot_width is not None:
        if not ANNOT_WIDTH_MIN <= args.annot_width <= ANNOT_WIDTH_MAX:
            parser.error(f"--annot-width must be in [{ANNOT_WIDTH_MIN:g}, "
                         f"{ANNOT_WIDTH_MAX:g}]")
        canvas.state.annot_width = args.annot_width
    view_panel = ViewPanel(canvas.state, win)
    win.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, view_panel)

    # annotation overlay and its panel
    annot = panel = None
    if overlay is not None and overlay.groups:
        from .overlay_panel import AnnotationPanel
        from .overlay_visuals import AnnotationOverlay
        annot = AnnotationOverlay(canvas, overlay, line_width=canvas.state.annot_width,
                                  show=args.show_annot)
        panel = AnnotationPanel(overlay, canvas.state, win)
        win.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, panel)

    # info bar
    info = QtWidgets.QLabel()
    win.statusBar().addWidget(info, 1)

    def refresh_info(*_):
        if win.statusBar().isVisible():
            info.setText(format_info(canvas.state, raster))

    for sig in (canvas.state.events.viewport, canvas.state.events.current_level,
                canvas.state.events.cursor, canvas.state.events.cursor_value):
        sig.connect(refresh_info)

    # app-level shortcuts (window-wide, so they work whatever has focus)
    def add_action(keys, slot):
        act = QtGui.QAction(win)
        act.setShortcuts([QtGui.QKeySequence(k.strip()) for k in keys.split(",")])
        act.setShortcutContext(QtCore.Qt.ShortcutContext.WindowShortcut)
        act.triggered.connect(slot)
        win.addAction(act)

    def toggle_fullscreen():
        win.showNormal() if win.isFullScreen() else win.showFullScreen()

    def toggle_info():
        show = not win.statusBar().isVisible()
        win.statusBar().setVisible(show)
        canvas.overview_visible = show  # thumbnail follows the info bar
        refresh_info()

    def toggle_annotations():
        if annot is None:
            return
        show = not annot.visible
        annot.visible = show
        panel.setVisible(show)

    def toggle_view_panel():
        view_panel.setVisible(not view_panel.isVisible())

    def show_help():
        QtWidgets.QMessageBox.information(win, "COMPASS — keys", help_html())

    add_action("q, Ctrl+Q", win.close)
    add_action("F11", toggle_fullscreen)
    add_action("i", toggle_info)
    add_action("a", toggle_annotations)
    add_action("[", lambda: nudge_width(canvas.state, -1))
    add_action("]", lambda: nudge_width(canvas.state, +1))
    add_action(",", lambda: nudge_opacity(canvas.state, -1))
    add_action(".", lambda: nudge_opacity(canvas.state, +1))
    add_action("p", lambda: toggle_fill(canvas.state))
    add_action("b", lambda: toggle_background(canvas.state))
    add_action("v", toggle_view_panel)
    add_action("?, F1", show_help)

    win.resize(1280, 900)
    win.show()
    canvas.native.setFocus()
    refresh_info()

    rc = qapp.exec()
    if not args.no_settings:
        save_settings(canvas.state)
    if annot is not None:
        annot.close()
    stop_prefetch.set()
    if prefetch is not None:
        prefetch.join(timeout=5)
    canvas.close()  # stop tile reads before the interpreter shuts down
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
