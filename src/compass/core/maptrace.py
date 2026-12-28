# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Exact conversion between label arrays and polygons (numpy + shapely only).

Coordinates follow the pixel *edges*: pixel ``i`` spans ``[i, i + 1]`` and has
its center at ``i + 0.5``. Tracing returns one polygon per 4-connected region
of equal label; burning those polygons gives back the same pixels.

Tracing works on the corners of the regions. Whether a pixel-grid node is a
corner, and of which label, depends on the 2 x 2 pixels around it only, so
corners are found block by block; each is then joined to the next one along
its grid line, whichever block that is in. Regions that lie inside one block
are finished (and released) with the block, so memory is bounded by the block
size plus the regions that cross block borders.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np
import shapely

# directions of travel along a region's boundary, the region on the right-hand
# side (y pointing down)
_E, _S, _W, _N = 0, 1, 2, 3

# per quadrant of a node (NW, NE, SW, SE): horizontal neighbour, vertical
# neighbour, diagonal; then (arrive, leave) if only that quadrant belongs to
# the region, and if all but that quadrant do
_QUADRANTS = (
    (1, 2, 3, (_S, _W), (_E, _N)),
    (0, 3, 2, (_W, _N), (_S, _E)),
    (3, 0, 1, (_E, _S), (_N, _W)),
    (2, 1, 0, (_N, _E), (_W, _S)),
)


class _Corners(NamedTuple):
    x: np.ndarray        # grid node
    y: np.ndarray
    label: np.ndarray    # uint8
    arrive: np.ndarray   # direction of travel into the corner
    leave: np.ndarray    # ... and out of it

    def take(self, index: np.ndarray) -> "_Corners":
        return _Corners(*(a[index] for a in self))


def _join(parts: list[_Corners]) -> _Corners:
    return _Corners(*(np.concatenate(a) for a in zip(*parts)))


def _find_corners(win: np.ndarray, x0: int, y0: int) -> _Corners:
    """Corners at the inner nodes of ``win``; its first inner node is (x0, y0)."""
    nw, ne, sw, se = win[:-1, :-1], win[:-1, 1:], win[1:, :-1], win[1:, 1:]
    busy = np.flatnonzero(((nw != ne) | (nw != sw) | (nw != se)).ravel())
    ny, nx = np.divmod(busy, nw.shape[1])
    q = [a.ravel()[busy] for a in (nw, ne, sw, se)]
    parts = []
    for p, (h, v, g, only, missing) in enumerate(_QUADRANTS):
        convex = (q[p] > 0) & (q[h] != q[p]) & (q[v] != q[p])
        concave = (q[g] > 0) & (q[h] == q[g]) & (q[v] == q[g]) & (q[p] != q[g])
        for m, lab, (arrive, leave) in ((convex, q[p], only), (concave, q[g], missing)):
            n = int(m.sum())
            parts.append(_Corners((nx[m] + x0).astype(np.int32), (ny[m] + y0).astype(np.int32),
                                  lab[m], np.full(n, arrive, np.int8), np.full(n, leave, np.int8)))
    return _join(parts)


def _successors(c: _Corners) -> np.ndarray:
    """Index of the next corner along the boundary, for every corner. On one
    grid line the runs of a label in one direction do not overlap, so sorted
    run starts and sorted run ends correspond."""
    nxt = np.empty(c.x.size, dtype=np.int64)
    for d in range(4):
        keys = (c.x, c.y, c.label) if d in (_E, _W) else (c.y, c.x, c.label)
        start, end = np.flatnonzero(c.leave == d), np.flatnonzero(c.arrive == d)
        start = start[np.lexsort([k[start] for k in keys])]
        nxt[start] = end[np.lexsort([k[end] for k in keys])]
    return nxt


def _cycles(nxt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose a permutation into cycles by pointer doubling: (the corners,
    cycle after cycle in traversal order; the start of each cycle)."""
    me = np.arange(nxt.size)
    head, p = me.copy(), nxt
    while True:                      # head: smallest index in the cycle
        h = np.minimum(head, head[p])
        if np.array_equal(h, head):
            break
        head, p = h, p[p]
    last = (head == me)[nxt]         # the corner before the head ends the walk
    p, left = np.where(last, me, nxt), (~last).astype(np.int64)
    while True:                      # left: steps left to the end of the walk
        step = left[p]
        if not step.any():
            break
        left, p = left + step, p[p]
    order = np.lexsort((-left, head))
    h = head[order]
    return order, np.flatnonzero(np.r_[True, h[1:] != h[:-1]])


def _split_touching(x: np.ndarray, y: np.ndarray, order: np.ndarray, start: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Split rings that pass a node twice (regions touching themselves at a
    pixel corner) into rings that do not, as polygon validity requires."""
    count = np.diff(np.r_[start, order.size])
    ring = np.repeat(np.arange(start.size), count)
    node = y[order].astype(np.int64) << 32 | x[order].astype(np.int64)
    s = np.lexsort((node, ring))
    twice = (ring[s][1:] == ring[s][:-1]) & (node[s][1:] == node[s][:-1])
    bad = np.unique(ring[s][1:][twice])
    if bad.size == 0:
        return order, start
    pieces: list[list[int]] = []
    for r in bad:
        a, b = start[r], start[r] + count[r]
        walk: list[int] = []
        seen: dict[int, int] = {}
        nodes: list[int] = []
        for i, k in zip(order[a:b].tolist(), node[a:b].tolist()):
            at = seen.get(k)
            if at is not None:       # back at a node: what lies between is a ring
                pieces.append(walk[at:])
                for old in nodes[at:]:
                    del seen[old]
                del walk[at:], nodes[at:]
            seen[k] = len(walk)
            walk.append(i)
            nodes.append(k)
        pieces.append(walk)
    keep = ~np.isin(ring, bad)
    sizes = np.r_[np.delete(count, bad), [len(p) for p in pieces]].astype(np.int64)
    order = np.concatenate([order[keep], np.concatenate([np.asarray(p, np.int64) for p in pieces])])
    return order, np.r_[0, np.cumsum(sizes)[:-1]]


class _Traced(NamedTuple):
    polygons: np.ndarray   # after dropping holes and small polygons
    labels: np.ndarray
    corners: np.ndarray    # indices of all corners ...
    owner: np.ndarray      # ... and the region each belongs to
    kept: np.ndarray       # region of each returned polygon
    bounds: np.ndarray     # of all regions: x0, y0, x1, y1


def _assemble(c: _Corners, min_area: float, hole_area: float) -> _Traced:
    order, start = _split_touching(c.x, c.y, *_cycles(_successors(c)))
    n = start.size
    count = np.diff(np.r_[start, order.size])
    ring = np.repeat(np.arange(n), count)
    xy = np.column_stack([c.x[order], c.y[order]]).astype(np.float64)
    after = np.arange(1, order.size + 1)
    after[start + count - 1] = start
    area = np.bincount(ring, xy[:, 0] * xy[after, 1] - xy[after, 0] * xy[:, 1], n) / 2
    label = c.label[order[start]]

    shell, hole = np.flatnonzero(area > 0), np.flatnonzero(area < 0)
    closed = np.insert(xy, start + count, xy[start], axis=0)
    rings = shapely.linearrings(closed, indices=np.repeat(np.arange(n), count + 1))
    owner = np.empty(n, dtype=np.int64)
    owner[shell] = np.arange(shell.size)
    if hole.size:
        # a point of the region beside the hole's first edge
        a, b = xy[start[hole]], xy[after[start[hole]]]
        d = np.sign(b - a)
        pt = a + 0.5 * d + 0.5 * np.column_stack([-d[:, 1], d[:, 0]])
        for lab in np.unique(label[hole]):
            hs, ss = np.flatnonzero(label[hole] == lab), np.flatnonzero(label[shell] == lab)
            solid = shapely.polygons(rings[shell[ss]])
            shapely.prepare(solid)
            hi, si = shapely.STRtree(solid).query(shapely.points(pt[hs]))
            ok = shapely.contains_xy(solid[si], pt[hs[hi], 0], pt[hs[hi], 1])
            hi, si = hi[ok], si[ok]
            s = np.lexsort((area[shell[ss[si]]], hi))      # innermost shell first
            hi, si = hi[s], si[s]
            first = np.r_[True, hi[1:] != hi[:-1]]
            owner[hole[hs[hi[first]]]] = ss[si[first]]

    x0y0 = np.minimum.reduceat(xy, start, axis=0)[shell]
    x1y1 = np.maximum.reduceat(xy, start, axis=0)[shell]

    use = (area > 0) | (-area >= hole_area)
    total = np.bincount(owner[use], area[use], shell.size)
    big = total >= min_area
    use &= big[owner]
    rs = np.flatnonzero(use)
    rs = rs[np.lexsort((area[rs] < 0, owner[rs]))]         # shell, then its holes
    kept = np.flatnonzero(big)
    polygons = (shapely.polygons(rings[rs], indices=np.searchsorted(kept, owner[rs]))
                if rs.size else np.empty(0, dtype=object))
    return _Traced(polygons, label[shell][kept], order, owner[ring], kept,
                   np.hstack([x0y0, x1y1]))


def trace_blocks(read: Callable[[int, int, int, int], np.ndarray],
                 width: int, height: int, *,
                 block: int = 4096,
                 min_area: float = 0.0,
                 hole_area: float = 0.0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Trace a label raster that is read block by block.

    Args:
        read: ``read(x, y, w, h)`` returns the (h, w) uint8 labels there.
        width, height: size of the raster.
        block: block edge, in pixels.
        min_area: smallest polygon to return (pixels, after filling holes).
        hole_area: holes smaller than this (pixels) are filled.

    Yields:
        ``(polygons, labels)`` arrays: the regions finished with each block,
        and at the end those that cross block borders.
    """
    pending: list[_Corners] = []
    for y0 in range(0, height, block):
        y1 = min(y0 + block, height)
        for x0 in range(0, width, block):
            x1 = min(x0 + block, width)
            # the pixels of the block, one more on the left and above, and an
            # empty border where the raster ends
            left, top = int(x0 > 0), int(y0 > 0)
            win = np.zeros((y1 - y0 + 1 + (y1 == height), x1 - x0 + 1 + (x1 == width)), np.uint8)
            data = read(x0 - left, y0 - top, x1 - x0 + left, y1 - y0 + top)
            win[1 - top:1 - top + data.shape[0], 1 - left:1 - left + data.shape[1]] = data
            if not win.any():
                continue
            if x0 == 0 and y0 == 0 and x1 == width and y1 == height:
                c = _find_corners(win, 0, 0)
                t = _assemble(c, min_area, hole_area)
                if t.labels.size:
                    yield t.polygons, t.labels
                return

            alone = np.pad(win[1:1 + y1 - y0, 1:1 + x1 - x0], 1)
            c = _find_corners(win, x0, y0)
            if alone.any():
                ca = _find_corners(alone, x0, y0)
                t = _assemble(ca, min_area, hole_area)
                b = t.bounds
                done = (((b[:, 0] > x0) | (x0 == 0)) & ((b[:, 1] > y0) | (y0 == 0))
                        & ((b[:, 2] < x1) | (x1 == width)) & ((b[:, 3] < y1) | (y1 == height)))
                out = done[t.kept]
                if out.any():
                    yield t.polygons[out], t.labels[out]
                finished = ca.take(t.corners[done[t.owner]])
                c = c.take(~np.isin(_key(c, x0, y0, x1), _key(finished, x0, y0, x1)))
            if c.x.size:
                pending.append(c)
    if pending:
        t = _assemble(_join(pending), min_area, hole_area)
        if t.labels.size:
            yield t.polygons, t.labels


def _key(c: _Corners, x0: int, y0: int, x1: int) -> np.ndarray:
    """One integer per corner; at a node, a label leaves in a direction once."""
    node = (c.y.astype(np.int64) - y0) * (x1 - x0 + 1) + (c.x - x0)
    return (node << 10) | (c.label.astype(np.int64) << 2) | c.leave


class Edges(NamedTuple):
    """The non-horizontal edges of polygons (:func:`polygon_edges`)."""
    lo: np.ndarray      # (n, 2) upper end point
    hi: np.ndarray      # (n, 2) lower end point
    turn: np.ndarray    # +1 going down, -1 going up


def polygon_edges(polygons: np.ndarray) -> Edges:
    """Edges of an array of (multi)polygons, for :func:`fill_edges`."""
    parts = shapely.get_parts(polygons)
    parts = parts[(shapely.get_type_id(parts) == 3) & ~shapely.is_empty(parts)]
    if parts.size == 0:
        return Edges(np.empty((0, 2)), np.empty((0, 2)), np.empty(0, dtype=np.int64))
    # shells one way round, holes the other: a point is inside where the
    # crossings to its left do not cancel out
    rings = shapely.get_rings(shapely.orient_polygons(parts))
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    edge = (ring[:-1] == ring[1:]) & (xy[:-1, 1] != xy[1:, 1])
    a, b = xy[:-1][edge], xy[1:][edge]
    turn = np.sign(b[:, 1] - a[:, 1]).astype(np.int64)
    down = (turn > 0)[:, None]
    return Edges(np.where(down, a, b), np.where(down, b, a), turn)


def fill_edges(edges: Edges, x0: int, y0: int, width: int, height: int) -> np.ndarray:
    """Flat indices (row * width + column) of the pixels of a window whose
    center lies inside any of the polygons the edges belong to. Overlaps are
    fine; centers exactly on a shared edge go to one side only."""
    lo, hi, turn = edges
    r0 = np.clip(np.ceil(lo[:, 1] - 0.5) - y0, 0, height).astype(np.int64)
    r1 = np.clip(np.ceil(hi[:, 1] - 0.5) - y0, 0, height).astype(np.int64)
    m = r1 > r0
    r0, n, lo, hi, turn = r0[m], (r1 - r0)[m], lo[m], hi[m], turn[m]
    if n.size == 0:
        return np.empty(0, dtype=np.int64)

    # one crossing per edge and row
    e = np.repeat(np.arange(n.size), n)
    row = np.arange(e.size) - np.repeat(np.cumsum(n) - n, n) + r0[e]
    slope = (hi[:, 0] - lo[:, 0]) / (hi[:, 1] - lo[:, 1])
    cx = lo[e, 0] + (row + y0 + 0.5 - lo[e, 1]) * slope[e]
    col = np.clip(np.ceil(cx - 0.5) - x0, 0, width).astype(np.int64)
    at = row * (width + 1) + col
    s = np.argsort(at, kind="stable")
    at, wind = at[s], np.cumsum(turn[e][s])
    inside = wind[:-1] != 0            # winding returns to 0 at every row's end
    begin, size = at[:-1][inside], np.diff(at)[inside]
    begin = begin - begin // (width + 1)
    ends = np.cumsum(size)
    if ends.size == 0:
        return np.empty(0, dtype=np.int64)
    return np.repeat(begin - (ends - size), size) + np.arange(ends[-1])


def fill_runs(polygons: np.ndarray, x0: int, y0: int, width: int, height: int) -> np.ndarray:
    """:func:`fill_edges` of an array of (multi)polygons; ``x0, y0, width,
    height`` is the window, in the polygons' coordinates."""
    return fill_edges(polygon_edges(polygons), x0, y0, width, height)
##
