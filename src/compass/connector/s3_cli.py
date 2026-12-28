# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""The ``compass-s3`` command: put Zarr stores in a bucket and check them.

    compass-s3 push slides/*.zarr s3://bucket/pyramids       copy stores, resumable
    compass-s3 ls s3://bucket/pyramids                       stores there, complete or not
    compass-s3 bench s3://bucket/pyramids/a.zarr             time to read random tiles
    compass-s3 bench slides/a.zarr                           the same from the local disk

The keys and the endpoint are described in ``compass.core.storage``.

``push`` writes the root ``zarr.json`` of a store last, after comparing all file
sizes. An interrupted copy therefore cannot be opened (its missing shards would
otherwise read as white); run the same command again to complete it.

Exit status: 0 ok, 1 some store failed, 2 usage error.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import argparse
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..core.storage import S3Location, as_location, s3_store
from ..core.zarr_raster import ZarrRaster

ROOT = "zarr.json"


def push_store(src: Path, dst: S3Location, *, workers: int = 8, force: bool = False) -> tuple[int, int]:
    """Copy one Zarr store into ``dst``. Files already there with the same
    size are kept. Returns (files copied, bytes copied); (0, 0) if ``dst``
    is already complete and ``force`` is off."""
    import obstore

    if not (src / ROOT).is_file():
        raise ValueError(f"{src} is not a Zarr store")
    remote = s3_store(dst)

    def listing() -> dict[str, int]:
        return {o["path"]: o["size"] for page in obstore.list(remote) for o in page}

    there = listing()
    if ROOT in there:
        if not force:
            return 0, 0
        obstore.delete(remote, ROOT)        # not openable while it is replaced
        there = {}
    files = {p.relative_to(src).as_posix(): p.stat().st_size
             for p in sorted(src.rglob("*")) if p.is_file()}
    todo = [k for k in files if k != ROOT and there.get(k) != files[k]]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda k: obstore.put(remote, k, src / k), todo))
    there = listing()
    bad = [k for k in files if k != ROOT and there.get(k) != files[k]]
    if bad:
        raise OSError(f"{dst}: {len(bad)} files missing or of another size, e.g. {bad[0]}")
    obstore.put(remote, ROOT, src / ROOT)
    return len(todo) + 1, sum(files[k] for k in todo) + files[ROOT]


def list_stores(where: S3Location) -> list[tuple[str, bool]]:
    """(name, complete) of the ``.zarr`` stores directly under a location."""
    import obstore

    remote = s3_store(where)
    names = sorted(p.rstrip("/").rsplit("/", 1)[-1]
                   for p in obstore.list_with_delimiter(remote)["common_prefixes"])
    names = [n for n in names if n.endswith(".zarr")]

    def complete(name: str) -> bool:
        try:
            obstore.head(remote, f"{name}/{ROOT}")
            return True
        except FileNotFoundError:
            return False

    with ThreadPoolExecutor(8) as pool:
        return list(zip(names, pool.map(complete, names)))


def bench(where: str, *, level: int = 0, tiles: int = 100, size: int = 512,
          workers: int = 8, seed: int = 0, prefetch: bool = False) -> dict[str, float]:
    """Read random aligned tiles of one level, as the viewer does. With
    ``prefetch``, after reading the shard indexes (counted in ``open_s``)."""
    t = time.perf_counter()
    r = ZarrRaster(where)
    if prefetch:
        r.prefetch_indexes()
    opened = time.perf_counter() - t
    w, h = r.widths[level], r.heights[level]
    rng = np.random.default_rng(seed)
    xy = [(int(rng.integers(0, -(-w // size))) * size, int(rng.integers(0, -(-h // size))) * size)
          for _ in range(tiles)]

    def read(p: tuple[int, int]) -> tuple[float, int]:
        t = time.perf_counter()
        a = r.get_region_px(*p, min(size, w - p[0]), min(size, h - p[1]), level)
        return time.perf_counter() - t, a.nbytes

    t = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(read, xy))
    wall = time.perf_counter() - t
    ms = 1000 * np.array([g[0] for g in got])
    return {"open_s": opened, "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "tiles_per_s": tiles / wall, "decoded_mb_per_s": sum(g[1] for g in got) / 1e6 / wall}


def _remote(text: str) -> S3Location:
    loc = as_location(text)
    if not isinstance(loc, S3Location):
        raise argparse.ArgumentTypeError(f"expected s3://bucket/key, got {text}")
    return loc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="compass-s3", description=__doc__.split("\n\n")[0],
                                epilog="Run with --help after a command for its options.")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("push", help="copy Zarr stores into a folder of a bucket")
    q.add_argument("stores", nargs="+", type=Path)
    q.add_argument("to", type=_remote, help="s3://bucket/folder; each store keeps its name")
    q.add_argument("--workers", type=int, default=8, help="files copied at once (default: 8)")
    q.add_argument("--force", action="store_true", help="replace stores that are already complete")
    q = sub.add_parser("ls", help="list the Zarr stores in a folder of a bucket")
    q.add_argument("where", type=_remote)
    q = sub.add_parser("bench", help="time random tile reads, from S3 or a local folder")
    q.add_argument("slide")
    q.add_argument("--level", type=int, default=0)
    q.add_argument("--tiles", type=int, default=100)
    q.add_argument("--prefetch", action="store_true",
                   help="read all shard indexes first, as the viewer does in the background")
    q.add_argument("--workers", type=int, default=8)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.command == "ls":
            for name, complete in list_stores(a.where):
                print(name if complete else f"{name}\tINCOMPLETE")
            return 0
        if a.command == "bench":
            b = bench(a.slide, level=a.level, tiles=a.tiles, workers=a.workers, prefetch=a.prefetch)
            print(f"opened in {b['open_s']:.2f} s; tile {b['median_ms']:.0f} ms median, {b['p95_ms']:.0f} ms p95; "
                  f"{b['tiles_per_s']:.0f} tiles/s, {b['decoded_mb_per_s']:.0f} MB/s decoded")
            return 0
    except (OSError, ValueError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    failed = 0
    for n, src in enumerate(a.stores, 1):
        t = time.perf_counter()
        try:
            files, size = push_store(src, a.to / src.resolve().name, workers=a.workers, force=a.force)
        except ImportError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        except Exception as e:      # one bad store must not stop a long run
            failed += 1
            print(f"[{n}/{len(a.stores)}] {src.name}: FAILED: {str(e).strip().splitlines()[0]}", file=sys.stderr, flush=True)
            continue
        dt = time.perf_counter() - t
        print(f"[{n}/{len(a.stores)}] {src.name}: "
              + (f"{files} files, {size / 1e6:.0f} MB, {size / 1e6 / dt:.0f} MB/s" if files else "already there"),
              flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
