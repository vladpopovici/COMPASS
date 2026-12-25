# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Annotation stores on disk: which files there are, what is in them, and
selecting sets, layers and groups by name.

File names: ``<slide>.<set>.ann.sqlite`` (one store per slide and annotation
set) or ``<slide>.ann.sqlite`` (the set is then unnamed, ``""``).
Standard library only.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import json
import os
import re
import sqlite3
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

SUFFIX = ".ann.sqlite"
COMPANIONS = ("-wal", "-shm", "-journal")
_NAME = re.compile(r"^.+\.ann\.sqlite$")
SET_NAME = re.compile(r"^[A-Za-z0-9_-]+$")

#: a temporary file next to a store that changed within this time means that
#: some program is writing the store; an older one is a leftover
WRITING_S = 3600

#: (layer name, group name); group None stands for a layer without groups
GroupKey = tuple[str, str | None]


class StoreError(Exception):
    """An operation on one store that can't be done; the message says why."""


class StoreBusy(StoreError):
    """The store is being written, or open in a program that is reading it."""


@dataclass(frozen=True, order=True)
class StoreRef:
    """One store file."""
    path: Path
    slide: str
    set: str

    @property
    def size(self) -> int:
        """Bytes, with the write-ahead log."""
        return sum(p.stat().st_size for p in files_of(self.path))

    @classmethod
    def of(cls, path: str | Path) -> "StoreRef | None":
        path = Path(path)
        m = _NAME.match(path.name)
        if m is None or path.name.startswith("."):
            return None
        # greedy slide, one trailing set: "A.1.seg.ann.sqlite" is slide "A.1"
        stem = path.name[: -len(SUFFIX)]
        head, dot, last = stem.rpartition(".")
        if dot and head and SET_NAME.match(last):
            return cls(path, head, last)
        return cls(path, stem, "")

    def sibling(self, set_name: str) -> "StoreRef":
        """The store of another set of the same slide."""
        if not SET_NAME.match(set_name):
            raise StoreError(f"not a set name: {set_name!r} (letters, digits, '-' and '_')")
        return StoreRef(self.path.with_name(f"{self.slide}.{set_name}{SUFFIX}"), self.slide, set_name)


@dataclass(frozen=True)
class GroupInfo:
    layer: str
    group: str | None
    n_objects: int

    @property
    def key(self) -> GroupKey:
        return self.layer, self.group


@dataclass(frozen=True)
class Selection:
    """What an operation applies to in one store: some groups, or the whole
    store (``groups is None``)."""
    ref: StoreRef
    groups: frozenset[GroupKey] | None = None
    #: layers selected with all their groups (for descriptions only)
    full_layers: frozenset[str] = field(default=frozenset(), compare=False)

    @property
    def whole(self) -> bool:
        return self.groups is None


class Policy:
    """A project's conventions. The defaults have none; subclass and pass an
    instance to ``cli.main`` to add them."""

    prog = "compass-annot"
    #: text of ``--help``; None: the command's own
    description: str | None = None
    #: set names (globs) that are changed only with ``--include-protected``
    protected: tuple[str, ...] = ()
    #: GeoJSON coordinates when ``--coords`` is not given
    default_coords = "source"

    def dirs(self) -> list[Path]:
        """Folders searched when a command names none."""
        return [Path(".")]

    def is_protected(self, ref: StoreRef) -> bool:
        return any(fnmatchcase(ref.set, g) for g in self.protected)

    def image(self, ref: StoreRef) -> Path | None:
        """The slide's pyramid (.zarr), for the transform to the source slide."""
        return None

    def qupath_origin(self, ref: StoreRef) -> tuple[float, float]:
        """Where QuPath's origin is in the source slide, in its pixels."""
        raise StoreError("the origin QuPath uses for this slide is not known: give --origin X,Y")

    @property
    def export_dir(self) -> Path:
        """Folder the browser suggests for exports."""
        return Path.cwd() / "annot-export"

    def check_output(self, folder: Path) -> None:
        """Raise StoreError if files can't be exported to this folder."""

    def viewer(self, slide_refs: Sequence[StoreRef]) -> list[str] | None:
        """Command that shows these stores (of one slide), or None."""
        return None

    # what else belongs to a store: moved to the trash with it, and back
    def extra_files(self, ref: StoreRef) -> list[Path]:
        return []

    def extra_data(self, ref: StoreRef) -> dict:
        """Records about the store kept elsewhere, as JSON-ready values."""
        return {}

    def removed(self, ref: StoreRef, data: dict) -> None:
        """The store is in the trash; ``data`` is what ``extra_data`` gave."""

    def restored(self, ref: StoreRef, data: dict) -> None:
        """The store is back."""

    def renamed(self, old: StoreRef, new: StoreRef) -> None:
        """The store has another set name."""


# ---- finding ---------------------------------------------------------------
def _in_dir(d: Path) -> list[StoreRef]:
    """Stores in a folder and its visible subfolders."""
    out = []
    for root, dirs, files in os.walk(d):
        dirs[:] = sorted(x for x in dirs if not x.startswith(".") and not x.endswith(".zarr"))
        out += [r for f in files if f.endswith(SUFFIX) and (r := StoreRef.of(Path(root) / f))]
    return out


def find_stores(paths: Iterable[str | Path], default_dirs: Sequence[Path] = (Path("."),)) -> list[StoreRef]:
    """Stores named by ``paths``, sorted. Each is a store file, a folder
    (searched with its subfolders), or a slide id, which may be a glob and may
    have a folder in front (``annotations/c1/S-0*``); without a folder it is looked for
    in ``default_dirs``. No paths: everything in ``default_dirs``. A path that
    names nothing is an error, so that a typing mistake doesn't pass silently."""
    paths = list(paths)
    if not paths:
        return sorted({r for d in default_dirs for r in _in_dir(Path(d))})
    out: set[StoreRef] = set()
    cache: dict[Path, list[StoreRef]] = {}

    def listing(d: Path) -> list[StoreRef]:
        if d not in cache:
            cache[d] = _in_dir(d)
        return cache[d]

    for raw in paths:
        p = Path(raw)
        name = p.name
        if name.endswith(tuple(SUFFIX + c for c in COMPANIONS)):
            continue                    # an unquoted shell glob also gives these
        if p.is_dir():
            out.update(listing(p))
            continue
        if p.is_file():
            ref = StoreRef.of(p)
            if ref is None:
                raise StoreError(f"not an annotation store (*{SUFFIX}): {p}")
            out.add(ref)
            continue
        has_dir = os.sep in str(raw)
        dirs = [p.parent] if has_dir else [Path(d) for d in default_dirs]
        hits = [r for d in dirs if d.is_dir() for r in listing(d)
                if fnmatchcase(r.slide, name) or fnmatchcase(r.path.name, name)]
        if not hits:
            raise StoreError(f"no annotation store for {str(raw)!r}")
        out.update(hits)
    return sorted(out)


def files_of(path: Path) -> list[Path]:
    """The database file and its companions, those that exist."""
    return [p for s in ("", *COMPANIONS) if (p := Path(f"{path}{s}")).exists()]


# ---- reading ---------------------------------------------------------------
@contextmanager
def reading(path: Path) -> Iterator[sqlite3.Connection]:
    """Read-only connection. Without a filled write-ahead log the file is
    opened as immutable: plain read-only access would leave empty ``-wal`` and
    ``-shm`` files beside every store that is merely listed."""
    wal = Path(f"{path}-wal")
    pending = wal.exists() and wal.stat().st_size > 0
    uri = Path(path).resolve().as_uri() + ("?mode=ro" if pending else "?mode=ro&immutable=1")
    con = None
    try:
        con = sqlite3.connect(uri, uri=True, timeout=5)
        yield con
    except sqlite3.Error as e:
        raise StoreError(f"{Path(path).name}: {e}") from e
    finally:
        if con is not None:
            con.close()


def read_groups(path: Path) -> list[GroupInfo]:
    """Layers and groups in the order they were made, with object counts."""
    with reading(path) as con:
        return [GroupInfo(*r) for r in con.execute(
            "SELECT l.name, g.name, "
            "(SELECT COUNT(*) FROM object_groups og WHERE og.group_id = g.group_id) "
            "FROM layers l LEFT JOIN groups g USING(layer_id) ORDER BY l.layer_id, g.group_id")]


def read_meta(path: Path) -> dict[str, str]:
    with reading(path) as con:
        return dict(con.execute("SELECT key, value FROM meta"))


def meta_lines(meta: dict[str, str]) -> list[str]:
    """Metadata for people: the values that are JSON objects spread out."""
    out = []
    for k in sorted(meta):
        if k == "schema_version" or k.startswith("last_"):
            continue
        v = meta[k]
        try:
            d = json.loads(v) if v[:1] == "{" else None
        except ValueError:
            d = None
        if isinstance(d, dict):
            out.append(f"{k}:")
            out += [f"  {a}: {b if isinstance(b, str) else json.dumps(b)}" for a, b in d.items()]
        else:
            out.append(f"{k}: {v}")
    return out


# ---- selecting -------------------------------------------------------------
def selection(ref: StoreRef, keys: Iterable[GroupKey], have: Iterable[GroupInfo] | None = None) -> Selection:
    """Selection of the given groups; of the whole store if that is all of them."""
    keys = frozenset(keys)
    have = read_groups(ref.path) if have is None else have
    if keys >= {g.key for g in have}:
        return Selection(ref)
    rest = {g.layer for g in have if g.key not in keys}
    return Selection(ref, keys, frozenset(k[0] for k in keys if k[0] not in rest))


def select(refs: Iterable[StoreRef], sets: Sequence[str] = (), layers: Sequence[str] = (),
           groups: Sequence[str] = ()) -> list[Selection]:
    """What the globs match. Several globs of a kind are alternatives; the
    kinds are combined (``layers=["nuclei"], groups=["l*"]``: the groups l* of
    layer nuclei). Without layers and groups, whole stores."""
    def ok(name: str | None, globs: Sequence[str]) -> bool:
        return not globs or (name is not None and any(fnmatchcase(name, g) for g in globs))

    out = []
    for r in refs:
        if not ok(r.set, sets):
            continue
        if not layers and not groups:
            out.append(Selection(r))
            continue
        have = read_groups(r.path)
        keys = [g.key for g in have if ok(g.layer, layers) and ok(g.group, groups)]
        if keys:
            out.append(selection(r, keys, have))
    return out


# ---- in use? ---------------------------------------------------------------
def check_free(ref: StoreRef) -> None:
    """Raise StoreBusy if a program is writing the store (a fresh temporary
    file beside it, or a write lock) or holds it open in the middle of a read;
    otherwise fold the write-ahead log into the file, so that the file alone
    is complete."""
    newest = 0.0
    for p in ref.path.parent.glob(f".{_escape(ref.path.name)}.tmp*"):
        try:
            newest = max(newest, p.stat().st_mtime)
        except FileNotFoundError:
            pass
    if newest and time.time() - newest < WRITING_S:
        raise StoreBusy(f"{ref.path.name}: a new version is being written (temporary file changed "
                        f"{max(0, (time.time() - newest)) / 60:.0f} min ago)")
    con = None
    try:
        con = sqlite3.connect(ref.path.resolve().as_uri() + "?mode=rw", uri=True,
                              timeout=2, isolation_level=None)
        con.execute("BEGIN IMMEDIATE")
        con.execute("ROLLBACK")
        busy = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
    except sqlite3.OperationalError as e:
        if "locked" in str(e) or "busy" in str(e):
            raise StoreBusy(f"{ref.path.name}: in use by another program") from e
        raise StoreError(f"{ref.path.name}: {e}") from e
    except sqlite3.Error as e:
        raise StoreError(f"{ref.path.name}: {e}") from e
    finally:
        if con is not None:
            con.close()
    if busy:
        raise StoreBusy(f"{ref.path.name}: in use by another program")


def _escape(name: str) -> str:
    import glob
    return glob.escape(name)
