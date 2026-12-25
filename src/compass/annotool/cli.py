# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""The ``compass-annot`` command: manage the annotation stores of many slides.

    compass-annot ls annotations/                               sets, stores, sizes
    compass-annot ls 'annotations/S-0*' --groups                layers and groups too
    compass-annot rm 'annotations/S-0*' --group 'test*'         what would be removed
    compass-annot rm 'annotations/S-0*' --group 'test*' --yes   remove (to the trash)
    compass-annot browse annotations/S-001                      look and choose in the terminal

PATHS are store files, folders, or slide ids (globs allowed; quote them). Without PATHS: every
store under the current folder. --set, --layer and --group take globs and can be repeated:
several of one kind are alternatives, different kinds narrow each other down.

Commands that change something only show what they would do, unless --yes is given. What is
removed or replaced goes to a trash folder (.annot-trash beside the stores): undo with
restore, free the disk space with purge.

Exit status: 0 ok (also when nothing matched), 1 some store failed or was skipped, 2 usage error.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import argparse
import shlex
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from .stores import (Policy, Selection, StoreError, StoreRef, find_stores, meta_lines, read_groups,
                     read_meta, select)


def human(n: float) -> str:
    for u in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or u == "TiB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024
    raise AssertionError


def _table(head: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """First columns left, numbers and sizes right."""
    cells = [[str(c) for c in r] for r in rows]
    num = [all(r[i][:1].isdigit() for r in cells) for i in range(len(head))]
    width = [max([len(h)] + [len(r[i]) for r in cells]) for i, h in enumerate(head)]
    for r in [list(head), *cells]:
        print("  ".join(c.rjust(w) if n else c.ljust(w) for c, w, n in zip(r, width, num)).rstrip())


def _xy(text: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Y, got {text!r}") from None
    return x, y


def build_parser(policy: Policy | None = None) -> argparse.ArgumentParser:
    policy = policy or Policy()
    raw = argparse.RawDescriptionHelpFormatter
    p = argparse.ArgumentParser(prog=policy.prog, description=policy.description or __doc__,
                                formatter_class=raw, allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", metavar="COMMAND", required=True)

    def command(name: str, text: str, pick: bool = True, change: bool = False) -> argparse.ArgumentParser:
        c = sub.add_parser(name, help=text, description=text[:1].upper() + text[1:] + ".",
                           formatter_class=raw, allow_abbrev=False)
        c.add_argument("paths", nargs="*", metavar="PATHS", help="store files, folders or slide ids (globs)")
        if pick:
            c.add_argument("--set", dest="sets", action="append", default=[], metavar="GLOB", help="annotation set")
            c.add_argument("--layer", dest="layers", action="append", default=[], metavar="GLOB", help="layer")
            c.add_argument("--group", dest="groups", action="append", default=[], metavar="GLOB", help="group")
        if change:
            c.add_argument("--include-protected", action="store_true",
                           help="also change protected sets" +
                                (f" ({', '.join(policy.protected)})" if policy.protected else ""))
            c.add_argument("--yes", action="store_true", help="do it (default: only show)")
        return c

    c = command("ls", "list the annotation sets, or the layers and groups")
    c.add_argument("--groups", dest="by_group", action="store_true",
                   help="one row per layer and group (default for a single slide)")
    command("info", "show what is recorded about the stores (tool, model, parameters)")
    command("rm", "remove sets, layers or groups", change=True)

    c = command("rename", "rename the matching groups, else layers, else sets", change=True)
    c.add_argument("--to", required=True, metavar="NAME", help="new name")
    c.add_argument("--merge", action="store_true", help="allow merging groups into one")

    c = command("copy", "copy sets, layers or groups into another set of the same slide", change=True)
    c.add_argument("--to", required=True, metavar="SET", help="target set; made if it does not exist")
    c.add_argument("--merge", action="store_true", help="add to groups that are already in the target set")

    c = command("export", "export sets, layers or groups to files elsewhere")
    c.add_argument("--out", type=Path, required=True, metavar="DIR", help="output folder (made if needed)")
    c.add_argument("--format", choices=["geojson", "sqlite"], default="geojson",
                   help="geojson for QuPath, or a smaller annotation store (default: %(default)s)")
    c.add_argument("--coords", choices=["pyramid", "source", "qupath"], default=None,
                   help="geojson coordinates: as stored; of the whole source slide; or of the source slide as "
                        f"QuPath shows it, from its own origin (default: {policy.default_coords})")
    c.add_argument("--image", type=Path, metavar="ZARR", help="the slide's pyramid, for source coordinates")
    c.add_argument("--image-dir", type=Path, metavar="DIR", help="folder with <slide>.zarr pyramids")
    c.add_argument("--origin", type=_xy, metavar="X,Y",
                   help="QuPath's origin in the source slide (OpenSlide's bounds-x, bounds-y)")
    c.add_argument("--force", action="store_true", help="replace existing output files")

    command("compact", "return unused space inside the files to the disk", change=True)
    c = command("trash", "list what is in the trash", pick=False)
    c.add_argument("-v", "--verbose", action="store_true", help="one row per store")

    c = sub.add_parser("restore", help="undo a run from the trash", description="Undo a run from the trash.",
                       formatter_class=raw, allow_abbrev=False)
    c.add_argument("run", metavar="RUN", help="the run's name, see trash; 'last' for the latest")
    c.add_argument("paths", nargs="*", metavar="PATHS", help="only in these folders")
    c.add_argument("--slide", dest="slides", action="append", default=[], metavar="GLOB", help="only these slides")
    c.add_argument("--set", dest="sets", action="append", default=[], metavar="GLOB", help="only these sets")
    c.add_argument("--yes", action="store_true", help="do it (default: only show)")

    c = sub.add_parser("purge", help="delete runs from the trash for good",
                       description="Delete runs from the trash for good.", formatter_class=raw, allow_abbrev=False)
    c.add_argument("runs", nargs="*", metavar="RUN", help="the runs' names, see trash")
    c.add_argument("--dir", dest="paths", action="append", default=[], metavar="DIR", help="only in this folder")
    c.add_argument("--older-than", type=float, metavar="DAYS", help="runs older than this")
    c.add_argument("--all", action="store_true", help="every run")
    c.add_argument("--yes", action="store_true", help="do it (default: only show)")

    c = command("browse", "browse, remove, rename, copy and export in the terminal", pick=False)
    c.add_argument("--include-protected", action="store_true", help="allow changing protected sets")
    return p


# ---- helpers -----------------------------------------------------------------
class _Failures:
    def __init__(self, prog: str):
        self.prog, self.n = prog, 0

    def add(self, e: object) -> None:
        self.n += 1
        print(f"{self.prog}: {e}", file=sys.stderr)

    def each(self, items: Sequence, action: Callable, text: Callable[[object], str]) -> int:
        """Apply an action to every item; a failure stops only that item."""
        done = 0
        for i, x in enumerate(items, 1):
            try:
                note = action(x)
            except (StoreError, OSError) as e:
                self.add(e)
                continue
            done += 1
            print(f"[{i}/{len(items)}] {text(x)}{f': {note}' if note else ''}", flush=True)
        return done


def _chosen(a: argparse.Namespace, policy: Policy, fail: _Failures) -> list[Selection]:
    out = []
    for r in find_stores(a.paths, policy.dirs()):
        try:
            out += select([r], a.sets, a.layers, a.groups)
        except StoreError as e:
            fail.add(e)
    return out


def _unprotected(sels: list[Selection], a: argparse.Namespace, policy: Policy) -> list[Selection]:
    if a.include_protected:
        return sels
    held = sorted({s.ref.set for s in sels if policy.is_protected(s.ref)})
    if held:
        print(f"protected, left alone (--include-protected): {', '.join(held)}")
    return [s for s in sels if not policy.is_protected(s.ref)]


def _show(sels: list[Selection]) -> None:
    """What a change applies to: a row per set and group, over the slides."""
    rows: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for s in sels:
        for g in read_groups(s.ref.path):
            if s.whole or g.key in s.groups:
                r = rows[(s.ref.set, g.layer, g.group or "-")]
                r[0] += 1
                r[1] += g.n_objects
    _table(["set", "layer", "group", "stores", "objects"], [[*k, *v] for k, v in rows.items()])
    slides = sorted({s.ref.slide for s in sels})
    whole = [s for s in sels if s.whole]
    print(f"{len(sels)} stores of {len(slides)} slides ({', '.join(slides[:5])}{', ...' if len(slides) > 5 else ''}); "
          f"{len(whole)} as a whole ({human(sum(s.ref.size for s in whole))})")


def _none(a: argparse.Namespace, policy: Policy) -> int:
    print("nothing matches")
    if a.groups or a.layers:                # "test" may be a set, not a group
        globs = a.groups or a.layers
        sets = sorted({s.ref.set for s in select(find_stores(a.paths, policy.dirs()), globs)})
        if sets:
            print(f"there are annotation sets of that name, though: {', '.join(sets)} (use --set)")
    return 0


# ---- commands -----------------------------------------------------------------
def _ls(a, policy, fail) -> int:
    refs = find_stores(a.paths, policy.dirs())
    if a.sets:
        refs = [s.ref for s in select(refs, a.sets)]
    if a.by_group or a.layers or a.groups or (refs and len({r.slide for r in refs}) == 1):
        rows: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
        for r in refs:
            try:
                sels = select([r], (), a.layers, a.groups)
                have = read_groups(r.path)
            except StoreError as e:
                fail.add(e)
                continue
            for g in have:
                if sels and (sels[0].whole or g.key in sels[0].groups):
                    row = rows[(r.set, g.layer, g.group or "-")]
                    row[0] += 1
                    row[1] += g.n_objects
        _table(["set", "layer", "group", "stores", "objects"], [[*k, *v] for k, v in sorted(rows.items())])
    else:
        sets: dict[str, list] = defaultdict(lambda: [0, 0, False])
        for r in refs:
            s = sets[r.set]
            s[0] += 1
            s[1] += r.size
            s[2] = policy.is_protected(r)
        _table(["set", "stores", "size", ""],
               [[k or "-", n, human(b), "protected" if prot else ""] for k, (n, b, prot) in sorted(sets.items())])
        print(f"{len(refs)} stores of {len({(r.path.parent, r.slide) for r in refs})} slides, "
              f"{human(sum(b for _, b, _ in sets.values()))}")
    return 0


def _info(a, policy, fail) -> int:
    for s in _chosen(a, policy, fail):
        try:
            meta = read_meta(s.ref.path)
        except StoreError as e:
            fail.add(e)
            continue
        print(f"{s.ref.path}  ({human(s.ref.size)})")
        print("\n".join("  " + ln for ln in meta_lines(meta)) + "\n")
    return 0


def _rm(a, policy, fail) -> int:
    from . import ops
    from .trash import Run
    if not (a.sets or a.layers or a.groups):
        raise StoreError("say what to remove: --set, --layer or --group (--set '*' for everything)")
    sels = _chosen(a, policy, fail)
    if not sels:
        return _none(a, policy)
    sels = _unprotected(sels, a, policy)
    if not sels:
        return 0
    _show(sels)
    if not a.yes:
        print("nothing removed yet; add --yes to remove")
        return 0
    run = Run(a.command_line)
    n = fail.each(sels, lambda s: ops.remove(s, run, policy, a.include_protected),
                  lambda s: f"{s.ref.path.name}: {ops.describe(s)}")
    _trashed(n, run, policy)
    return 0


def _trashed(n: int, run, policy: Policy) -> None:
    print(f"{n} stores done")
    if run.batches:
        print(f"undo: {policy.prog} restore {run.id} --yes   free the space: {policy.prog} purge {run.id} --yes")


def _rename(a, policy, fail) -> int:
    from . import ops
    from .trash import Run
    if not (a.sets or a.layers or a.groups):
        raise StoreError("say what to rename: --set, --layer or --group")
    sels = _chosen(a, policy, fail)
    if not sels:
        return _none(a, policy)
    sels = _unprotected(sels, a, policy)
    if not sels:
        return 0
    what = "groups" if a.groups else "layers" if a.layers else "sets"
    _show(sels)
    if not a.yes:
        print(f"these {what} would become {a.to!r}; add --yes to rename")
        return 0
    run = Run(a.command_line)

    def one(s: Selection) -> None:
        if a.groups:
            ops.rename_groups(s, a.to, run, policy, a.merge, a.include_protected)
        elif a.layers:
            layers = sorted({k[0] for k in ops._keys(s)})
            if len(layers) > 1:
                raise StoreError(f"{s.ref.path.name}: {len(layers)} layers can't get the same name")
            ops.rename_layer(s.ref, layers[0], a.to, policy, a.include_protected)
        else:
            ops.rename_set(s.ref, a.to, policy, a.include_protected)

    _trashed(fail.each(sels, one, lambda s: f"{s.ref.path.name}: {what[:-1]} renamed to {a.to!r}"), run, policy)
    return 0


def _copy(a, policy, fail) -> int:
    from . import ops
    from .trash import Run
    sels = [s for s in _chosen(a, policy, fail) if s.ref.set != a.to]
    if not (a.sets or a.layers or a.groups):
        raise StoreError("say what to copy: --set, --layer or --group")
    if not sels:
        return _none(a, policy)
    _show(sels)
    if not a.yes:
        print(f"to be copied into set {a.to!r}; add --yes to copy")
        return 0
    run = Run(a.command_line)
    _trashed(fail.each(sels, lambda s: ops.copy(s, a.to, run, policy, a.merge, a.include_protected) and None,
                       lambda s: f"{s.ref.path.name}: {ops.describe(s)} copied to {a.to!r}"), run, policy)
    return 0


def _export(a, policy, fail) -> int:
    from . import ops
    sels = _chosen(a, policy, fail)
    if not sels:
        return _none(a, policy)
    if a.image and len({s.ref.slide for s in sels}) > 1:
        raise StoreError("--image is for one slide; use --image-dir")
    names = [s.ref.path.name for s in sels]
    if len(set(names)) < len(names):
        raise StoreError("stores of the same name in different folders; export the folders one by one")
    policy.check_output(a.out)
    a.out.mkdir(parents=True, exist_ok=True)

    def one(s: Selection) -> str:
        return export_one(s, a.out, a.format, policy, a.coords, a.image or
                          (a.image_dir / f"{s.ref.slide}.zarr" if a.image_dir else None), a.origin, a.force)

    n = fail.each(sels, one, lambda s: f"{s.ref.path.name}: {ops.describe(s)}")
    print(f"{n} files in {a.out}")
    return 0


def export_one(s: Selection, out: Path, fmt: str, policy: Policy, coords: str | None = None,
               image: Path | None = None, origin: tuple[float, float] | None = None, force: bool = False) -> str:
    """Export one selection into folder ``out``; returns a note."""
    from . import geojson, ops
    if fmt == "sqlite":
        path = ops.export_store(s, out / s.ref.path.name, force)
        return human(path.stat().st_size)
    M = geojson.output_matrix(s, coords or policy.default_coords, policy, image, origin)
    path = out / (s.ref.path.name.removesuffix(".ann.sqlite") + ".geojson")
    return f"{geojson.export_geojson(s, path, M, force)} objects"


def _compact(a, policy, fail) -> int:
    from . import ops
    sels = _unprotected(_chosen(a, policy, fail), a, policy)
    todo = []
    for s in sels:
        try:
            if (free := ops.unused(s.ref.path)) > 0:
                todo.append((s.ref, free))
        except StoreError as e:
            fail.add(e)
    print(f"{len(todo)} of {len(sels)} stores have unused space, {human(sum(f for _, f in todo))}")
    if not todo or not a.yes:
        if todo:
            print("add --yes to compact")
        return 0

    def one(x: tuple[StoreRef, int]) -> str:
        return " -> ".join(human(v) for v in ops.compact(x[0], policy, a.include_protected))
    fail.each(todo, one, lambda x: x[0].path.name)
    return 0


def _trash_dirs(paths: Sequence[str], policy: Policy) -> list[Path]:
    dirs = [Path(p) for p in paths] or policy.dirs()
    for d in dirs:
        if not d.is_dir():
            raise StoreError(f"not a folder: {d}")
    return dirs


def _show_batches(batches: list, verbose: bool = False) -> None:
    if verbose:
        _table(["run", "store", "what", "detail"],
               [[b.id, str(b.folder / e["file"]), e["action"], e["detail"]] for b in batches for e in b.entries])
    else:
        _table(["run", "made", "stores", "size", "folder", "command"],
               [[b.id, time.strftime("%Y-%m-%d %H:%M", time.localtime(b.manifest["time"])), len(b.entries),
                 human(b.size), str(b.folder), b.manifest["command"]] for b in batches])


def _trash(a, policy, fail) -> int:
    from .trash import list_batches
    batches = list_batches(_trash_dirs(a.paths, policy))
    if not batches:
        print("the trash is empty")
        return 0
    _show_batches(batches, a.verbose)
    print(f"{human(sum(b.size for b in batches))} in the trash")
    return 0


def _restore(a, policy, fail) -> int:
    from fnmatch import fnmatchcase

    from .trash import list_batches, restore
    batches = list_batches(_trash_dirs(a.paths, policy))
    name = batches[-1].id if a.run == "last" and batches else a.run
    batches = [b for b in batches if b.id == name]
    if not batches:
        raise StoreError(f"no run {a.run!r} in the trash (see {policy.prog} trash)")

    def wanted(r: StoreRef) -> bool:
        return ((not a.slides or any(fnmatchcase(r.slide, g) for g in a.slides))
                and (not a.sets or any(fnmatchcase(r.set, g) for g in a.sets)))

    if not a.yes:
        rows = [[b.id, e["file"], e["action"], e["detail"]] for b in batches for e in b.entries if wanted(b.ref(e))]
        _table(["run", "store", "was", "detail"], rows)
        print(f"{len(rows)} changes would be undone; add --yes to restore")
        return 0
    for e in restore(batches, policy, wanted):
        fail.add(e)
    return 0


def _purge(a, policy, fail) -> int:
    from .trash import list_batches
    if not a.runs and a.older_than is None and not a.all:
        raise StoreError("say what to delete: RUN names, --older-than DAYS or --all")
    batches = list_batches(_trash_dirs(a.paths, policy))
    unknown = set(a.runs) - {b.id for b in batches}
    if unknown:
        raise StoreError(f"no run {', '.join(sorted(unknown))} in the trash (see {policy.prog} trash)")
    if a.runs:
        batches = [b for b in batches if b.id in a.runs]
    if a.older_than is not None:
        batches = [b for b in batches if time.time() - b.manifest["time"] > a.older_than * 86400]
    if not batches:
        print("nothing to delete")
        return 0
    _show_batches(batches)
    size = human(sum(b.size for b in batches))
    if not a.yes:
        print(f"{size} would be deleted for good; add --yes to delete")
        return 0
    for b in batches:
        b.purge()
    print(f"{size} deleted")
    return 0


def _browse(a, policy, fail) -> int:
    try:
        from .browse import run_browser
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] not in ("textual", "rich"):
            raise
        raise StoreError("the browser needs the package textual: uv sync --extra annotool") from e
    refs = find_stores(a.paths, policy.dirs())
    if not refs:
        print("no annotation stores")
        return 0
    return run_browser(refs, policy, a.include_protected)


COMMANDS = {"ls": _ls, "info": _info, "rm": _rm, "rename": _rename, "copy": _copy, "export": _export,
            "compact": _compact, "trash": _trash, "restore": _restore, "purge": _purge, "browse": _browse}


def main(argv: Sequence[str] | None = None, policy: Policy | None = None) -> int:
    policy = policy or Policy()
    argv = list(sys.argv[1:] if argv is None else argv)
    a = build_parser(policy).parse_args(argv)
    a.command_line = shlex.join([policy.prog, *argv])
    fail = _Failures(policy.prog)
    try:
        rc = COMMANDS[a.cmd](a, policy, fail)
    except StoreError as e:
        print(f"{policy.prog}: {e}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        sys.stderr.close()
        return 0
    if fail.n:
        print(f"{policy.prog}: {fail.n} stores failed or were skipped", file=sys.stderr)
    return rc or (1 if fail.n else 0)
