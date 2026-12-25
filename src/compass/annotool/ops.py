# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""The operations on annotation stores. Those that lose something put the
version before into the trash (:mod:`.trash`); a store is never left half
written: a changed version is built beside the store, checked, and swapped in.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import os
import sqlite3
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from .stores import (WRITING_S, GroupKey, Policy, Selection, StoreBusy, StoreError, StoreRef,
                     check_free, files_of, read_groups, reading)
from .trash import Run, signature

if TYPE_CHECKING:
    from ..core.annot import AnnotationStore


def _guard(ref: StoreRef, policy: Policy, include_protected: bool) -> None:
    if policy.is_protected(ref) and not include_protected:
        raise StoreError(f"{ref.path.name}: set {ref.set!r} is protected (--include-protected)")
    if not ref.path.is_file():
        raise StoreError(f"{ref.path.name}: no such store")
    check_free(ref)


# ---- building a changed version ---------------------------------------------
@contextmanager
def _draft(src: Path, target: Path) -> Iterator[Path]:
    """A copy of store ``src`` beside ``target``, removed again unless it was
    moved away."""
    tmp = target.with_name(f".{target.name}.edit")
    if tmp.exists() and time.time() - tmp.stat().st_mtime < WRITING_S:
        raise StoreBusy(f"{target.name}: another edit is running ({tmp.name})")
    for f in files_of(tmp):
        f.unlink()
    try:
        with reading(src) as con:
            dst = sqlite3.connect(tmp)
            try:
                con.backup(dst)
            finally:
                dst.close()
        os.chmod(tmp, src.stat().st_mode & 0o777)
        yield tmp
    finally:
        for f in files_of(tmp):
            f.unlink()


def _edit(tmp: Path, edit: Callable[["AnnotationStore"], None]) -> None:
    """Apply ``edit`` in one transaction, then return the freed space."""
    from ..core.annot import AnnotationStore
    try:
        with AnnotationStore(tmp, mode="r+") as store:
            with store.batch():
                edit(store)
            store.compact()
    except (sqlite3.Error, ValueError) as e:
        raise StoreError(f"{tmp.name[1:-len('.edit')]}: {e}") from e


def _counts(path: Path) -> dict[GroupKey, int]:
    return {g.key: g.n_objects for g in read_groups(path)}


def _verify(tmp: Path, expected: dict[GroupKey, int]) -> None:
    got = _counts(tmp)
    if got != expected:
        raise StoreError(f"{tmp.name}: the edited copy is not as expected; the store was not changed")


def _swap(ref: StoreRef, tmp: Path, run: Run, detail: str) -> None:
    batch = run.batch(ref.path.parent)
    entry = batch.take(ref, "changed", detail)
    entry["signature"] = signature(tmp)         # a rename keeps size and time
    batch.save()
    try:
        os.rename(tmp, ref.path)
    except OSError:
        os.rename(batch.path / entry["trashed"], ref.path)
        batch.entries.remove(entry)
        batch.save()
        raise


def _drop(store: "AnnotationStore", keys: set[GroupKey]) -> None:
    """Remove groups, and the layers this leaves without any."""
    for layer, group in sorted(keys, key=str):
        if group is not None:
            store.remove_group(group, layer)
    for layer in {k[0] for k in keys}:
        if store.get_groups(store.get_layer_id(layer)).height == 0:
            store.remove_layer(layer)


def _keys(sel: Selection) -> set[GroupKey]:
    have = {g.key for g in read_groups(sel.ref.path)}
    if sel.whole:
        return have
    missing = sel.groups - have
    if missing:
        raise StoreError(f"{sel.ref.path.name}: no group {', '.join(label(k) for k in sorted(missing, key=str))}")
    return set(sel.groups)


def label(key: GroupKey) -> str:
    return key[0] if key[1] is None else f"{key[0]} > {key[1]}"


def describe(sel: Selection, limit: int = 4) -> str:
    if sel.whole:
        return "whole set"
    names = []
    for layer in sorted(sel.full_layers):
        n = sum(k[0] == layer and k[1] is not None for k in sel.groups)
        names.append(f"layer {layer} ({n} group{'' if n == 1 else 's'})")
    names += [label(k) for k in sorted(sel.groups, key=str) if k[0] not in sel.full_layers]
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


# ---- operations -------------------------------------------------------------
def remove(sel: Selection, run: Run, policy: Policy, include_protected: bool = False) -> None:
    """Remove a store or some of its groups. Objects that are also in a group
    that stays are kept."""
    ref = sel.ref
    _guard(ref, policy, include_protected)
    before = _counts(ref.path)
    keys = _keys(sel)
    if keys == set(before):
        batch = run.batch(ref.path.parent)
        entry = batch.take(ref, "removed", "whole set", policy)
        policy.removed(ref, entry["data"])
        return
    with _draft(ref.path, ref.path) as tmp:
        _edit(tmp, lambda st: _drop(st, keys))
        _verify(tmp, {k: n for k, n in before.items() if k not in keys})
        _swap(ref, tmp, run, f"removed {describe(sel)}")


def rename_set(ref: StoreRef, new: str, policy: Policy, include_protected: bool = False) -> StoreRef:
    """Give a store another set name (file name and metadata)."""
    target = ref.sibling(new)
    _guard(ref, policy, include_protected)
    if policy.is_protected(target) and not include_protected:
        raise StoreError(f"{target.path.name}: set {new!r} is protected (--include-protected)")
    if files_of(target.path):
        raise StoreError(f"{ref.path.name}: {target.path.name} exists already")
    os.rename(ref.path, target.path)
    for f in files_of(ref.path):
        f.unlink()                      # empty after check_free
    con = sqlite3.connect(target.path)
    try:
        with con:
            con.execute("UPDATE meta SET value = ? WHERE key = 'annotation_set'", (new,))
    finally:
        con.close()
    policy.renamed(ref, target)
    return target


def rename_layer(ref: StoreRef, layer: str, new: str, policy: Policy, include_protected: bool = False) -> None:
    from ..core.annot import AnnotationStore
    _guard(ref, policy, include_protected)
    if not new.strip():
        raise StoreError("empty layer name")
    with AnnotationStore(ref.path, mode="r+") as st:
        if new in st.get_layer_names():
            raise StoreError(f"{ref.path.name}: layer {new!r} exists already")
        st.rename_layer(layer, new)


def rename_groups(sel: Selection, new: str, run: Run, policy: Policy, merge: bool = False,
                  include_protected: bool = False) -> None:
    """Rename a group. Several groups of a layer, or a name that is taken,
    mean merging the groups, which needs ``merge=True`` and is undoable from
    the trash. The rule holds in each layer of the selection separately."""
    from ..core.annot import AnnotationStore
    ref = sel.ref
    _guard(ref, policy, include_protected)
    if not new.strip():
        raise StoreError("empty group name")
    before = _counts(ref.path)
    by_layer: dict[str, list[str]] = defaultdict(list)
    for layer, group in _keys(sel):
        if group is not None and group != new:
            by_layer[layer].append(group)
    merging = {ly: gs for ly, gs in by_layer.items() if len(gs) > 1 or (ly, new) in before}
    if not merging:
        with AnnotationStore(ref.path, mode="r+") as st, st.batch():
            for layer, (group,) in by_layer.items():
                st.rename_group(group, new, layer)
        return
    if not merge:
        ly, gs = next(iter(merging.items()))
        raise StoreError(f"{ref.path.name}: this would merge {', '.join(sorted(gs))} into "
                         f"{label((ly, new))} (--merge)")

    def edit(st: "AnnotationStore") -> None:
        for layer, gs in by_layer.items():
            gs = sorted(gs)
            if (layer, new) not in before:
                st.rename_group(gs.pop(0), new, layer)
            for g in gs:
                ids = st.get_object_ids_in_group(st.get_group_id(g, st.get_layer_id(layer)))
                st.add_to_group(ids, new, layer)
                st.remove_group(g, layer)

    with _draft(ref.path, ref.path) as tmp:
        _edit(tmp, edit)
        gone = {(ly, g) for ly, gs in by_layer.items() for g in gs}
        got = _counts(tmp)
        rest = {k: n for k, n in before.items() if k not in gone and k[1] != new}
        if {k: n for k, n in got.items() if k in rest} != rest or gone & set(got):
            raise StoreError(f"{ref.path.name}: the edited copy is not as expected; the store was not changed")
        _swap(ref, tmp, run, f"merged {describe(sel)} into {new}")


def copy(sel: Selection, to_set: str, run: Run, policy: Policy, merge: bool = False,
         include_protected: bool = False) -> StoreRef:
    """Copy groups into another set of the slide. A new set is a copy of the
    store without the other groups (metadata and object ids stay); an existing
    set of the same image size and resolution gets the objects added."""
    ref, target = sel.ref, sel.ref.sibling(to_set)
    if target == ref:
        raise StoreError(f"{ref.path.name}: source and target set are the same")
    if policy.is_protected(target) and not include_protected:
        raise StoreError(f"{target.path.name}: set {to_set!r} is protected (--include-protected)")
    check_free(ref)
    keys = _keys(sel)
    counts = _counts(ref.path)
    batch = run.batch(ref.path.parent)
    if not target.path.exists():
        with _draft(ref.path, target.path) as tmp:
            _subset(tmp, keys, set(counts), {"annotation_set": to_set, "copied_from": ref.set})
            _verify(tmp, {k: counts[k] for k in keys})
            if target.path.exists():
                raise StoreError(f"{target.path.name}: made by another program meanwhile")
            os.rename(tmp, target.path)
        batch.created(target, f"copied from {ref.set}: {describe(sel)}")
        return target

    check_free(target)
    there = _counts(target.path)
    clash = sorted((k for k in keys if there.get(k)), key=str)
    if clash and not merge:
        raise StoreError(f"{target.path.name}: has {label(clash[0])} already (--merge adds the objects to it)")
    with _draft(target.path, target.path) as tmp:
        _edit(tmp, lambda st: _append(st, ref, keys))
        want = dict(there)
        for k in keys:
            want[k] = want.get(k, 0) + counts[k]
        for layer in {k[0] for k in keys}:          # no longer an empty layer
            if any(k[0] == layer and k[1] is not None for k in want):
                want.pop((layer, None), None)
        _verify(tmp, want)
        _swap(target, tmp, run, f"added from {ref.set}: {describe(sel)}")
    return target


def _subset(tmp: Path, keep: set[GroupKey], have: set[GroupKey], meta: dict[str, str] | None = None) -> None:
    def edit(st: "AnnotationStore") -> None:
        _drop(st, have - keep)
        if meta:
            st.set_meta(meta)
    _edit(tmp, edit)


def _append(dst: "AnnotationStore", ref: StoreRef, keys: set[GroupKey]) -> None:
    """Add the objects of ``keys`` to an open store, in chunks of frames."""
    import polars as pl

    from ..core.annot import AnnotationStore
    with AnnotationStore(ref.path) as src:
        for what, a, b in (("image size", src.image_shape, dst.image_shape), ("resolution", src.mpp, dst.mpp)):
            if a != b and not (what == "resolution" and a and b and abs(a - b) < 1e-9 * a):
                raise StoreError(f"{ref.path.name}: the sets differ in {what} ({a} and {b})")
        n_attr = src.get_scalar_attribute_names().height
        chunk = 100_000 if n_attr <= 50 else max(1000, 5_000_000 // n_attr)
        names = {r[0]: r[2] for r in src.get_groups().iter_rows()}
        for layer in sorted({k[0] for k in keys}):
            wanted = {g for ly, g in keys if ly == layer}
            dst.add_layer(layer)
            for g in sorted(x for x in wanted if x is not None):
                dst.add_group(g, layer)
            ids = src.get_object_ids_in_layer(src.get_layer_id(layer))
            for i in range(0, ids.size, chunk):
                part = ids[i:i + chunk]
                mem = (src.get_memberships(part)
                       .with_columns(pl.col("group_id").replace_strict(names, return_dtype=pl.String).alias("group"))
                       .filter(pl.col("group").is_in(list(wanted)))
                       .group_by("object_id").agg(pl.col("group").sort())
                       .sort("object_id"))
                for (groups,), rows in mem.with_columns(pl.col("group").list.join("\0").alias("key")) \
                        .partition_by("key", as_dict=True, maintain_order=True).items():
                    sub = rows["object_id"].to_numpy()
                    gdf = src.get_objects(sub, circles_as_disks=False)
                    data = None
                    if n_attr:
                        wide = src.get_scalar_data(gdf.index.to_numpy())
                        if wide.height:
                            data = (pl.DataFrame({"object_id": gdf.index.to_numpy()})
                                    .join(wide.with_columns(pl.col("object_id").cast(pl.Int64)),
                                          on="object_id", how="left", maintain_order="left")
                                    .drop("object_id"))
                    dst.add_objects(gdf, layer=layer, group=groups.split("\0"), data=data)


def compact(ref: StoreRef, policy: Policy, include_protected: bool = False) -> tuple[int, int]:
    """Return unused space inside the file to the disk; the content stays.
    Returns the sizes before and after."""
    from ..core.annot import AnnotationStore
    _guard(ref, policy, include_protected)
    before = ref.path.stat().st_size
    if unused(ref.path):
        with AnnotationStore(ref.path, mode="r+") as st:
            st.compact()
    return before, ref.path.stat().st_size


def unused(path: Path) -> int:
    """Bytes inside the file that hold nothing."""
    with reading(path) as con:
        return (con.execute("PRAGMA freelist_count").fetchone()[0]
                * con.execute("PRAGMA page_size").fetchone()[0])


def export_store(sel: Selection, out: Path, force: bool = False) -> Path:
    """Copy a store, or some of its groups, to a new file elsewhere."""
    if out.resolve() == sel.ref.path.resolve():
        raise StoreError(f"{out}: that is the store itself")
    if out.exists() and not force:
        raise StoreError(f"{out} exists already (--force)")
    counts, keys = _counts(sel.ref.path), _keys(sel)
    with _draft(sel.ref.path, out) as tmp:
        if keys != set(counts):
            _subset(tmp, keys, set(counts))
        _verify(tmp, {k: counts[k] for k in keys})
        for f in files_of(out):
            f.unlink()
        os.rename(tmp, out)
    return out
