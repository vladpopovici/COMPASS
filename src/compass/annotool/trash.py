# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Trash folders. Nothing is deleted at once: the file that an operation
removes or replaces is moved to ``.annot-trash/<run>/`` in the folder of the
store, with a ``manifest.json`` that says how to undo it. ``restore`` moves
files back, ``purge`` deletes them. One run of a command has the same
name in every folder it touched. Standard library only.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import json
import os
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from .stores import Policy, StoreError, StoreRef, check_free, files_of

TRASH = ".annot-trash"
MANIFEST = "manifest.json"


def signature(path: Path) -> list[int]:
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


class Batch:
    """What one run put into the trash of one folder.

    An entry has ``action``: ``removed`` (the store is in the trash),
    ``changed`` (the version before is) or ``created`` (nothing is; undoing
    deletes the new store); ``file``, the store's name; ``trashed``, its name
    in the trash; ``files``, other files moved along, as [path relative to the
    folder, name in the trash]; ``data``, what the project's Policy recorded;
    ``signature`` of the new version."""

    def __init__(self, folder: Path, manifest: dict):
        self.folder = folder            # the folder of the stores
        self.manifest = manifest

    @property
    def id(self) -> str:
        return self.manifest["id"]

    @property
    def path(self) -> Path:
        return self.folder / TRASH / self.id

    @property
    def entries(self) -> list[dict]:
        return self.manifest["entries"]

    @property
    def size(self) -> int:
        return sum(p.stat().st_size for p in self.path.iterdir() if p.name != MANIFEST)

    def save(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        tmp = self.path / (MANIFEST + ".new")
        tmp.write_text(json.dumps(self.manifest, indent=1))
        os.replace(tmp, self.path / MANIFEST)

    def ref(self, entry: dict) -> StoreRef:
        ref = StoreRef.of(self.folder / entry["file"])
        if ref is None:
            raise StoreError(f"{self.path / MANIFEST}: bad file name {entry['file']!r}")
        return ref

    def _free_name(self, name: str) -> str:
        used = {e.get("trashed") for e in self.entries} | {t for e in self.entries for _, t in e["files"]}
        k, out = 1, name
        while out in used or (self.path / out).exists():
            k += 1
            out = f"{k}~{name}"
        return out

    def take(self, ref: StoreRef, action: str, detail: str = "", policy: Policy | None = None) -> dict:
        """Move a store here (with what belongs to it, if it is removed).
        The manifest is written first, so an interrupted move can be undone."""
        entry = {"action": action, "file": ref.path.name, "trashed": self._free_name(ref.path.name),
                 "detail": detail, "files": [], "data": {}}
        self.entries.append(entry)
        extra = []
        if action == "removed" and policy is not None:
            entry["data"] = policy.extra_data(ref)
            for f in policy.extra_files(ref):
                name = self._free_name(f"extra~{len(entry['files'])}~{f.name}")
                entry["files"].append([os.path.relpath(f, self.folder), name])
                extra.append((f, name))
        self.save()
        for f in files_of(ref.path):
            os.rename(f, self.path / (entry["trashed"] + f.name[len(ref.path.name):]))
        for f, name in extra:
            shutil.move(f, self.path / name)
        return entry

    def created(self, ref: StoreRef, detail: str = "") -> None:
        self.entries.append({"action": "created", "file": ref.path.name, "trashed": None, "detail": detail,
                             "files": [], "data": {}, "signature": signature(ref.path)})
        self.save()

    # ---- undo --------------------------------------------------------------
    def restore(self, entry: dict, policy: Policy) -> str:
        """Undo one entry; returns what was done. Refuses if the store was
        changed after this run (undo the later run first)."""
        ref = self.ref(entry)
        now = ref.path.exists()
        if entry["action"] == "removed":
            if now:
                raise StoreError(f"{ref.path.name}: a store of this name exists again; rename or remove it first")
        elif entry["action"] == "changed" or now:
            if not now:
                raise StoreError(f"{ref.path.name}: removed since; restore that first")
            check_free(ref)
            if entry.get("signature") != signature(ref.path):
                raise StoreError(f"{ref.path.name}: changed since this run; undo the later change first")
        if entry["trashed"]:
            src = self.path / entry["trashed"]
            if not src.exists():
                raise StoreError(f"{ref.path.name}: not in the trash any more ({src})")
            for f in files_of(ref.path)[::-1]:
                if f != ref.path:
                    f.unlink()
            for f in files_of(src)[::-1]:       # companions first, the database last
                os.replace(f, f"{ref.path}{f.name[len(src.name):]}")
        else:
            for f in files_of(ref.path):
                f.unlink()
        for rel, name in entry["files"]:
            dst = self.folder / rel
            if (self.path / name).exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(self.path / name, dst)
        if entry["action"] == "removed":
            policy.restored(ref, entry["data"])
        self.entries.remove(entry)
        self.save()
        if not self.entries:
            self.purge()
        return {"removed": "back", "changed": "previous version back", "created": "deleted"}[entry["action"]]

    def purge(self) -> None:
        shutil.rmtree(self.path)
        try:
            self.path.parent.rmdir()
        except OSError:
            pass                        # other runs are still there


class Run:
    """The batches of one command, made when first needed."""

    def __init__(self, command: str = ""):
        self.command = command
        self.time = time.time()
        self.stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.time))
        self.batches: dict[Path, Batch] = {}

    @property
    def id(self) -> str:
        return self.stamp

    def batch(self, folder: Path) -> Batch:
        if folder not in self.batches:
            if not self.batches:
                k, base = 1, self.stamp
                while (folder / TRASH / self.stamp).exists():
                    k += 1
                    self.stamp = f"{base}-{k}"
            b = Batch(folder, {"version": 1, "id": self.stamp, "time": self.time,
                               "command": self.command, "entries": []})
            if b.path.exists():
                raise StoreError(f"{b.path} exists already; try again")
            self.batches[folder] = b
        return self.batches[folder]


def list_batches(folders: Iterable[Path]) -> list[Batch]:
    """The batches in the trash of the folders and their subfolders, oldest first."""
    out, seen = [], set()
    for top in folders:
        for root, dirs, _ in os.walk(top):
            if TRASH in dirs and Path(root).resolve() not in seen:
                seen.add(Path(root).resolve())
                for d in (Path(root) / TRASH).iterdir():
                    if (d / MANIFEST).is_file():
                        out.append(Batch(Path(root), json.loads((d / MANIFEST).read_text())))
            dirs[:] = [d for d in dirs if not d.startswith(".") and not d.endswith(".zarr")]
    return sorted(out, key=lambda b: (b.manifest["time"], b.id, str(b.folder)))


def restore(batches: Sequence[Batch], policy: Policy, wanted: Callable[[StoreRef], bool] = lambda r: True,
            report: Callable[[str], None] = print) -> list[str]:
    """Undo runs, the latest change first. Returns the errors."""
    errors = []
    for b in sorted(batches, key=lambda b: b.manifest["time"], reverse=True):
        for e in list(reversed(b.entries)):
            ref = b.ref(e)
            if not wanted(ref):
                continue
            try:
                report(f"{ref.path.name}: {b.restore(e, policy)}")
            except (StoreError, OSError) as x:
                errors.append(str(x))
    return errors
