# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Terminal browser of annotation stores (Textual).

Slides, sets, layers and groups form a tree. Mark with the space bar, then stage
operations on the marked groups; nothing is changed until they are applied
together, after a summary. Needs the extra ``annotool``.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import subprocess
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from rich.markup import escape
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Footer, Header, Input, Label, Select, Static, Tree
from textual.widgets.tree import TreeNode

from . import ops
from .cli import export_one, human
from .stores import (GroupInfo, GroupKey, Policy, Selection, StoreError, StoreRef, meta_lines,
                     read_groups, read_meta, selection)
from .trash import Run, list_batches, restore

#: a markable group: (store, group key)
Leaf = tuple[StoreRef, GroupKey]


@dataclass
class Item:
    """What a tree node stands for."""
    kind: str                           # slide, set, layer, group
    name: str
    folder: Path
    slide: str
    ref: StoreRef | None = None
    layer: str | None = None
    leaves: list[Leaf] = field(default_factory=list)
    n_objects: int = 0
    loaded: bool = True


@dataclass
class Staged:
    """An operation waiting to be applied."""
    kind: str                           # export, copy, rename, remove
    sels: list[Selection]
    to: str = ""
    level: str = ""                     # rename: set, layer, group
    merge: bool = False
    fmt: str = "geojson"
    coords: str | None = None

    ORDER = ("export", "copy", "rename", "remove")

    def text(self) -> str:
        what = "; ".join(f"{s.ref.slide} {s.ref.set or '-'}: {ops.describe(s, 3)}" for s in self.sels[:4])
        if len(self.sels) > 4:
            what += f"; and {len(self.sels) - 4} more sets"
        head = {"remove": "remove", "rename": f"rename {self.level} to {self.to!r}{' (merge)' if self.merge else ''}",
                "copy": f"copy to set {self.to!r}{' (merge)' if self.merge else ''}",
                "export": f"export {self.fmt} to {self.to}"}[self.kind]
        return f"{head}: {what}"


class Ask(ModalScreen[dict | None]):
    """A small form. ``fields``: (key, label, widget)."""
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title: str, fields: Sequence[tuple[str, str, Input | Checkbox | Select]] = (),
                 text: str = "", ok: str = "OK"):
        super().__init__()
        self.heading, self.fields, self.text, self.ok = title, fields, text, ok

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(escape(self.heading), id="heading")
            if self.text:
                with VerticalScroll(id="summary"):
                    yield Static(escape(self.text))
            for _, label, widget in self.fields:
                if not isinstance(widget, Checkbox):
                    yield Label(label)
                yield widget
            with Horizontal(id="buttons"):
                yield Button(self.ok, variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        (self.fields[0][2] if self.fields else self.query_one("#ok")).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self._finish() if event.button.id == "ok" else self.dismiss(None)

    def on_input_submitted(self) -> None:
        self._finish()

    def _finish(self) -> None:
        self.dismiss({k: w.value for k, _, w in self.fields})

    def action_cancel(self) -> None:
        self.dismiss(None)


class AnnotTree(Tree[Item]):
    BINDINGS = [
        Binding("space", "app.mark", "Mark", priority=True),
        Binding("right", "open", "Open", show=False),
        Binding("left", "close", "Close", show=False),
    ]

    def action_open(self) -> None:
        if (n := self.cursor_node) is not None:
            if n.allow_expand and not n.is_expanded:
                n.expand()
            else:
                self.action_cursor_down()

    def action_close(self) -> None:
        if (n := self.cursor_node) is not None:
            if n.allow_expand and n.is_expanded:
                n.collapse()
            elif n.parent is not None and not n.parent.is_root:
                self.move_cursor(n.parent)


class Browser(App[int]):
    TITLE = "Annotations"
    CSS = """
    #tree { width: 3fr; }
    #side { width: 2fr; border-left: solid $panel; }
    #info { height: 1fr; padding: 0 1; }
    #staged-box { height: auto; max-height: 40%; padding: 0 1; border-top: solid $panel; }
    Ask { align: center middle; }
    #dialog { width: 90; max-width: 95%; height: auto; max-height: 90%; padding: 1 2; background: $surface;
              border: thick $primary; }
    #heading { text-style: bold; margin-bottom: 1; }
    #summary { height: auto; max-height: 20; margin-bottom: 1; }
    #buttons { height: auto; margin-top: 1; }
    #buttons Button { margin-right: 2; }
    """
    BINDINGS = [
        Binding("d", "stage_remove", "Remove"),
        Binding("r", "stage_rename", "Rename"),
        Binding("c", "stage_copy", "Copy"),
        Binding("e", "stage_export", "Export"),
        Binding("v", "view", "Viewer"),
        Binding("u", "unstage", "Unstage"),
        Binding("w", "apply", "Apply"),
        Binding("z", "restore", "Undo last run"),
        Binding("q", "leave", "Quit"),
    ]

    def __init__(self, refs: Sequence[StoreRef], policy: Policy | None = None, include_protected: bool = False):
        super().__init__()
        self.policy = policy or Policy()
        self.include_protected = include_protected
        self.by_slide: dict[tuple[Path, str], list[StoreRef]] = defaultdict(list)
        for r in sorted(refs):
            self.by_slide[(r.path.parent, r.slide)].append(r)
        self.marked: set[Leaf] = set()
        self.staged: list[Staged] = []
        self.busy = False

    # ---- layout ------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            tree: AnnotTree = AnnotTree("slides", id="tree")
            tree.show_root = False
            yield tree
            with Vertical(id="side"):
                with VerticalScroll(id="info"):
                    yield Static(id="info-text")
                with VerticalScroll(id="staged-box"):
                    yield Static(id="staged")
        yield Footer()

    def on_mount(self) -> None:
        n = len(self.by_slide)
        self.sub_title = f"{n} slides" if n != 1 else next(iter(self.by_slide))[1]
        tree = self.tree
        for (folder, slide), refs in self.by_slide.items():
            item = Item("slide", slide, folder, slide, loaded=False)
            node = tree.root.add(self._label(item), item)
            if n == 1:
                self._load(node)
                node.expand()
        tree.root.expand()
        tree.focus()
        self._show_staged()

    @property
    def tree(self) -> AnnotTree:
        return self.query_one("#tree", AnnotTree)

    # ---- tree ----------------------------------------------------------------
    def _load(self, node: TreeNode[Item]) -> None:
        """Read the stores of a slide (group names and counts only)."""
        item = node.data
        if item is None or item.loaded:
            return
        node.remove_children()
        item.leaves.clear()
        for ref in self.by_slide[(item.folder, item.slide)]:
            try:
                groups = read_groups(ref.path)
            except StoreError as e:
                self.notify(escape(str(e)), severity="error")
                continue
            self._add_set(node, ref, groups)
            item.leaves += [(ref, g.key) for g in groups]
        item.loaded = True

    def _add_set(self, parent: TreeNode[Item], ref: StoreRef, groups: list[GroupInfo]) -> None:
        def item(kind: str, name: str, gs: list[GroupInfo], layer: str | None = None) -> Item:
            return Item(kind, name, ref.path.parent, ref.slide, ref, layer, [(ref, g.key) for g in gs],
                        sum(g.n_objects for g in gs))
        it = item("set", ref.set or "(unnamed set)", groups)
        node = parent.add(self._label(it), it)
        layers: dict[str, list[GroupInfo]] = defaultdict(list)
        for g in groups:
            layers[g.layer].append(g)
        for layer, gs in layers.items():
            it = item("layer", layer, gs, layer)
            sub = node.add(self._label(it), it)
            for g in gs:
                if g.group is not None:
                    it = item("group", g.group, [g], layer)
                    sub.add_leaf(self._label(it), it)

    def _label(self, it: Item) -> Text:
        n = sum(x in self.marked for x in it.leaves)
        box = "[x]" if n and n == len(it.leaves) else "[-]" if n else "[ ]"
        t = Text.assemble((box, "bold green" if n else "dim"), " ", (it.name, "bold" if it.kind == "slide" else ""))
        if it.kind == "slide":
            t.append(f"  {len(self.by_slide[(it.folder, it.slide)])} sets", "dim")
            return t
        assert it.ref is not None
        if any(s.kind == "remove" and self._leaves(s.sels).issuperset(it.leaves) for s in self.staged) and it.leaves:
            t.stylize("strike red", len(box) + 1)
        t.append(f"  {it.n_objects:,} objects", "dim")
        if it.kind == "set":
            t.append(f"  {human(it.ref.size) if it.ref.path.exists() else 'gone'}", "dim")
            if self.policy.is_protected(it.ref):
                t.append("  protected", "yellow")
        return t

    def _relabel(self) -> None:
        stack = list(self.tree.root.children)
        while stack:
            n = stack.pop()
            if n.data is not None:
                n.set_label(self._label(n.data))
            stack += n.children

    def on_tree_node_expanded(self, event: Tree.NodeExpanded[Item]) -> None:
        self._load(event.node)
        if event.node.data is not None:
            event.node.set_label(self._label(event.node.data))

    def on_tree_node_highlighted(self, event: Tree.NodeHighlighted[Item]) -> None:
        self._show_info(event.node.data)

    def _show_info(self, it: Item | None) -> None:
        out = self.query_one("#info-text", Static)
        if it is None:
            out.update("")
        elif it.ref is None:
            out.update(escape(f"{it.slide}\n{it.folder}"))
        else:
            try:
                lines = meta_lines(read_meta(it.ref.path))
            except StoreError as e:
                lines = [str(e)]
            out.update(escape("\n".join([it.ref.path.name, *lines])))

    # ---- marking -------------------------------------------------------------
    def action_mark(self) -> None:
        node = self.tree.cursor_node
        if node is None or node.data is None or self.busy:
            return
        self._load(node)
        leaves = set(node.data.leaves)
        if leaves <= self.marked:
            self.marked -= leaves
        else:
            self.marked |= leaves
        self._relabel()

    def _selections(self) -> list[Selection]:
        """What is marked, or else the node under the cursor."""
        leaves = set(self.marked)
        node = self.tree.cursor_node
        if not leaves and node is not None and node.data is not None:
            self._load(node)
            leaves = set(node.data.leaves)
        per: dict[StoreRef, set[GroupKey]] = defaultdict(set)
        for ref, key in leaves:
            per[ref].add(key)
        return [selection(ref, keys) for ref, keys in sorted(per.items())]

    @staticmethod
    def _leaves(sels: Sequence[Selection]) -> set[Leaf]:
        return {(s.ref, k) for s in sels for k in (s.groups or ops._keys(s))}

    # ---- staging --------------------------------------------------------------
    def _picked(self, changes: bool) -> list[Selection] | None:
        if self.busy:
            return None
        try:
            sels = self._selections()
        except StoreError as e:
            self.notify(escape(str(e)), severity="error")
            return None
        if not sels:
            self.notify("Nothing is marked")
            return None
        if changes:
            held = sorted({s.ref.set for s in sels if self.policy.is_protected(s.ref)})
            if held and not self.include_protected:
                self.notify(f"Protected: {escape(', '.join(held))}. Start with --include-protected to change them.",
                            severity="warning")
                return None
            mine = self._leaves(sels)
            for st in self.staged:
                if st.kind in ("rename", "remove") and (
                        mine & self._leaves(st.sels)
                        or st.kind == "rename" and {s.ref for s in sels} & {s.ref for s in st.sels}):
                    self.notify("Another change of these is staged already; apply or unstage it first",
                                severity="warning")
                    return None
        return sels

    def _stage(self, op: Staged) -> None:
        self.staged.append(op)
        self.marked.clear()
        self._relabel()
        self._show_staged()

    def _show_staged(self) -> None:
        lines = [f"{i}. {s.text()}" for i, s in enumerate(self.staged, 1)]
        self.query_one("#staged", Static).update(escape("\n".join(
            ["Staged (w applies, u takes the last one back):", *lines] if lines else ["Nothing staged"])))

    def action_unstage(self) -> None:
        if self.staged and not self.busy:
            self.staged.pop()
            self._relabel()
            self._show_staged()

    def action_stage_remove(self) -> None:
        if sels := self._picked(True):
            self._stage(Staged("remove", sels))

    def action_stage_rename(self) -> None:
        sels = self._picked(True)
        if not sels:
            return
        if any(st.kind == "remove" and {s.ref for s in sels} & {s.ref for s in st.sels} for st in self.staged):
            self.notify("A removal in the same set is staged; apply it first", severity="warning")
            return
        node = self.tree.cursor_node
        level = "group"
        if all(s.whole for s in sels):
            level = "set"
        if not self.marked and node is not None and node.data is not None:
            level = node.data.kind          # the cursor says which level is meant
        elif level == "group" and all(self._whole_layers(s) for s in sels):
            level = "layer"
        if level == "slide":
            self.notify("Mark sets, layers or groups to rename", severity="warning")
            return
        if level != "set":                  # name the groups even if they are all of the store
            sels = [Selection(s.ref, frozenset(ops._keys(s))) for s in sels]
        old = node.data.name if node is not None and node.data is not None and node.data.kind == level else ""
        fields: list = [("to", f"New {level} name", Input(old))]
        if level == "group":
            fields.append(("merge", "", Checkbox("merge into one group if there are several")))

        def done(v: dict | None) -> None:
            if v and v["to"].strip():
                self._stage(Staged("rename", sels, v["to"].strip(), level, v.get("merge", False)))
        self.push_screen(Ask(f"Rename {level}", fields, "\n".join(
            f"{s.ref.path.name}: {ops.describe(s)}" for s in sels)), done)

    @staticmethod
    def _whole_layers(s: Selection) -> bool:
        keys = ops._keys(s)
        layers = {k[0] for k in keys}
        return len(layers) == 1 and {g.key for g in read_groups(s.ref.path) if g.layer in layers} == keys

    def action_stage_copy(self) -> None:
        sels = self._picked(False)
        if not sels:
            return

        def done(v: dict | None) -> None:
            if not v or not v["to"].strip():
                return
            to = v["to"].strip()
            try:
                targets = {s.ref.sibling(to) for s in sels}
            except StoreError as e:
                self.notify(escape(str(e)), severity="error")
                return
            if any(self.policy.is_protected(t) for t in targets) and not self.include_protected:
                self.notify(f"Set {escape(to)} is protected", severity="warning")
            elif targets & {s.ref for st in self.staged for s in st.sels if st.kind in ("rename", "remove")}:
                self.notify("A change of the target set is staged; apply it first", severity="warning")
            else:
                self._stage(Staged("copy", sels, to, merge=v["merge"]))
        self.push_screen(Ask("Copy into another set of the slide", [
            ("to", "Set (made if it does not exist)", Input()),
            ("merge", "", Checkbox("add to groups that are already there"))]), done)

    def action_stage_export(self) -> None:
        sels = self._picked(False)
        if not sels:
            return

        def done(v: dict | None) -> None:
            if v and v["to"].strip():
                self._stage(Staged("export", sels, str(Path(v["to"].strip()).expanduser()), fmt=v["fmt"],
                                   coords=v["coords"]))
        self.push_screen(Ask("Export", [
            ("to", "Folder", Input(str(self.policy.export_dir))),
            ("fmt", "Format", Select([("GeoJSON for QuPath", "geojson"), ("annotation store", "sqlite")],
                                     value="geojson", allow_blank=False)),
            ("coords", "Coordinates (GeoJSON)", Select(
                [("QuPath's view of the source slide", "qupath"), ("whole source slide", "source"),
                 ("pyramid, as stored", "pyramid")],
                value=self.policy.default_coords, allow_blank=False))]), done)

    # ---- applying ---------------------------------------------------------------
    def action_apply(self) -> None:
        if self.busy:
            return
        if not self.staged:
            self.notify("Nothing is staged")
            return
        todo = sorted(self.staged, key=lambda s: Staged.ORDER.index(s.kind))
        text = "\n".join(f"{i}. {s.text()}" for i, s in enumerate(todo, 1))

        def done(v: dict | None) -> None:
            if v is not None:
                self.busy = True
                self.sub_title = "working..."
                self._apply(todo)
        self.push_screen(Ask("Apply these changes?", text=text +
                             "\n\nWhat is removed or replaced goes to the trash.", ok="Apply"), done)

    @work(thread=True)
    def _apply(self, todo: list[Staged]) -> None:
        run = Run(f"{self.policy.prog} browse")
        errors: list[str] = []
        failed: set[StoreRef] = set()
        for op in todo:
            for s in op.sels:
                if op.kind == "remove" and s.ref in failed:
                    errors.append(f"{s.ref.path.name}: not removed, because its copy or export failed")
                    continue
                try:
                    self._one(op, s, run)
                except (StoreError, OSError, ValueError) as e:
                    errors.append(str(e))
                    failed.add(s.ref)
                self.call_from_thread(self._progress, f"{op.kind}: {s.ref.path.name}")
        self.call_from_thread(self._applied, run, errors)

    def _one(self, op: Staged, s: Selection, run: Run) -> None:
        p, prot = self.policy, self.include_protected
        if op.kind == "remove":
            ops.remove(s, run, p, prot)
        elif op.kind == "copy":
            ops.copy(s, op.to, run, p, op.merge, prot)
        elif op.kind == "export":
            out = Path(op.to)
            p.check_output(out)
            out.mkdir(parents=True, exist_ok=True)
            export_one(s, out, op.fmt, p, op.coords)
        elif op.level == "set":
            ops.rename_set(s.ref, op.to, p, prot)
        elif op.level == "layer":
            for layer in {k[0] for k in ops._keys(s)}:
                ops.rename_layer(s.ref, layer, op.to, p, prot)
        else:
            ops.rename_groups(s, op.to, run, p, op.merge, prot)

    def _progress(self, text: str) -> None:
        self.sub_title = f"working: {text}"

    def _applied(self, run: Run, errors: list[str]) -> None:
        self.busy = False
        self.staged.clear()
        self.marked.clear()
        self._refresh()
        done = f"Done. In the trash as {run.id} (z undoes it)." if run.batches else "Done."
        self.sub_title = done
        if errors:
            self.push_screen(Ask(f"{len(errors)} failed; the rest is done", text="\n".join(errors)))
        else:
            self.notify(done)

    def _refresh(self) -> None:
        """Read again what is on disk, keeping the opened nodes open."""
        from .stores import _in_dir
        tree = self.tree

        def key(n: TreeNode[Item]) -> tuple:
            it = n.data
            return (it.kind, it.folder, it.slide, it.ref, it.layer)
        opened, stack = set(), list(tree.root.children)
        while stack:
            n = stack.pop()
            if n.is_expanded:
                opened.add(key(n))
            stack += n.children
        cache: dict[Path, list[StoreRef]] = {}
        for node in list(tree.root.children):
            it = node.data
            if it.folder not in cache:
                cache[it.folder] = [r for r in _in_dir(it.folder) if r.path.parent == it.folder]
            self.by_slide[(it.folder, it.slide)] = sorted(r for r in cache[it.folder] if r.slide == it.slide)
            if it.loaded:
                it.loaded = False
                self._load(node)
                for s in node.children:
                    if key(s) in opened:
                        s.expand()
                    for ly in s.children:
                        if key(ly) in opened:
                            ly.expand()
        self._relabel()
        self._show_staged()
        self._show_info(tree.cursor_node.data if tree.cursor_node else None)

    def action_restore(self) -> None:
        if self.busy:
            return
        folders = sorted({f for f, _ in self.by_slide})
        batches = [b for b in list_batches(folders) if b.folder in folders]
        if not batches:
            self.notify("The trash is empty")
            return
        last = [b for b in batches if b.id == batches[-1].id]
        text = "\n".join(f"{e['file']}: {e['action']}, {e['detail']}" for b in last for e in b.entries)

        def done(v: dict | None) -> None:
            if v is None:
                return
            errors = restore(last, self.policy, report=lambda _: None)
            self.staged.clear()
            self.marked.clear()
            self._refresh()
            if errors:
                self.push_screen(Ask("Not everything could be undone", text="\n".join(errors)))
            else:
                self.notify("Undone")
        self.push_screen(Ask(f"Undo run {last[0].id}?", text=text, ok="Undo"), done)

    # ---- viewer, quit ------------------------------------------------------------
    def action_view(self) -> None:
        sels = self._picked(False)
        if not sels:
            return
        if len({(s.ref.path.parent, s.ref.slide) for s in sels}) > 1:
            self.notify("Mark sets of one slide only", severity="warning")
            return
        cmd = self.policy.viewer([s.ref for s in sels])
        if cmd is None:
            self.notify("The slide's image is not known here", severity="warning")
            return
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        self.notify("Opening the viewer")

    def action_leave(self) -> None:
        if self.busy:
            self.notify("Still working")
        elif self.staged:
            self.push_screen(Ask("Quit without applying the staged changes?", ok="Quit"),
                             lambda v: self.exit(0) if v is not None else None)
        else:
            self.exit(0)


def run_browser(refs: Sequence[StoreRef], policy: Policy, include_protected: bool = False) -> int:
    Browser(refs, policy, include_protected).run()
    return 0
