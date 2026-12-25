"""The terminal browser, driven without a terminal."""

import asyncio

import pytest

pytest.importorskip("textual")

from compass.annotool import Policy, find_stores
from compass.annotool.browse import Browser
from compass.annotool.trash import list_batches

from .test_annotool import ALL, counts, files, make


@pytest.fixture
def tree(tmp_path):
    for s in ("S-01", "S-02"):
        make(tmp_path, s, "seg1")
    make(tmp_path, "S-01", "expert")
    return tmp_path


class Guarded(Policy):
    protected = ("expert",)


def drive(app, steps):
    async def go():
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            await steps(pilot)
    asyncio.run(go())


async def settle(app, pilot):
    await app.workers.wait_for_complete()
    await pilot.pause()


async def to(app, pilot, *names):
    """Put the cursor on the node with these names, from the top level down."""
    nodes = app.tree.root.children
    for i, name in enumerate(names):
        node = next(n for n in nodes if n.data.name == name)
        if i < len(names) - 1 and not node.is_expanded:
            node.expand()
            await pilot.pause()
        nodes = node.children
    app.tree.move_cursor(node)
    await pilot.pause()
    return node


def test_remove_groups_then_undo(tree):
    app = Browser(find_stores([tree / "S-01"]), Guarded())

    async def steps(pilot):
        await to(app, pilot, "S-01", "seg1", "cells", "test")
        await pilot.press("space")
        assert len(app.marked) == 1
        await pilot.press("d")
        assert len(app.staged) == 1 and not app.marked
        assert counts(tree / "S-01.seg1.ann.sqlite") == ALL     # only staged
        await pilot.press("w")
        await pilot.pause()
        await pilot.press("enter")                              # Apply has the focus
        await settle(app, pilot)
        assert ("cells", "test") not in counts(tree / "S-01.seg1.ann.sqlite")
        assert not app.staged
        await pilot.press("z")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert counts(tree / "S-01.seg1.ann.sqlite") == ALL
        assert not list_batches([tree])
    drive(app, steps)


def test_marks_of_parents(tree):
    app = Browser(find_stores([tree]), Guarded())

    async def steps(pilot):
        node = await to(app, pilot, "S-02")
        await pilot.press("space")                              # loads the closed slide
        assert len(app.marked) == 4 and "[x]" in node.label.plain
        await to(app, pilot, "S-02", "seg1", "regions", "tumor")
        await pilot.press("space")
        assert len(app.marked) == 3 and "[-]" in node.label.plain
    drive(app, steps)


def test_protected_and_overlap(tree):
    app = Browser(find_stores([tree / "S-01"]), Guarded())

    async def steps(pilot):
        await to(app, pilot, "S-01", "expert")
        await pilot.press("d")
        assert not app.staged
        await to(app, pilot, "S-01", "seg1")
        await pilot.press("d")
        await pilot.press("d")                                  # the same again
        assert len(app.staged) == 1
        await pilot.press("u")
        assert not app.staged
    drive(app, steps)


def test_copy_rename_and_remove_together(tree):
    app = Browser(find_stores([tree / "S-01"]), Guarded())

    async def steps(pilot):
        await to(app, pilot, "S-01", "seg1", "cells", "lymph")
        await pilot.press("c")
        await pilot.pause()
        await pilot.press(*"best", "enter")
        await pilot.pause()
        await to(app, pilot, "S-01", "seg1")
        await pilot.press("d")
        assert [s.kind for s in app.staged] == ["copy", "remove"]
        await pilot.press("w")
        await pilot.pause()
        await pilot.press("enter")
        await settle(app, pilot)
        assert files(tree) == ["S-01.best.ann.sqlite", "S-01.expert.ann.sqlite", "S-02.seg1.ann.sqlite"]
        await to(app, pilot, "S-01", "best", "cells", "lymph")
        await pilot.press("r")
        await pilot.pause()
        for _ in "lymph":
            await pilot.press("backspace")
        await pilot.press(*"kept", "enter")
        await pilot.pause()
        await pilot.press("w")
        await pilot.pause()
        await pilot.press("enter")
        await settle(app, pilot)
        assert counts(tree / "S-01.best.ann.sqlite") == {("cells", "kept"): 30}
    drive(app, steps)


def test_failed_copy_keeps_the_source(tree):
    """Copy the good part, remove the rest: if the copy fails, nothing goes."""
    make(tree, "S-01", "best")
    app = Browser(find_stores([tree / "S-01"]), Guarded())

    async def steps(pilot):
        await to(app, pilot, "S-01", "seg1", "cells", "lymph")
        await pilot.press("c")
        await pilot.pause()
        await pilot.press(*"best", "enter")                     # has the group already
        await pilot.pause()
        await to(app, pilot, "S-01", "seg1")
        await pilot.press("d", "w")
        await pilot.pause()
        await pilot.press("enter")
        await settle(app, pilot)
        assert counts(tree / "S-01.seg1.ann.sqlite") == ALL
    drive(app, steps)


def test_quit_asks_when_something_is_staged(tree):
    app = Browser(find_stores([tree]), Guarded())

    async def steps(pilot):
        await to(app, pilot, "S-02")
        await pilot.press("d", "q")
        await pilot.pause()
        assert len(app.screen_stack) == 2
        await pilot.press("escape", "u", "q")
        await pilot.pause()
    drive(app, steps)
    assert app.return_value == 0
