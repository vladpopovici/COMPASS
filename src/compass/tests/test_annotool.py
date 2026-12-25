"""compass.annotool: finding, selecting and changing annotation stores."""

import json
import os
import sqlite3
import subprocess
import sys
import time

import geopandas as gpd
import numpy as np
import pytest
import shapely

from compass.annotool import Policy, Selection, StoreBusy, StoreError, StoreRef, find_stores, select
from compass.annotool import ops
from compass.annotool.cli import main
from compass.annotool.stores import check_free, read_groups, read_meta
from compass.annotool.trash import TRASH, Run, list_batches
from compass.core.annot import AnnotationStore, Circle, Point, Polygon


def box(x, y, w=10):
    return Polygon([(x, y), (x + w, y), (x + w, y + w), (x, y + w)])


def make(path, slide, name, n=30):
    """layer regions: tumor (2), test (1, plus one tumor object); layer cells: test (n), lymph (n)"""
    with AnnotationStore(path / f"{slide}.{name}.ann.sqlite", mode="w") as st:
        st.set_meta(slide_id=slide, annotation_set=name, image_width=1000, image_height=800, mpp=0.5)
        ids = st.add_objects([box(0, 0), box(50, 50)], "regions", "tumor", [{"area": 100.0}, None])
        st.add_objects([Circle((200, 200), 20, name="c")], "regions", "test")
        st.add_to_group(ids[:1], "test", "regions")
        for g in ("test", "lymph"):
            pts = gpd.GeoDataFrame({"name": [f"{g}{i}" for i in range(n)]},
                                   geometry=shapely.points(np.arange(n) * 3.0, np.arange(n) * 2.0))
            st.add_objects(pts, "cells", g, [{"CD3": float(i), "CD8": 0.5} if i % 2 else None for i in range(n)])
        st.remove_layer("base")


@pytest.fixture
def tree(tmp_path):
    d = tmp_path / "ann" / "c1"
    d.mkdir(parents=True)
    for s in ("S-01", "S-02", "S-10"):
        make(d, s, "seg1")
    make(d, "S-01", "expert")
    return d


def counts(path):
    return {g.key: g.n_objects for g in read_groups(path)}


ALL = {("regions", "tumor"): 2, ("regions", "test"): 2, ("cells", "test"): 30, ("cells", "lymph"): 30}


def files(d):
    return sorted(p.name for p in d.iterdir() if p.is_file())


def ref(d, name):
    return StoreRef.of(d / f"{name}.ann.sqlite")


# ---- names and selection -----------------------------------------------------
def test_names():
    r = StoreRef.of("/x/A.1.seg-2.ann.sqlite")
    assert (r.slide, r.set) == ("A.1", "seg-2")
    assert StoreRef.of("/x/demo.ann.sqlite").set == ""
    assert StoreRef.of("/x/.A.seg.ann.sqlite.tmp") is None and StoreRef.of("/x/.A.seg.ann.sqlite") is None
    with pytest.raises(StoreError):
        r.sibling("a/b")


def test_find(tree):
    names = lambda *p, **k: [r.path.name for r in find_stores(p, **k)]
    assert len(names(tree.parent)) == 4                         # subfolders too
    assert names(f"{tree}/S-0*") == ["S-01.expert.ann.sqlite", "S-01.seg1.ann.sqlite", "S-02.seg1.ann.sqlite"]
    assert names("S-10", default_dirs=[tree]) == ["S-10.seg1.ann.sqlite"]
    assert names(tree / "S-02.seg1.ann.sqlite", tree / "S-02.seg1.ann.sqlite-wal") == ["S-02.seg1.ann.sqlite"]
    with pytest.raises(StoreError, match="S-1'"):
        names(f"{tree}/S-1")                                    # not a prefix match


def test_select(tree):
    refs = find_stores([tree])
    assert all(s.whole for s in select(refs, ["seg*"])) and len(select(refs, ["seg*"])) == 3
    s = select(refs, ["seg1"], groups=["te*"])[0]
    assert s.groups == {("regions", "test"), ("cells", "test")}
    assert select(refs, layers=["cells"], groups=["test"])[0].groups == {("cells", "test")}
    assert select(refs, layers=["*"])[0].whole
    assert select(refs, groups=["nope"]) == []


def test_listing_leaves_no_files(tree, capsys):
    before = files(tree)
    assert main(["ls", str(tree), "--groups"]) == 0 and main(["info", str(tree)]) == 0
    assert files(tree) == before


# ---- remove and restore ----------------------------------------------------------
def test_dry_run(tree, capsys):
    before = {p: p.read_bytes() for p in tree.iterdir()}
    assert main(["rm", f"{tree}/S-0*", "--group", "test*"]) == 0
    assert "add --yes" in capsys.readouterr().out
    assert {p: p.read_bytes() for p in tree.iterdir()} == before


def test_remove_groups_and_restore(tree, capsys):
    orig = (tree / "S-01.seg1.ann.sqlite").read_bytes()
    assert main(["rm", f"{tree}/S-0*", "--set", "seg*", "--group", "test*", "--yes"]) == 0
    want = {("regions", "tumor"): 2, ("cells", "lymph"): 30}
    assert counts(tree / "S-01.seg1.ann.sqlite") == counts(tree / "S-02.seg1.ann.sqlite") == want
    assert counts(tree / "S-10.seg1.ann.sqlite") == counts(tree / "S-01.expert.ann.sqlite") == ALL
    with AnnotationStore(tree / "S-01.seg1.ann.sqlite") as st:
        assert len(st) == 32                                    # the tumor object also in "test" is kept
        assert st.get_scalar_dicts([0]) == {0: {"area": 100.0}}
        assert st._conn.execute("PRAGMA freelist_count").fetchone()[0] == 0
        assert st._conn.execute("SELECT COUNT(*) FROM objects_rtree").fetchone()[0] == 32
    assert len(list_batches([tree])[0].entries) == 2
    assert main(["restore", "last", str(tree)]) == 0            # dry run
    assert counts(tree / "S-01.seg1.ann.sqlite") == want
    assert main(["restore", "last", str(tree), "--yes"]) == 0
    assert (tree / "S-01.seg1.ann.sqlite").read_bytes() == orig
    assert not (tree / TRASH).exists()


def test_layer_left_empty_goes(tree):
    assert main(["rm", str(tree / "S-02.seg1.ann.sqlite"), "--layer", "cells", "--yes"]) == 0
    with AnnotationStore(tree / "S-02.seg1.ann.sqlite") as st:
        assert st.get_layer_names() == ["regions"]


def test_remove_set_and_purge(tree, capsys):
    assert main(["rm", str(tree), "--set", "seg1", "--yes"]) == 0
    assert files(tree) == ["S-01.expert.ann.sqlite"]
    run = list_batches([tree])[0].id
    assert main(["restore", run, str(tree), "--slide", "S-10", "--yes"]) == 0      # part of a run
    assert files(tree) == ["S-01.expert.ann.sqlite", "S-10.seg1.ann.sqlite"]
    assert main(["purge", run, "--dir", str(tree)]) == 0 and (tree / TRASH).exists()
    assert main(["purge", "--older-than", "1", "--dir", str(tree), "--yes"]) == 0 and (tree / TRASH).exists()
    assert main(["purge", run, "--dir", str(tree), "--yes"]) == 0
    assert not (tree / TRASH).exists()
    assert files(tree) == ["S-01.expert.ann.sqlite", "S-10.seg1.ann.sqlite"]


def test_removing_every_group_removes_the_store(tree):
    main(["rm", str(tree), "--set", "expert", "--layer", "*", "--yes"])
    assert "S-01.expert.ann.sqlite" not in files(tree)


def test_hint_for_a_set(tree, capsys):
    assert main(["rm", str(tree), "--group", "exp*", "--yes"]) == 0
    assert "use --set" in capsys.readouterr().out


def test_restore_refuses_over_later_changes(tree, capsys):
    p = tree / "S-02.seg1.ann.sqlite"
    main(["rm", str(p), "--layer", "cells", "--yes"])
    first = list_batches([tree])[0].id
    main(["rm", str(p), "--group", "tumor", "--yes"])
    assert len({b.id for b in list_batches([tree])}) == 2       # also within the same second
    assert main(["restore", first, str(tree), "--yes"]) == 1
    assert "undo the later change first" in capsys.readouterr().err
    assert main(["restore", "last", str(tree), "--yes"]) == 0
    assert main(["restore", first, str(tree), "--yes"]) == 0
    assert counts(p) == ALL


def test_restore_refuses_if_the_name_is_taken(tree, capsys):
    p = tree / "S-02.seg1.ann.sqlite"
    main(["rm", str(p), "--set", "*", "--yes"])
    make(tree, "S-02", "seg1", n=3)
    assert main(["restore", "last", str(tree), "--yes"]) == 1
    assert counts(p)[("cells", "test")] == 3


# ---- stores in use ------------------------------------------------------------------
def test_store_being_written(tree):
    r = ref(tree, "S-01.seg1")
    tmp = tree / ".S-01.seg1.ann.sqlite.tmp"
    tmp.write_bytes(b"x")
    with pytest.raises(StoreBusy, match="being written"):
        check_free(r)
    assert main(["rm", str(r.path), "--set", "*", "--yes"]) == 1 and r.path.exists()
    old = time.time() - 7200
    os.utime(tmp, (old, old))
    check_free(r)                                               # a leftover


def test_locked_store_and_open_reader(tree):
    r = ref(tree, "S-01.seg1")
    con = sqlite3.connect(r.path, isolation_level=None)
    con.execute("BEGIN IMMEDIATE")
    with pytest.raises(StoreBusy):
        check_free(r)
    con.execute("ROLLBACK")
    con.close()
    with AnnotationStore(r.path) as viewer:                     # an idle viewer is no obstacle
        assert main(["rm", str(r.path), "--layer", "cells", "--yes"]) == 0
        assert viewer.n_objects == 63                           # and keeps the version it opened
    assert sum(counts(r.path).values()) == 4


def test_wal_content_is_not_lost(tree):
    """Changes still in the write-ahead log (a program that was killed)."""
    p = tree / "S-01.seg1.ann.sqlite"
    code = ("import os,sys;from compass.core.annot import *;s=AnnotationStore(sys.argv[1],mode='r+');"
            "s.add_object(Point((1,1)),'late','late');os._exit(0)")
    subprocess.run([sys.executable, "-c", code, str(p)], check=True)
    assert (tree / (p.name + "-wal")).stat().st_size > 0
    assert counts(p)[("late", "late")] == 1
    main(["rm", str(p), "--layer", "cells", "--yes"])
    assert counts(p)[("late", "late")] == 1


def test_failed_edit_changes_nothing(tree, monkeypatch):
    r = ref(tree, "S-01.seg1")
    before = r.path.read_bytes()
    monkeypatch.setattr(ops, "_drop", lambda st, keys: None)    # an edit that does not do its work
    with pytest.raises(StoreError, match="not changed"):
        ops.remove(Selection(r, frozenset({("cells", "test")})), Run(), Policy())
    assert r.path.read_bytes() == before and files(tree) == sorted({p.name for p in tree.iterdir() if p.is_file()})
    assert not any(f.startswith(".") for f in files(tree)) and not (tree / TRASH).exists()


# ---- protected sets and what belongs to a store ----------------------------------------
class Project(Policy):
    protected = ("expert",)

    def __init__(self, d):
        self.d, self.log = d, []

    def dirs(self):
        return [self.d]

    def extra_files(self, r):
        return [p for p in [self.d.parent / "qc" / f"{r.slide}.{r.set}.png"] if p.exists()]

    def extra_data(self, r):
        return {"rows": [1, 2]}

    def removed(self, r, data):
        self.log.append(("removed", r.slide, data))

    def restored(self, r, data):
        self.log.append(("restored", r.slide, data))

    def renamed(self, a, b):
        self.log.append(("renamed", a.set, b.set))


def test_policy(tree, capsys):
    pol = Project(tree)
    qc = tree.parent / "qc" / "S-01.seg1.png"
    qc.parent.mkdir()
    qc.write_bytes(b"png")
    assert main(["rm", "S-01", "--set", "*", "--yes"], pol) == 0
    assert files(tree) == ["S-01.expert.ann.sqlite", "S-02.seg1.ann.sqlite", "S-10.seg1.ann.sqlite"]
    assert "protected, left alone" in capsys.readouterr().out and not qc.exists()
    assert main(["restore", "last", "--yes"], pol) == 0
    assert qc.read_bytes() == b"png"
    assert pol.log == [("removed", "S-01", {"rows": [1, 2]}), ("restored", "S-01", {"rows": [1, 2]})]
    # protected as a target, too
    assert main(["copy", "S-01", "--set", "seg1", "--to", "expert", "--merge", "--yes"], pol) == 1
    assert main(["rename", "S-10", "--set", "seg1", "--to", "expert", "--yes"], pol) == 1
    assert counts(tree / "S-01.expert.ann.sqlite") == ALL
    assert main(["rm", "S-01", "--set", "expert", "--include-protected", "--yes"], pol) == 0
    assert "S-01.expert.ann.sqlite" not in files(tree)


# ---- rename, merge, copy, compact ---------------------------------------------------------
def test_rename_set(tree):
    pol = Project(tree)
    assert main(["rename", "S-0*", "--set", "seg1", "--to", "good", "--yes"], pol) == 0
    assert files(tree) == ["S-01.expert.ann.sqlite", "S-01.good.ann.sqlite", "S-02.good.ann.sqlite",
                           "S-10.seg1.ann.sqlite"]
    assert read_meta(tree / "S-01.good.ann.sqlite")["annotation_set"] == "good"
    assert pol.log == [("renamed", "seg1", "good")] * 2
    make(tree, "S-01", "seg1")
    assert main(["rename", "S-01", "--set", "seg1", "--to", "good", "--yes"], pol) == 1     # taken


def test_rename_layer_and_group(tree, capsys):
    p = tree / "S-01.seg1.ann.sqlite"
    assert main(["rename", str(p), "--layer", "cells", "--to", "nuclei", "--yes"]) == 0
    assert main(["rename", str(p), "--layer", "nuclei", "--to", "regions", "--yes"]) == 1
    assert main(["rename", str(p), "--group", "lymph", "--to", "lymphocyte", "--yes"]) == 0
    assert counts(p) == {("regions", "tumor"): 2, ("regions", "test"): 2, ("nuclei", "test"): 30,
                         ("nuclei", "lymphocyte"): 30}


def test_merge_groups(tree, capsys):
    p = tree / "S-01.seg1.ann.sqlite"
    args = ["rename", str(p), "--group", "tumor", "--to", "test", "--yes"]
    assert main(args) == 1 and "--merge" in capsys.readouterr().err
    assert counts(p) == ALL
    assert main([*args, "--merge"]) == 0
    assert counts(p) == {("regions", "test"): 3, ("cells", "test"): 30, ("cells", "lymph"): 30}
    assert main(["restore", "last", str(tree), "--yes"]) == 0 and counts(p) == ALL


def frame(path, layer, group):
    with AnnotationStore(path) as st:
        ids = st.get_object_ids_in_group(st.get_group_id(group, st.get_layer_id(layer)))
        g = st.get_objects(ids, circles_as_disks=False)
        d = st.get_scalar_dicts(ids)
        return [(t, n, r if r == r else None, w, d.get(i)) for i, t, n, r, w in zip(
            g.index, g["type"].astype(str), g["name"].astype(str), g["circle_r"], g.geometry.to_wkt())]


def test_copy_to_new_and_existing_set(tree, capsys):
    src, dst = tree / "S-01.seg1.ann.sqlite", tree / "S-01.best.ann.sqlite"
    assert main(["copy", str(src), "--group", "lymph", "--to", "best", "--yes"]) == 0
    assert counts(dst) == {("cells", "lymph"): 30}
    m = read_meta(dst)
    assert (m["annotation_set"], m["copied_from"], m["mpp"]) == ("best", "seg1", "0.5")
    assert main(["copy", str(src), "--layer", "regions", "--to", "best", "--yes"]) == 0
    assert counts(dst) == {("cells", "lymph"): 30, ("regions", "tumor"): 2, ("regions", "test"): 2}
    for k in counts(dst):
        assert frame(src, *k) == frame(dst, *k)
    with AnnotationStore(dst) as st:
        assert len(st) == 33                                    # the object in two groups is one object
    assert main(["copy", str(src), "--group", "lymph", "--to", "best", "--yes"]) == 1      # there already
    assert main(["copy", str(src), "--group", "lymph", "--to", "best", "--merge", "--yes"]) == 0
    assert counts(dst)[("cells", "lymph")] == 60
    for _ in range(3):
        assert main(["restore", "last", str(tree), "--yes"]) == 0
    assert not dst.exists() and counts(src) == ALL


def test_copy_refuses_another_resolution(tree, capsys):
    p = tree / "S-01.other.ann.sqlite"
    make(tree, "S-01", "other")
    with AnnotationStore(p, mode="r+") as st:
        st.resize(0.5)
    assert main(["copy", str(p), "--group", "lymph", "--to", "seg1", "--merge", "--yes"]) == 1
    assert "image size" in capsys.readouterr().err and counts(tree / "S-01.seg1.ann.sqlite") == ALL


def test_compact(tree, capsys):
    p = tree / "S-01.seg1.ann.sqlite"
    make(tree, "S-01", "seg1", n=5000)
    with AnnotationStore(p, mode="r+") as st:
        st.remove_layer("cells")
        with pytest.raises(RuntimeError), st.batch():
            st.compact()
    big = p.stat().st_size
    assert main(["compact", str(p)]) == 0 and p.stat().st_size == big
    assert main(["compact", str(p), "--yes"]) == 0 and p.stat().st_size < big / 5
    assert counts(p) == {("regions", "tumor"): 2, ("regions", "test"): 2}


# ---- export -----------------------------------------------------------------------------
@pytest.fixture
def pyramids(tmp_path):
    d = tmp_path / "pyr"
    for s in ("S-01", "S-02"):
        (d / f"{s}.zarr").mkdir(parents=True)
        (d / f"{s}.zarr" / "zarr.json").write_text(json.dumps({"attributes": {"import": {
            "transform": {"matrix": [[0.5, 0, -100], [0, 0.5, -50]]}}}}))
    return d


def test_export_geojson(tree, tmp_path, pyramids, capsys):
    out = tmp_path / "out"
    base = ["export", f"{tree}/S-01", "--set", "seg1", "--out", str(out)]
    assert main(base) == 1 and "--image" in capsys.readouterr().err         # the source transform is needed
    assert main([*base, "--coords", "pyramid"]) == 0
    fs = json.loads((out / "S-01.seg1.geojson").read_text())["features"]
    by = {}
    for f in fs:
        by.setdefault(f["properties"]["classification"]["name"], []).append(f)
    assert {k: len(v) for k, v in by.items()} == {"tumor": 2, "test": 3, "lymph": 1}
    assert by["tumor"][0]["properties"]["measurements"] == {"area": 100.0}
    assert by["lymph"][0]["geometry"]["type"] == "MultiPoint" and len(by["lymph"][0]["geometry"]["coordinates"]) == 30
    assert shapely.from_geojson(json.dumps(by["tumor"][1]["geometry"])).bounds == (50, 50, 60, 60)

    assert main([*base, "--image-dir", str(pyramids)]) == 1                 # exists
    assert main([*base, "--image-dir", str(pyramids), "--force"]) == 0
    box_ = lambda: shapely.from_geojson(json.dumps(next(
        f for f in json.loads((out / "S-01.seg1.geojson").read_text())["features"]
        if f["properties"].get("measurements"))["geometry"])).bounds
    assert box_() == (200, 100, 220, 120)
    assert main([*base, "--image-dir", str(pyramids), "--force", "--coords", "qupath"]) == 1    # origin unknown
    assert main([*base, "--image-dir", str(pyramids), "--force", "--coords", "qupath", "--origin", "150,60"]) == 0
    assert box_() == (50, 40, 70, 60)


def test_export_store(tree, tmp_path):
    out = tmp_path / "out"
    args = ["export", f"{tree}/S-0*", "--group", "lymph", "--format", "sqlite", "--out"]
    assert main([*args, str(out)]) == 0
    assert files(out) == ["S-01.expert.ann.sqlite", "S-01.seg1.ann.sqlite", "S-02.seg1.ann.sqlite"]
    assert counts(out / "S-01.seg1.ann.sqlite") == {("cells", "lymph"): 30}
    assert main([*args, str(tree), "--force"]) == 1             # never over the store itself
    assert counts(tree / "S-01.seg1.ann.sqlite") == ALL


# ---- command line -----------------------------------------------------------------------------
def test_usage_errors(tree, capsys):
    assert main(["rm", str(tree), "--yes"]) == 2                # nothing said to remove
    assert main(["ls", str(tree / "nope")]) == 2
    assert main(["purge", "--dir", str(tree), "--yes"]) == 2
    assert main(["restore", "last", str(tree)]) == 2
    assert files(tree) == ["S-01.expert.ann.sqlite", "S-01.seg1.ann.sqlite", "S-02.seg1.ann.sqlite",
                           "S-10.seg1.ann.sqlite"]


def test_parser_needs_the_standard_library_only():
    code = ("import sys, compass.annotool.cli as c; c.build_parser(); "
            "assert not {'numpy', 'polars', 'zarr', 'textual', 'geopandas'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)
