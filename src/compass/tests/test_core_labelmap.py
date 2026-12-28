# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

import geopandas as gpd
import numpy as np
import pytest
import shapely
import zarr

from compass.core import (AnnotationStore, Circle, ImageShape, LabelMap, Point, PolyLine, ZarrRaster,
                          find_maps, layer_to_map, map_path, map_to_layer, read_region, set_label_table,
                          set_region, set_region_zarr, trace_polygons, write_label_map, write_pyramid)
from compass.core import labelmap
from compass.core.maptrace import fill_runs

W, H = 700, 500


@pytest.fixture
def slide(tmp_path) -> ZarrRaster:
    rng = np.random.default_rng(1)
    base = rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)
    path = tmp_path / "S-1.zarr"
    write_pyramid(path, [base, base[::2, ::2], base[::4, ::4]], base_mpp=0.5, base_objective_power=20.0,
                  chunk_size=64, shard_factor=2)
    return ZarrRaster(path)


@pytest.fixture
def labels() -> np.ndarray:
    a = np.zeros((H, W), np.uint8)
    a[50:200, 40:300] = 1
    a[100:150, 100:200] = 2           # inside 1
    a[110:120, 110:130] = 0           # a hole in 2
    a[300:480, 500:690] = 7
    a[0, 0] = 255                     # one pixel, in the corner
    return a


@pytest.fixture
def lmap(slide, labels, tmp_path) -> LabelMap:
    return write_label_map(map_path(slide.path, "regions"), labels, slide, chunk_size=64, shard_factor=2,
                           labels={1: "tumor", 2: {"name": "necrosis", "color": "#112233"}, 9: "unused"})


def burn(gdf, shape):
    out = np.zeros(shape, np.uint8)
    for k, g in gdf.groupby("label"):
        out.ravel()[fill_runs(g.geometry.to_numpy(), 0, 0, shape[1], shape[0])] = k
    return out


# ---- the map -----------------------------------------------------------------

def test_map_has_the_slides_levels(lmap, slide, labels):
    assert lmap.nlevels == slide.nlevels
    for lv in range(slide.nlevels):
        assert lmap.shape(lv) == slide.shape(lv)
        np.testing.assert_array_equal(lmap.get_plane(lv), labels[::2 ** lv, ::2 ** lv])
    assert lmap.native_resolution == 0.5 and lmap.native_magnification == 20.0
    assert lmap.storage["0"].fill_value == 0


def test_label_table(lmap):
    assert lmap.labels[1]["name"] == "tumor"
    assert lmap.labels[2] == {"name": "necrosis", "color": "#112233"}
    assert lmap.labels[7]["name"] == "label 7" and 9 in lmap.labels
    assert lmap.resolve(["tumor", 7]).tolist() == [1, 7]
    with pytest.raises(ValueError, match="unknown label name"):
        lmap.resolve("stroma")
    set_label_table(lmap.path, {7: "stroma", 2: {"color": "#ABCDEF"}})
    again = LabelMap(lmap.path)
    assert again.labels[7]["name"] == "stroma"
    assert again.labels[2] == {"name": "necrosis", "color": "#abcdef"}


@pytest.mark.parametrize("table", [{0: "x"}, {256: "x"}, {1: "x", 2: "x"}, {1: {"name": "x", "color": "red"}}])
def test_bad_label_tables(slide, labels, tmp_path, table):
    with pytest.raises(ValueError):
        write_label_map(tmp_path / "m.map.zarr", labels, slide, labels=table)
    assert not (tmp_path / "m.map.zarr").exists()


def test_empty_blocks_are_not_stored(slide, tmp_path):
    a = np.zeros((H, W), np.uint8)
    a[10, 10] = 3
    m = write_label_map(tmp_path / "e.map.zarr", a, slide, chunk_size=64, shard_factor=2)
    assert len([p for p in (m.path / "0" / "c").rglob("*") if p.is_file()]) == 1
    np.testing.assert_array_equal(m.get_plane(), a)


def test_wrong_input(slide, tmp_path):
    p = tmp_path / "x.map.zarr"
    with pytest.raises(ValueError, match="the image is"):
        write_label_map(p, np.zeros((H, W + 1), np.uint8), slide)
    with pytest.raises(ValueError, match="integers"):
        write_label_map(p, np.full((H, W), 256), slide)
    with pytest.raises(ValueError, match="not a label map"):
        LabelMap(slide.path)


def test_overwrite_rules(lmap, slide, labels):
    with pytest.raises(FileExistsError):
        write_label_map(lmap.path, labels, slide)
    with pytest.raises(ValueError, match="not a label map"):
        write_label_map(slide.path, labels, slide, overwrite=True)

    def fails(x, y, w, h):
        raise RuntimeError("no data")
    with pytest.raises(RuntimeError):
        write_label_map(lmap.path, fails, slide, overwrite=True)
    np.testing.assert_array_equal(LabelMap(lmap.path).get_plane(), labels)     # as it was
    assert sorted(find_maps(slide.path)) == ["regions"]

    # a map can be rewritten from itself
    new = write_label_map(lmap.path, lambda *b: np.where(lmap.get_region_px(*b) == 1, 0, 5).astype(np.uint8),
                          slide, overwrite=True)
    np.testing.assert_array_equal(new.get_plane(), np.where(labels == 1, 0, 5))


def test_label_stats(lmap, labels):
    st = lmap.label_stats()
    assert st["label"].to_list() == [1, 2, 7, 255]
    row = st.row(1, named=True)
    assert row["pixels"] == (labels == 2).sum() and row["area_um2"] == row["pixels"] * 0.25
    assert (row["x0"], row["y0"], row["x1"], row["y1"]) == (100, 100, 200, 150)


# ---- pixels ------------------------------------------------------------------

@pytest.mark.parametrize("level", [0, 1])
def test_read_region(slide, lmap, labels, level):
    s = 2 ** level
    r = read_region(slide, lmap, ["tumor", 2], level=level, border=3, background=255)
    assert (r.x0, r.y0) == (40 // s - 3, 50 // s - 3)
    lab = labels[::s, ::s][r.y0:r.y0 + r.mask.shape[0], r.x0:r.x0 + r.mask.shape[1]]
    np.testing.assert_array_equal(r.mask, np.isin(lab, [1, 2]))
    src = slide.get_region_px(r.x0, r.y0, r.mask.shape[1], r.mask.shape[0], level)
    np.testing.assert_array_equal(r.pixels[r.mask], src[r.mask])
    assert (r.pixels[~r.mask] == 255).all()


def test_read_region_bbox_and_absent_label(slide, lmap):
    r = read_region(slide, lmap, 0, bbox=(0, 0, 10, 8))
    assert r.mask.sum() == 79
    with pytest.raises(ValueError, match="no pixel"):
        read_region(slide, lmap, "unused")


def test_set_region_array():
    img = np.zeros((4, 5, 3), np.uint8)
    lab = np.zeros((4, 5), np.uint8)
    lab[1, 2] = 1
    out = set_region(img, lab, 1, (1, 2, 3))
    assert out[1, 2].tolist() == [1, 2, 3] and out.sum() == 6 and img.sum() == 0
    set_region(img, lab, [0, 1], 9, inplace=True)
    assert (img == 9).all()
    assert set_region(img[..., 0], lab, 1, 4)[1, 2] == 4
    for bad in (300, -1, (1, 2), 1.5):
        with pytest.raises(ValueError):
            set_region(img, lab, 1, bad)
    with pytest.raises(ValueError, match="do not match"):
        set_region(img, lab[1:], 1, 0)


def test_set_region_zarr(slide, lmap, labels, tmp_path):
    before = [slide.get_plane(lv) for lv in range(3)]
    out = set_region_zarr(slide, lmap, {"tumor": 255, 7: (1, 2, 3)}, tmp_path / "painted.zarr")
    want = before[0].copy()
    want[labels == 1] = 255
    want[labels == 7] = (1, 2, 3)
    np.testing.assert_array_equal(out.get_plane(0), want)
    for lv in (1, 2):
        s = 2 ** lv
        hit = np.isin(labels, [1, 7]).reshape(H // s, s, W // s, s)
        got = out.get_plane(lv)
        np.testing.assert_array_equal(got[~hit.any(axis=(1, 3))], before[lv][~hit.any(axis=(1, 3))])
        m7 = (labels == 7).reshape(H // s, s, W // s, s).all(axis=(1, 3))
        assert (got[m7] == (1, 2, 3)).all()
        np.testing.assert_array_equal(slide.get_plane(lv), before[lv])
    assert out.info["base_mpp"] == 0.5 and out.level_info(1) == slide.level_info(1)
    with pytest.raises(FileExistsError):
        set_region_zarr(slide, lmap, {1: 0}, slide.path)


# ---- map <-> polygons --------------------------------------------------------

def test_trace_known_shapes(labels):
    g = trace_polygons(labels)
    assert g["label"].value_counts().to_dict() == {1: 1, 2: 1, 7: 1, 255: 1}
    two = g.loc[g.label == 2].geometry.iloc[0]
    assert two.bounds == (100, 100, 200, 150) and len(two.interiors) == 1
    assert g.loc[g.label == 255].geometry.iloc[0].equals(shapely.box(0, 0, 1, 1))
    assert trace_polygons(np.zeros((5, 5), np.uint8)).empty


@pytest.mark.parametrize("seed", range(40))
def test_trace_is_exact_on_noise(seed):
    """Worst case: regions of single pixels touching at corners, holes in
    holes, everything crossing block borders."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2 + seed % 3, size=rng.integers(1, 40, 2), dtype=np.uint8)
    whole, blocks = trace_polygons(a), trace_polygons(a, block=int(rng.integers(3, 12)))
    for g in (whole, blocks):
        assert g.geometry.is_valid.all() and (g.geometry.geom_type == "Polygon").all()
        assert g.geometry.area.sum() == (a > 0).sum()
        np.testing.assert_array_equal(burn(g, a.shape), a)
    key = lambda g: sorted((k, *p.bounds, p.area) for k, p in zip(g.label, g.geometry))
    assert key(whole) == key(blocks)


def test_trace_options(lmap, labels):
    g = trace_polygons(lmap, ["necrosis"], hole_area=201)
    assert len(g) == 1 and not g.geometry.iloc[0].interiors
    assert len(trace_polygons(lmap, "necrosis", hole_area=200).geometry.iloc[0].interiors) == 1
    assert set(trace_polygons(lmap, min_area=2).label) == {1, 2, 7}
    low = trace_polygons(lmap, 7, level=2)
    assert low.geometry.iloc[0].bounds == (500, 300, 692, 480)


def test_fill_runs_centers_overlaps_and_windows():
    p = np.array([shapely.box(1.5, 1.5, 3.5, 3.5), shapely.box(2.5, 2.5, 5, 5)])
    a = np.zeros(48, np.uint8)
    a[fill_runs(p, 0, 0, 8, 6)] = 1
    want = np.zeros((6, 8), np.uint8)
    want[1:3, 1:3] = 1
    want[2:5, 2:5] = 1
    np.testing.assert_array_equal(a.reshape(6, 8), want)
    b = np.zeros(9, np.uint8)
    b[fill_runs(p, 2, 2, 3, 3)] = 1
    np.testing.assert_array_equal(b.reshape(3, 3), want[2:5, 2:5])


@pytest.mark.parametrize("large", [4096, 25])      # with 25, objects are also drawn as large ones
def test_round_trip_through_a_layer(lmap, slide, labels, tmp_path, monkeypatch, large):
    monkeypatch.setattr(labelmap, "_LARGE", large)
    with AnnotationStore(tmp_path / "a.ann.sqlite", mode="w") as st:
        counts = map_to_layer(lmap, st, "tissue")
        assert counts == {"tumor": 1, "necrosis": 1, "label 7": 1, "unused": 0, "label 255": 1}
        assert st.image_shape == ImageShape(width=W, height=H) and st.mpp == 0.5
        with pytest.raises(ValueError, match="already"):
            map_to_layer(lmap, st, "tissue")
        res = layer_to_map(st, "tissue", slide, tmp_path / "back.map.zarr")
    assert res.labels == {"tumor": 1, "necrosis": 2, "label 7": 7, "unused": 9, "label 255": 255}
    assert res.overlap_px == 0 and not res.skipped
    assert res.map.labels == lmap.labels
    for lv in range(3):
        np.testing.assert_array_equal(res.map.get_plane(lv), lmap.get_plane(lv))


@pytest.mark.parametrize("large", [4096, 25])      # with 25, objects are also drawn as large ones
def test_layer_to_map_from_drawn_objects(slide, tmp_path, monkeypatch, large):
    monkeypatch.setattr(labelmap, "_LARGE", large)
    with AnnotationStore(":memory:", mode="w") as st:
        st.image_shape = (W, H)
        square = lambda x, y, s: shapely.box(x, y, x + s, y + s)
        st.add_objects(gpd.GeoSeries([square(10, 10, 20), square(15, 15, 5)]), "l", "a")
        st.add_objects(gpd.GeoSeries([square(20, 20, 20)]), "l", "b")
        st.add_objects([Circle((200.0, 200.0), 30.0), Point((400.0, 100.0)),
                        PolyLine([(300.0, 300.0), (400.0, 300.0)])], "l", "c")
        res = layer_to_map(st, "l", slide, tmp_path / "1.map.zarr")
        a = res.map.get_plane()
        assert res.labels == {"a": 1, "b": 2, "c": 3}
        assert res.overlap_px == 100 and a[25, 25] == 2 and a[17, 17] == 1      # the later group wins
        assert (a == 1).sum() == 300 and (a == 2).sum() == 400
        assert (a == 3).sum() == pytest.approx(np.pi * 900, rel=0.01)
        assert res.skipped == {"POINT": 1, "POLYLINE": 1}

        res = layer_to_map(st, "l", slide, tmp_path / "2.map.zarr", labels=["c", "b", "a"],
                           point_radius=5, line_width=4)
        a = res.map.get_plane()
        assert a[25, 25] == 3 and a[100, 400] == 1 and (a[295:305, 350] == 1).sum() == 4 and not res.skipped
        res = layer_to_map(st, "l", slide, tmp_path / "3.map.zarr", labels={"b": 200})
        assert np.unique(res.map.get_plane()).tolist() == [0, 200]
        for bad in ({"z": 1}, {"a": 0}, {"a": 256}, {"a": 1, "b": 1}, []):
            with pytest.raises(ValueError):
                layer_to_map(st, "l", slide, tmp_path / "4.map.zarr", labels=bad)


def test_too_many_groups_and_wrong_slide(slide, tmp_path):
    with AnnotationStore(":memory:", mode="w") as st:
        for i in range(256):
            st.add_group(f"g{i}", layer="l")
        with pytest.raises(ValueError, match="256 groups"):
            layer_to_map(st, "l", slide, tmp_path / "m.map.zarr")
        st.image_shape = (W + 1, H)
        with pytest.raises(ValueError, match="the store is for"):
            layer_to_map(st, "l", slide, tmp_path / "m.map.zarr", labels=["g1"])


def test_names(tmp_path):
    assert map_path("/d/S-1.zarr", "seg").name == "S-1.seg.map.zarr"
    for bad in ("", "a/b"):
        with pytest.raises(ValueError):
            map_path("/d/S-1.zarr", bad)
    for n in ("S-1.seg.map.zarr", "S-10.seg.map.zarr", "S-1.zarr", "S-1.map.zarr"):
        zarr.create_group(str(tmp_path / n))
    assert find_maps(tmp_path / "S-1.zarr") == {"seg": tmp_path / "S-1.seg.map.zarr"}
