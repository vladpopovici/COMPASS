# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Tests for compass.connector.mapimage and the compass-map command."""

import numpy as np
import pytest
from PIL import Image

from compass.connector import image2map, map2image
from compass.connector.map_cli import main
from compass.core import AnnotationStore, LabelMap, ZarrRaster, write_pyramid

W, H = 602, 401


@pytest.fixture
def slide(tmp_path) -> ZarrRaster:
    base = np.random.default_rng(1).integers(0, 255, size=(H, W, 3), dtype=np.uint8)
    path = tmp_path / "S-1.zarr"
    write_pyramid(path, [base, base[:400:2, ::2], base[:400:4, :600:4]], base_mpp=0.5,
                  base_objective_power=20.0, chunk_size=64, shard_factor=2)
    return ZarrRaster(path)


@pytest.fixture
def small() -> np.ndarray:
    """Labels at level 2 (150 x 100)."""
    a = np.zeros((100, 150), np.uint8)
    a[10:40, 20:60] = 1
    a[50:, 100:] = 3
    return a


def palette_image(a, colors):
    im = Image.fromarray(a)
    im.putpalette([v for c in colors for v in c])
    return im


@pytest.mark.parametrize("ext", ["png", "bmp"])
@pytest.mark.parametrize("kind", ["grey", "palette"])
def test_values_are_labels(slide, small, tmp_path, ext, kind):
    f = tmp_path / f"a.{ext}"
    colors = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (255, 0, 0)]       # a color used twice
    (Image.fromarray(small) if kind == "grey" else palette_image(small, colors)).save(f)
    m, rep = image2map(f, tmp_path / "a.map.zarr", slide, labels={1: "tumor"})
    assert rep["placement"] == "pyramid level 2" and not rep["warnings"]
    want = np.zeros((H, W), np.uint8)
    want[:400, :600] = np.kron(small, np.ones((4, 4), np.uint8))
    want[400, :600] = want[399, :600]                                   # rounded-off edge
    want[:, 600:] = want[:, 599:600]
    np.testing.assert_array_equal(m.get_plane(), want)
    np.testing.assert_array_equal(m.get_plane(2), small)
    assert m.labels[1]["name"] == "tumor"
    if kind == "palette":
        assert m.labels[1]["color"] == m.labels[3]["color"] == "#ff0000"


def test_rgb(slide, small, tmp_path):
    f = tmp_path / "a.png"
    lut = np.array([[0, 0, 0], [200, 10, 10], [0, 0, 0], [10, 10, 200]], np.uint8)
    Image.fromarray(lut[small]).save(f)
    m, _ = image2map(f, tmp_path / "1.map.zarr", slide)
    np.testing.assert_array_equal(m.get_plane(2), np.choose(small, [0, 2, 0, 1]))   # by color code
    assert m.labels[2]["color"] == "#c80a0a"
    m, _ = image2map(f, tmp_path / "2.map.zarr", slide, colors={1: "#c80a0a", 3: (10, 10, 200)})
    np.testing.assert_array_equal(m.get_plane(2), small)
    with pytest.raises(ValueError, match="without a label: #0a0ac8"):
        image2map(f, tmp_path / "3.map.zarr", slide, colors={1: "#c80a0a"})
    _, rep = image2map(f, tmp_path / "3.map.zarr", slide, background="#ffffff")
    assert "no pixel has the background color" in rep["warnings"][0]

    noisy = np.random.default_rng(0).integers(0, 255, (100, 150, 3), dtype=np.uint8)
    Image.fromarray(noisy).save(f)
    with pytest.raises(ValueError, match="at most 255"):
        image2map(f, tmp_path / "4.map.zarr", slide)


def test_grey_saved_as_rgb_and_transparency(slide, small, tmp_path):
    f = tmp_path / "a.png"
    Image.fromarray(np.repeat(small[..., None], 3, axis=2)).save(f)
    np.testing.assert_array_equal(image2map(f, tmp_path / "1.map.zarr", slide).map.get_plane(2), small)
    rgba = np.zeros((100, 150, 4), np.uint8)
    rgba[..., :3] = (9, 200, 9)
    rgba[..., 3] = np.where(small == 1, 255, 0)
    Image.fromarray(rgba).save(f)
    np.testing.assert_array_equal(image2map(f, tmp_path / "2.map.zarr", slide).map.get_plane(2), small == 1)


def test_masks_and_remap(slide, small, tmp_path):
    f = tmp_path / "a.png"
    Image.fromarray((small == 1).astype(np.uint8) * 255).save(f)
    m, rep = image2map(f, tmp_path / "1.map.zarr", slide)
    assert list(m.labels) == [255] and "0/255 mask" in rep["warnings"][0]
    m, rep = image2map(f, tmp_path / "2.map.zarr", slide, remap={255: 1})
    assert list(m.labels) == [1] and not rep["warnings"]
    Image.fromarray(small == 1).save(f)                                  # 1 bit per pixel
    assert list(image2map(f, tmp_path / "3.map.zarr", slide).map.labels) == [1]
    Image.fromarray(small.astype(np.uint16) * 1000).save(f)
    with pytest.raises(ValueError, match="values above 255: 1000, 3000"):
        image2map(f, tmp_path / "4.map.zarr", slide)
    m, _ = image2map(f, tmp_path / "4.map.zarr", slide, remap={1000: 1, 3000: 3})
    np.testing.assert_array_equal(m.get_plane(2), small)


def test_size_must_fit(slide, tmp_path):
    f = tmp_path / "a.png"
    Image.fromarray(np.ones((50, 60), np.uint8)).save(f)
    with pytest.raises(ValueError, match="no level of the 602 x 401"):
        image2map(f, tmp_path / "1.map.zarr", slide)
    m, _ = image2map(f, tmp_path / "1.map.zarr", slide, downsample=2.5, offset=(100, -25))
    want = np.zeros((H, W), np.uint8)
    want[:100, 100:250] = 1
    np.testing.assert_array_equal(m.get_plane(), want)
    with pytest.raises(ValueError, match="outside the slide"):
        image2map(f, tmp_path / "2.map.zarr", slide, downsample=1, offset=(5000, 0))
    Image.fromarray(np.ones((50, 60), np.uint8)).save(tmp_path / "a.jpg")
    with pytest.raises(ValueError, match="expected PNG or BMP"):
        image2map(tmp_path / "a.jpg", tmp_path / "2.map.zarr", slide, downsample=1)


def test_image_of_the_uncropped_source(slide, tmp_path):
    """Pyramid = source cropped at (80, 160) and reduced x2; image = source / 8."""
    from compass.connector import crop_scale_transform
    import zarr
    zarr.open_group(str(slide.path), mode="r+").attrs["import"] = {
        "source": {"width": 3200, "height": 2400}, "transform": crop_scale_transform(80, 160, 2)}
    raster = ZarrRaster(slide.path)
    a = np.zeros((300, 400), np.uint8)
    a[30:40, 20:50] = 4                      # source x 160..400, y 240..320
    f = tmp_path / "a.png"
    Image.fromarray(a).save(f)
    m, rep = image2map(f, tmp_path / "1.map.zarr", raster)
    assert rep["placement"] == "whole source slide, reduced x8"
    ys, xs = np.nonzero(m.get_plane())
    assert (xs.min(), xs.max() + 1, ys.min(), ys.max() + 1) == (40, 160, 40, 80)


@pytest.mark.parametrize("ext", ["png", "bmp"])
def test_export_round_trip(slide, small, tmp_path, ext):
    f = tmp_path / "a.png"
    Image.fromarray(small).save(f)
    m, _ = image2map(f, tmp_path / "1.map.zarr", slide)
    out = map2image(m, tmp_path / f"out.{ext}", level=2)
    with Image.open(out) as im:
        assert im.mode == "P"
        np.testing.assert_array_equal(np.asarray(im), small)
    again, _ = image2map(out, tmp_path / "2.map.zarr", slide)
    np.testing.assert_array_equal(again.get_plane(), m.get_plane())
    assert again.labels == m.labels
    with pytest.raises(FileExistsError):
        map2image(m, out)


def test_command(slide, small, tmp_path, capsys):
    f, s = tmp_path / "a.png", str(slide.path)
    store, mp = tmp_path / "S-1.ann.sqlite", tmp_path / "S-1.seg.map.zarr"
    Image.fromarray(small).save(f)
    imp = ["import", str(f), "--slide", s, "--name", "seg", "--label", "1=tumor", "--label", "3=stroma"]
    assert main(imp) == 0 and "tumor" in capsys.readouterr().out
    assert main(imp) == 1 and "exists already" in capsys.readouterr().err
    assert main([*imp, "--force"]) == 0
    assert main(["info", str(mp), "--level", "1"]) == 0
    assert main(["to-layer", str(mp), str(store), "--layer", "seg"]) == 0
    assert "seg/tumor: 1 polygon\n" in capsys.readouterr().out
    assert main(["to-layer", str(mp), str(store), "--layer", "seg"]) == 1
    with AnnotationStore(store) as st:
        assert st.n_objects == 2
    assert main(["from-layer", str(store), "--layer", "seg", "--slide", s, "--name", "back"]) == 0
    np.testing.assert_array_equal(LabelMap(tmp_path / "S-1.back.map.zarr").get_plane(), LabelMap(mp).get_plane())
    assert main(["from-layer", str(store), "--layer", "seg", "--slide", s, "--name", "one",
                 "--group", "stroma=5"]) == 0
    assert np.unique(LabelMap(tmp_path / "S-1.one.map.zarr").get_plane()).tolist() == [0, 5]
    assert main(["export", str(mp), str(tmp_path / "e.png"), "--level", "2"]) == 0
    assert main(["paint", s, str(mp), "--set", "tumor=255", "--out", str(tmp_path / "p.zarr")]) == 0
    assert (ZarrRaster(tmp_path / "p.zarr").get_plane()[LabelMap(mp).get_plane() == 1] == 255).all()
    assert main(["paint", s, str(mp), "--set", "nothing=255", "--out", str(tmp_path / "q.zarr")]) == 1
    assert not (tmp_path / "q.zarr").exists()
    assert main(["info", s]) == 1
