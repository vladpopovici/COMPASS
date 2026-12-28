---
title: "COMPASS object maps"
subtitle: "Guide to `compass.core.labelmap` and the `compass-map` command"
author: "Vlad Popovici"
format:
  html:
    toc: true
    toc-depth: 3
    toc-location: left
    number-sections: true
    code-copy: true
    embed-resources: true
    theme: cosmo
---

An object map is an image with the shape of a slide whose pixels say which region they belong to, usually the result
of a segmentation: **0** is background, or anything the map does not account for, and **1 to 255** are regions. Where
annotations ([`annotations.md`](annotations.md)) describe single objects by their geometry, a map describes every pixel.

Reading, writing and converting maps is part of `compass.core` and needs no extra dependency. Reading and writing BMP
and PNG files, and the `compass-map` command, are in `compass.connector` (`uv sync --extra connector`).

The examples were run while writing this guide; output blocks are real output.

# Quick start

```python
from compass.core import (AnnotationStore, LabelMap, ZarrRaster, layer_to_map, map_path,
                          map_to_layer, read_region, set_region_zarr, trace_polygons)
from compass.connector import image2map

slide = ZarrRaster("S-001.zarr")

# a segmentation of the slide at 1/8 of its size -> S-001.regions.map.zarr
res = image2map("seg.png", map_path("S-001.zarr", "regions"), slide,
                labels={1: "tumor", 2: {"name": "necrosis", "color": "#4d4d4d"}, 3: "stroma"})
res.report["placement"]        # 'pyramid level 3'

lmap = LabelMap("S-001.regions.map.zarr")
lmap.label_stats()
```

```
┌───────┬──────────┬─────────┬──────────┬──────┬──────┬──────┬──────┐
│ label ┆ name     ┆ pixels  ┆ area_um2 ┆ x0   ┆ y0   ┆ x1   ┆ y1   │
╞═══════╪══════════╪═════════╪══════════╪══════╪══════╪══════╪══════╡
│ 1     ┆ tumor    ┆ 3648000 ┆ 228000.0 ┆ 640  ┆ 800  ┆ 3200 ┆ 2400 │
│ 2     ┆ necrosis ┆ 448000  ┆ 28000.0  ┆ 1600 ┆ 1200 ┆ 2400 ┆ 1760 │
│ 3     ┆ stroma   ┆ 1408000 ┆ 88000.0  ┆ 4000 ┆ 2800 ┆ 5600 ┆ 3680 │
└───────┴──────────┴─────────┴──────────┴──────┴──────┴──────┴──────┘
```

# Files

A map is a file of its own beside the slide, `<slide>.<name>.map.zarr`; a slide can have several. `map_path(slide,
name)` gives the path and `find_maps(slide)` lists the maps of a slide. The slide's own file is never changed.

The layout is that of any COMPASS raster ([`index.md`](index.md), *Raster pyramid*), so `ZarrRaster` and the viewer's tile
code read maps too. What is specific to maps:

| Item | Value |
|---|---|
| Arrays | `(height, width)`, `uint8`; every level has the shape of the slide's level |
| Lower levels | every n-th pixel of the level above; labels are never averaged |
| Fill value | 0. Blocks that are all background are not stored |
| Group attribute `label_map` | `version` (1); `labels`: label → `name`, `color`; `source`: where the map comes from |

`write_label_map(path, data, slide, labels=...)` writes a map from an array, or from a function `data(x, y, w, h)` that
returns one block at a time, for maps that do not fit in memory. The map is written beside its destination and moved there
when complete, so a failure leaves an existing map as it was. `overwrite=True` replaces label maps only, never a slide.

`set_label_table(path, {3: "stroma"})` renames or recolors labels in place.

# Importing BMP and PNG files

`image2map(image, map, slide)` takes care of two questions: where the image lies on the slide, and what its pixels mean.

**Position.** The size of the image tells: it must be that of a level of the pyramid (one pixel of rounding is allowed),
or that of the whole source slide reduced by 1, 2, 4, ... In the second case the crop stored in the pyramid's import
record is applied. If both fit, choose with `space=`. For any other size give `downsample=` (level-0 pixels per image
pixel) and `offset=`; what the image does not cover is 0. The image is enlarged without interpolation.

**Meaning.**

| Image | Labels |
|---|---|
| Greyscale (1, 8 or 16 bit), or greys saved as RGB | the pixel value |
| Palette | the palette index; the palette gives the label colors |
| RGB with `colors={1: "#c80a0a", ...}` | as listed; a color that is not listed is an error |
| RGB without `colors` | one label per color, in the order of the `#rrggbb` codes; `background=` (black) is 0 |

- `remap={255: 1}` changes values on the way in. A 0/255 mask without it gives label 255, and a warning.
- Values above 255 need a `remap`; more than 255 colors is an error. The latter usually means smoothed edges.
- The image is read into memory at its own size.

`map2image(lmap, "seg.png", level=3)` writes a level as a palette image: pixel values are the labels, shown in their colors.

# Working with pixels

```python
r = read_region(slide, lmap, "necrosis", level=1, background=255)
r.pixels.shape, (r.x0, r.y0), int(r.mask.sum())
# ((280, 400, 3), (800, 600), 112000)
```

`read_region` returns the part of the slide under one or more labels (numbers or names): the smallest box around them, or
`bbox=`, with all other pixels set to `background`. The box of a large region at level 0 can be most of the slide, so choose
the level accordingly.

`set_region(image, labels_of_image, label, value)` is `image[labels == label] = value` for arrays, with checks: shapes must
agree and the value must fit the pixel type. It returns a copy unless `inplace=True`.

`set_region_zarr(slide, lmap, {"necrosis": 255, 3: (0, 0, 0)}, "S-001-clean.zarr")` does the same for a whole slide, block by
block, into a **new** pyramid. Lower levels are recomputed where the level above changed and copied elsewhere.

# Maps and annotation layers

```python
with AnnotationStore("S-001.ann.sqlite", mode="r+") as store:
    map_to_layer(lmap, store, "regions")
    # {'tumor': 1, 'necrosis': 1, 'stroma': 1}      polygons per group

    res = layer_to_map(store, "regions", slide, map_path("S-001.zarr", "redrawn"))
    res.labels, res.overlap_px, res.skipped
    # ({'tumor': 1, 'necrosis': 2, 'stroma': 3}, 0, {})
```

**Map to layer.** One group per label, one polygon per connected region (pixels that touch at a corner only are not
connected). Outlines follow the pixel edges: pixel `i` spans `[i, i + 1]`. `min_area` drops small regions, `hole_area`
fills small holes, `tolerance` simplifies outlines, all in level-0 pixels; `level=` traces a lower resolution level. Label
numbers and colors are kept in the store's metadata. `trace_polygons` returns the polygons as a GeoDataFrame instead.

**Layer to map.** One label per group. A pixel belongs to an object if its center, `(i + 0.5, j + 0.5)`, lies inside.

- *Numbering*: the labels the layer had if it came from a map, else 1, 2, ... in the order of the groups; or `labels=`, a list
  of groups or a dictionary group → label. More than 255 groups is an error.
- *Overlaps*: the later group wins, in the order of `labels`; `overlap_px` counts the pixels concerned.
- *Points and lines* have no area. They are left out and counted in `skipped`, unless `point_radius` or `line_width` is given.
- *Lost*: objects of one group that touch become one region; object names and scalar data are dropped.

Map → layer → map gives back the same pixels, unless the outlines were filtered, simplified or traced at a lower level.

`rasterize_polygon` in `compass.core` places pixel centers at whole coordinates instead, half a pixel away from the
convention used here. Do not mix the two.

# The `compass-map` command

```bash
compass-map info S-001.regions.map.zarr
compass-map import seg.png --slide S-001.zarr --name regions --label 1=tumor --label 3=stroma
compass-map export S-001.regions.map.zarr seg.png --level 3
compass-map to-layer S-001.regions.map.zarr S-001.ann.sqlite --layer regions
compass-map from-layer S-001.ann.sqlite --layer regions --slide S-001.zarr --name redrawn
compass-map paint S-001.zarr S-001.regions.map.zarr --set necrosis=255 --out S-001-clean.zarr
```

```
S-001.regions.map.zarr: 6144 x 4096 px, 4 levels, 0.25 um/px
  label  name      color    mm2     box
  1      tumor     #396ce6  0.2280  640,800 2560x1600
  2      necrosis  #4d4d4d  0.0280  1600,1200 800x560
  3      stroma    #e639d0  0.0880  4000,2800 1600x880
```

Existing files are replaced only with `--force`. `compass-map COMMAND --help` lists the options.

# Performance

Synthetic maps, 4-core cloud machine, times in seconds. "Regions" is a six-class tissue-like map that covers the whole
slide, imported from a PNG at 1/16; "nuclei" is packed far more densely than tissue usually is.

| | Regions, 100,000 × 100,000 px, 352 polygons | Nuclei, 16,384 × 16,384 px, 221,144 polygons |
|---|---|---|
| `image2map` / `write_label_map` | 150 | 4.3 |
| `label_stats` at level 0 | 72 | 2.2 |
| `map_to_layer` | 75 | 23.6 |
| `layer_to_map` | 256 | 16.4 |
| Size on disk | 6 MB | 24 MB |
| Peak memory | 2.4 GB | 0.8 GB |

Both came back from map → layer → map without a changed pixel. Time grows with the area of the map, and with the number of
regions; areas that are all background are cheap. For a quick look use a lower level (`label_stats(level=3)`).
