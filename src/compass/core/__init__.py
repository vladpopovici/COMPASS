# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""COMPASS core: raster access (PyramidalRaster protocol + Zarr backend) and
the annotation layer (object wrappers, vectorized transforms, SQLite/R-tree
store -> geopandas / polars; see ``compass.core.annot``), and object maps
(label images of a slide; see ``compass.core.labelmap``).

Minimal dependencies (numpy, zarr, shapely, geopandas, polars, pydantic,
dask); depends on nothing else in this project. Exposes plain numpy /
pandas / polars / geopandas / dask objects only.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

from .annot import (ANNOT_CODE_TYPE, ANNOT_TYPE_CODE, SCHEMA_VERSION,
                    SQLITE_DDL, Annotation, AnnotationObject, AnnotationStore,
                    Circle, Point, PointSet, PolyLine, Polygon, init_db)
from .labelmap import (LabelMap, LayerMap, Region, find_maps, layer_to_map, map_path,
                       map_to_layer, read_region, set_label_table, set_region,
                       set_region_zarr, trace_polygons, write_label_map)
from .magnif import Magnification
from .pyramid import PyramidalRaster, rasterize_polygon
from .storage import S3Location, as_location, open_zarr_group
from .types import ImageShape, Px
from .zarr_raster import (ZarrRaster, box_downsample, create_level_array, write_pyramid,
                          write_pyramid_attrs)

__all__ = [
    "ANNOT_CODE_TYPE",
    "ANNOT_TYPE_CODE",
    "Annotation",
    "AnnotationObject",
    "AnnotationStore",
    "Circle",
    "ImageShape",
    "LabelMap",
    "LayerMap",
    "Magnification",
    "Point",
    "PointSet",
    "PolyLine",
    "Polygon",
    "Px",
    "PyramidalRaster",
    "Region",
    "S3Location",
    "SCHEMA_VERSION",
    "SQLITE_DDL",
    "ZarrRaster",
    "as_location",
    "box_downsample",
    "create_level_array",
    "find_maps",
    "init_db",
    "layer_to_map",
    "map_path",
    "map_to_layer",
    "open_zarr_group",
    "rasterize_polygon",
    "read_region",
    "set_label_table",
    "set_region",
    "set_region_zarr",
    "trace_polygons",
    "write_label_map",
    "write_pyramid",
    "write_pyramid_attrs",
]
