# -*- coding: utf-8 -*-
#############################################################################
# Copyright Vlad Popovici <popovici@bioxlab.org>
#
# Licensed under the MIT License. See LICENSE file in root folder.
#############################################################################

"""Export to GeoJSON as QuPath reads and writes it (File > Import objects).

A group becomes the object's class. Polygons, lines and circles (as disks) are
annotations; the points of a group are one multipoint annotation, because
QuPath keeps points that way and is slow with many annotations, so names and
values of single points are not exported.
"""

__author__ = "Vlad Popovici <popovici@bioxlab.org>"

import json
import os
from pathlib import Path

import numpy as np

from .ops import _keys
from .stores import Policy, Selection, StoreError

COORDS = ("pyramid", "source", "qupath")
_CHUNK = 20_000


def import_matrix(image: Path) -> np.ndarray:
    """2 x 3 source -> pyramid matrix from the import record of a pyramid."""
    try:
        rec = json.loads((Path(image) / "zarr.json").read_text())["attributes"].get("import")
    except (OSError, ValueError, KeyError) as e:
        raise StoreError(f"{image}: not a readable pyramid ({e})") from e
    if not rec:
        raise StoreError(f"{image}: has no import record, so the source slide's coordinates are not known "
                         "(--coords pyramid)")
    return np.asarray(rec["transform"]["matrix"], dtype=float)


def invert(M: np.ndarray) -> np.ndarray:
    A = np.linalg.inv(M[:, :2])
    return np.column_stack([A, -A @ M[:, 2]])


def output_matrix(sel: Selection, coords: str, policy: Policy, image: Path | None = None,
                  origin: tuple[float, float] | None = None) -> np.ndarray | None:
    """Pyramid -> output coordinates: ``pyramid`` (as stored), ``source`` (the
    whole source slide at level 0) or ``qupath`` (the same from QuPath's
    origin: for some formats, such as MRXS, the scanner's region)."""
    if coords == "pyramid":
        return None
    image = image or policy.image(sel.ref)
    if image is None:
        raise StoreError(f"{sel.ref.path.name}: the source slide's coordinates need the slide's pyramid "
                         "(--image or --image-dir), or use --coords pyramid")
    M = invert(import_matrix(image))
    if coords == "qupath":
        M[:, 2] -= origin if origin is not None else policy.qupath_origin(sel.ref)
    return M


def export_geojson(sel: Selection, out: Path, matrix: np.ndarray | None = None, force: bool = False) -> int:
    """Write the selected groups; returns the number of features."""
    import shapely

    from ..core.annot import AnnotationStore, transform
    if out.exists() and not force:
        raise StoreError(f"{out} exists already (--force)")
    n = 0
    tmp = out.with_name(f".{out.name}.part")
    try:
        with AnnotationStore(sel.ref.path) as st, open(tmp, "w") as fh:
            fh.write('{"type": "FeatureCollection", "features": [')

            def put(geom: str, props: dict) -> None:
                nonlocal n
                fh.write((",\n" if n else "\n") + '{"type": "Feature", "geometry": ' + geom
                         + ', "properties": ' + json.dumps({"objectType": "annotation", **props}) + "}")
                n += 1

            for layer, group in sorted(_keys(sel), key=str):
                if group is None:
                    continue
                ids = st.get_object_ids_in_group(st.get_group_id(group, st.get_layer_id(layer)))
                cls = {"classification": {"name": group}}
                points = []
                for i in range(0, ids.size, _CHUNK):
                    gdf = st.get_objects(ids[i:i + _CHUNK])
                    if matrix is not None:
                        # disks are polygons here; a radius would forbid unequal scales
                        gdf = transform.affine(gdf.assign(
                            type=np.where(gdf["type"] == "CIRCLE", "POLYGON", gdf["type"].astype(object)),
                            circle_r=np.nan), matrix)
                    is_pt = gdf["type"].isin(["POINT", "POINTSET"]).to_numpy()
                    if is_pt.any():
                        points.append(shapely.get_coordinates(gdf.geometry.to_numpy()[is_pt]))
                    rest = gdf[~is_pt]
                    if rest.empty:
                        continue
                    vals = st.get_scalar_dicts(rest.index.to_numpy())
                    for oid, name, g in zip(rest.index, rest["name"], shapely.to_geojson(rest.geometry.to_numpy())):
                        props = dict(cls)
                        if name:
                            props["name"] = str(name)
                        v = {k: x for k, x in vals.get(int(oid), {}).items() if np.isfinite(x)}
                        if v:
                            props["measurements"] = v
                        put(g, props)
                if points:
                    put(shapely.to_geojson(shapely.multipoints(np.concatenate(points))),
                        {**cls, "name": f"{group} (points)"})
            fh.write("\n]}\n")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return n
