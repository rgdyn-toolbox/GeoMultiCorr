#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# _project.py
# creation date: 2026-11-26.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# You may obtain a copy of the License at
#
# https://www.gnu.org/licenses/agpl-3.0.txt
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
# ---------------------------------------------------------------------------- #
"""Create a GeoMultiCorr project and its geodatabase from code.

A project root holds three things: the pzone folders (made later by
``Session.insert_pzone``), ``GMC_geodatabase_<name>.gpkg`` and
``GMC_mapset_<name>.qgz``. :func:`create_project` makes the last two;
:func:`create_geodatabase` makes only the ``.gpkg``.

The geodatabase is **built**, not copied: every layer is written with zero
rows from :data:`LAYER_SCHEMAS` (whose Thumbs and Pairs columns are the ones
``Thumb.to_pdserie`` / ``Pair.to_pdserie`` emit) in the project CRS. Copying
the shipped file kept its EPSG:2154 whatever the project CRS was, and let its
columns drift from the code. Only the QGIS ``layer_styles`` table and, for
``template="project"``, the pre-filled Geomorphs / Protomap rows are taken
from the shipped templates.

This module does not import ``session`` (``session`` imports it).
"""

from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio

from geomulticorr._logging import logger
from geomulticorr.core.pair import PAIR_LAYER_COLUMNS
from geomulticorr.core.thumb import THUMB_LAYER_COLUMNS

TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "resources" / "project_template"
EMPTY_TEMPLATE = TEMPLATE_DIR / "GMC_geodatabase_empty.gpkg"
PROJECT_TEMPLATE = TEMPLATE_DIR / "GMC_geodatabase_project.gpkg"
MAPSET_TEMPLATE = TEMPLATE_DIR / "GMC_mapset_project.qgz"

TEMPLATES = ("empty", "project")
DEFAULT_EPSG = 4326  # the Session default, so stored and session CRS agree

# {layer: (geometry type, {column: pandas dtype})}. The five layers besides
# Thumbs and Pairs have no to_pdserie; their columns are the shipped
# templates' (checked by tests/core/test_create_project.py).
LAYER_SCHEMAS: dict[str, tuple[str, dict[str, str]]] = {
    "Pzones": (
        "MultiPolygon",
        {"pz_name": "str", "pz_shortname": "str", "pz_surf": "float64"},
    ),
    "Pairs": ("Polygon", PAIR_LAYER_COLUMNS),
    "Thumbs": ("Polygon", THUMB_LAYER_COLUMNS),
    "Geomorphs": (
        "MultiPolygon Z",
        {"ge_pz_name": "str", "ge_frogi_id": "str", "ge_status": "str"},
    ),
    "Spines": (
        "LineString",
        {
            "sp_pz_name": "str",
            "sp_id": "str",
            "sp_ge_id": "str",
            "sp_ri_len": "int64",
            "sp_ri_step": "int64",
            "sp_ri_or": "str",
        },
    ),
    "Xzones": (
        "Polygon",
        {
            "left": "float64",
            "top": "float64",
            "right": "float64",
            "bottom": "float64",
            "xz_id": "str",
            "xz_pz_name": "str",
        },
    ),
    "Protomap": (
        "Polygon",
        {
            "filename": "str",
            "sensor_family": "str",
            "xRes": "float64",
            "yRes": "float64",
            "bands": "int64",
            "rows": "int64",
            "cols": "int64",
            "acq_date": "str",
            "file_path": "str",
            "sensor_platform": "str",
            "acq_datetime": "datetime64[ns]",
        },
    ),
}

# Layers whose rows the "project" template ships (a past project's inventory).
PREFILLED_LAYERS = ("Geomorphs", "Protomap")


def geodatabase_path(root: str | Path) -> Path:
    root = Path(root)
    return root / f"GMC_geodatabase_{root.name}.gpkg"


def mapset_path(root: str | Path) -> Path:
    root = Path(root)
    return root / f"GMC_mapset_{root.name}.qgz"


def is_conform_to_gmc_template(target_root_path: str | Path) -> bool:
    """True if *target_root_path* holds both ``GMC_mapset_<name>.qgz`` and
    ``GMC_geodatabase_<name>.gpkg`` (either folder layout)."""
    return (
        mapset_path(target_root_path).exists()
        and geodatabase_path(target_root_path).exists()
    )


def _crs(epsg) -> str:
    """``"EPSG:<n>"`` from an int, a numeric string or an ``"EPSG:<n>"`` string."""
    if epsg is None:
        epsg = DEFAULT_EPSG
    text = str(epsg).strip()
    return f"EPSG:{int(text)}" if text.isdigit() else text


def _empty_layer(columns: dict[str, str], crs: str) -> gpd.GeoDataFrame:
    data = {
        col: pd.Series([], dtype=object if dtype == "str" else dtype)
        for col, dtype in columns.items()
    }
    return gpd.GeoDataFrame(data, geometry=gpd.GeoSeries([], crs=crs), crs=crs)


def _layer_styles() -> pd.DataFrame:
    """The QGIS styles of the empty template, every row.

    Read with sqlite, not OGR: OGR sizes its read from the stored
    ``gpkg_ogr_contents.feature_count``, which QGIS does not always keep up to
    date, and a stale count silently drops the last rows.
    """
    con = sqlite3.connect(f"file:{EMPTY_TEMPLATE}?mode=ro", uri=True)
    try:
        styles = pd.read_sql_query("SELECT * FROM layer_styles ORDER BY id", con)
    finally:
        con.close()
    return styles.drop(columns=["id"])


def create_geodatabase(
    path: str | Path, epsg: int | str | None = None, overwrite: bool = False
) -> Path:
    """Write a fresh, empty GMC geodatabase at *path*.

    Every layer of :data:`LAYER_SCHEMAS` is written with zero rows, its
    columns typed and its CRS set to *epsg*; the QGIS ``layer_styles`` table
    is copied from the shipped empty template. Nothing else is copied.

    Also the way to start over on an existing project: rename the old
    ``GMC_geodatabase_<name>.gpkg``, create a new one here, then re-register
    with ``update_thumbs()`` and ``update_pairs()``.

    :param path: Target ``.gpkg`` file.
    :param epsg: CRS of every layer (EPSG code, int or string). ``None`` →
        EPSG:4326, the ``Session`` default.
    :param overwrite: Replace an existing file. Without it an existing file
        raises :class:`FileExistsError`.
    :returns: *path*.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
    crs = _crs(epsg)
    part = path.with_name(f"{path.stem}.part.gpkg")
    part.unlink(missing_ok=True)
    try:
        for layer, (geometry_type, columns) in LAYER_SCHEMAS.items():
            pyogrio.write_dataframe(
                _empty_layer(columns, crs),
                part,
                layer=layer,
                driver="GPKG",
                geometry_type=geometry_type,
            )
        pyogrio.write_dataframe(
            _layer_styles(), part, layer="layer_styles", driver="GPKG"
        )
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    logger.file(
        f"Geodatabase created ({crs}, {len(LAYER_SCHEMAS)} empty layers): {path}"
    )
    return path


def _add_prefilled_rows(path: Path, crs: str) -> None:
    """Append the "project" template's Geomorphs / Protomap rows, reprojected."""
    for layer in PREFILLED_LAYERS:
        rows = gpd.read_file(PROJECT_TEMPLATE, layer=layer, engine="pyogrio")
        if rows.empty:
            continue
        rows = rows.to_crs(crs)
        pyogrio.write_dataframe(rows, path, layer=layer, driver="GPKG", append=True)


def create_project(
    root: str | Path,
    epsg: int | str | None = None,
    template: str = "empty",
    overwrite: bool = False,
) -> Path:
    """Create the two project files of a GMC project in *root*.

    Writes ``GMC_geodatabase_<name>.gpkg`` and ``GMC_mapset_<name>.qgz``,
    ``<name>`` being the folder name. No pzone folder is made: those come
    with ``Session.insert_pzone``. Open the project with ``open_gmc_session``.

    :param root: Project folder. Its parent must exist; the folder itself is
        created if missing, and may exist if empty.
    :param epsg: CRS of every geodatabase layer. ``None`` → EPSG:4326, the
        ``Session`` default. Give the CRS you will open the session with, so
        stored and session CRS match.
    :param template: ``"empty"`` (default) for a geodatabase with no rows.
        ``"project"`` adds the Geomorphs (3 292) and Protomap (3 259) rows
        shipped with the old project template; kept for compatibility only.
    :param overwrite: On an existing project, replace both files. The old
        geodatabase is kept, renamed ``GMC_geodatabase_<name>_backup-<time>.gpkg``;
        pzone folders are never touched.
    :returns: *root*.
    :raises FileNotFoundError: The parent folder does not exist.
    :raises FileExistsError: *root* is already a project and *overwrite* is False.
    :raises ValueError: *root* holds something else, or *template* is unknown.
    """
    if template not in TEMPLATES:
        raise ValueError(f"template={template!r}: expected one of {TEMPLATES}")
    root = Path(root).resolve()
    if not root.parent.exists():
        raise FileNotFoundError(f"Invalid path: {root} (parent folder missing)")

    gpkg, qgz = geodatabase_path(root), mapset_path(root)
    if root.exists() and any(root.iterdir()):
        if not is_conform_to_gmc_template(root):
            raise ValueError(
                f"Something else exists at {root}. Please clean it or choose another path."
            )
        if not overwrite:
            raise FileExistsError(
                f"{root} is already a GMC project; pass overwrite=True to recreate "
                f"its geodatabase and mapset"
            )
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = gpkg.with_name(f"{gpkg.stem}_backup-{stamp}.gpkg")
        gpkg.rename(backup)
        logger.warning(f"Old geodatabase kept as {backup.name}")
    root.mkdir(exist_ok=True)

    crs = _crs(epsg)
    create_geodatabase(gpkg, crs, overwrite=True)
    if template == "project":
        _add_prefilled_rows(gpkg, crs)
    shutil.copyfile(MAPSET_TEMPLATE, qgz)
    logger.file(f"QGIS mapset copied: {qgz.name}")
    return root


def restore_missing_mapset(root: str | Path) -> bool:
    """Copy the mapset into a project that has its geodatabase but no ``.qgz``.

    Projects created in an existing empty folder before 0.9.x got no mapset
    and could not be reopened. Returns True if the file was restored.
    """
    gpkg, qgz = geodatabase_path(root), mapset_path(root)
    if gpkg.exists() and not qgz.exists():
        shutil.copyfile(MAPSET_TEMPLATE, qgz)
        logger.warning(f"{qgz.name} was missing (old project-creation bug); restored")
        return True
    return False
