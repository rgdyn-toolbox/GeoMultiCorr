#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_create_project.py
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
"""``create_project`` / ``create_geodatabase`` and how ``Session`` uses them.

Regression covered here: a project created in an *existing empty* folder got
its geodatabase but no ``.qgz``, so the next ``open_gmc_session`` failed
``is_conform_to_gmc_template``.
"""

from __future__ import annotations

import sqlite3

import geopandas as gpd
import pyogrio
import pytest

from geomulticorr import create_geodatabase, create_project, open_gmc_session
from geomulticorr.core import _project
from geomulticorr.core.pair import PAIR_LAYER_COLUMNS
from geomulticorr.core.session import is_conform_to_gmc_template
from geomulticorr.core.thumb import THUMB_LAYER_COLUMNS

LAYERS = ("Pzones", "Pairs", "Thumbs", "Geomorphs", "Spines", "Xzones", "Protomap")


def _layers(path) -> dict[str, str | None]:
    return {name: gtype for name, gtype in pyogrio.list_layers(str(path))}


def _files(root):
    return _project.geodatabase_path(root), _project.mapset_path(root)


class TestCreateGeodatabase:
    def test_writes_every_layer_with_zero_rows(self, tmp_path):
        path = create_geodatabase(tmp_path / "g.gpkg", 32632)
        layers = _layers(path)
        assert set(LAYERS) <= set(layers)
        for layer in LAYERS:
            info = pyogrio.read_info(str(path), layer=layer)
            assert info["features"] == 0
            assert info["crs"] == "EPSG:32632"

    def test_geometry_types_match_the_templates(self, tmp_path):
        built = _layers(create_geodatabase(tmp_path / "g.gpkg", 2154))
        shipped = _layers(_project.EMPTY_TEMPLATE)
        assert {l: built[l] for l in LAYERS} == {l: shipped[l] for l in LAYERS}

    @pytest.mark.parametrize("layer", LAYERS)
    def test_columns_match_the_shipped_template(self, tmp_path, layer):
        """The five layers without to_pdserie are listed by hand: pin them."""
        built = pyogrio.read_info(
            str(create_geodatabase(tmp_path / "g.gpkg")), layer=layer
        )
        shipped = pyogrio.read_info(str(_project.EMPTY_TEMPLATE), layer=layer)
        assert set(built["fields"]) == set(shipped["fields"])

    def test_thumbs_and_pairs_columns_are_the_code_schema(self, tmp_path):
        path = create_geodatabase(tmp_path / "g.gpkg")
        for layer, schema in (
            ("Thumbs", THUMB_LAYER_COLUMNS),
            ("Pairs", PAIR_LAYER_COLUMNS),
        ):
            assert list(pyogrio.read_info(str(path), layer=layer)["fields"]) == list(
                schema
            )

    def test_copies_every_qgis_style(self, tmp_path):
        path = create_geodatabase(tmp_path / "g.gpkg")
        query = (
            "SELECT f_table_name, styleName, styleQML FROM layer_styles ORDER BY rowid"
        )
        with (
            sqlite3.connect(path) as built,
            sqlite3.connect(f"file:{_project.EMPTY_TEMPLATE}?mode=ro", uri=True) as ref,
        ):
            assert built.execute(query).fetchall() == ref.execute(query).fetchall()

    def test_default_crs_is_the_session_default(self, tmp_path):
        path = create_geodatabase(tmp_path / "g.gpkg")
        assert pyogrio.read_info(str(path), layer="Thumbs")["crs"] == "EPSG:4326"

    @pytest.mark.parametrize("epsg", [32632, "32632", "EPSG:32632"])
    def test_epsg_spellings(self, tmp_path, epsg):
        path = create_geodatabase(tmp_path / "g.gpkg", epsg)
        assert pyogrio.read_info(str(path), layer="Pairs")["crs"] == "EPSG:32632"

    def test_refuses_an_existing_file(self, tmp_path):
        path = create_geodatabase(tmp_path / "g.gpkg")
        with pytest.raises(FileExistsError):
            create_geodatabase(path)
        create_geodatabase(path, 32632, overwrite=True)
        assert pyogrio.read_info(str(path), layer="Pairs")["crs"] == "EPSG:32632"
        assert not list(tmp_path.glob("*.part*"))


class TestCreateProject:
    def test_missing_folder(self, tmp_path):
        root = create_project(tmp_path / "newproj", epsg=32632)
        assert is_conform_to_gmc_template(root)
        assert sorted(p.name for p in root.iterdir()) == [
            "GMC_geodatabase_newproj.gpkg",
            "GMC_mapset_newproj.qgz",
        ]

    def test_existing_empty_folder_gets_the_mapset_too(self, tmp_path):
        """The regression: an empty existing folder used to get no .qgz."""
        root = tmp_path / "emptyproj"
        root.mkdir()
        create_project(root)
        gpkg, qgz = _files(root)
        assert gpkg.exists() and qgz.exists()

    def test_missing_parent_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            create_project(tmp_path / "no" / "proj")

    def test_existing_project_is_refused_then_recreated(self, tmp_path):
        root = create_project(tmp_path / "proj")
        (root / "Pz").mkdir()
        with pytest.raises(FileExistsError):
            create_project(root)
        create_project(root, epsg=32632, overwrite=True)
        gpkg, _ = _files(root)
        assert pyogrio.read_info(str(gpkg), layer="Thumbs")["crs"] == "EPSG:32632"
        assert (root / "Pz").is_dir()  # pzone folders are never touched
        assert len(list(root.glob("GMC_geodatabase_proj_backup-*.gpkg"))) == 1

    def test_foreign_folder_raises_value_error(self, tmp_path):
        root = tmp_path / "foreign"
        root.mkdir()
        (root / "notes.txt").write_text("x")
        with pytest.raises(ValueError, match="Something else exists"):
            create_project(root)

    def test_unknown_template(self, tmp_path):
        with pytest.raises(ValueError, match="template"):
            create_project(tmp_path / "p", template="full")

    def test_project_template_keeps_its_rows_reprojected(self, tmp_path):
        root = create_project(tmp_path / "p", epsg=32632, template="project")
        gpkg, _ = _files(root)
        for layer in _project.PREFILLED_LAYERS:
            built = pyogrio.read_info(str(gpkg), layer=layer)
            shipped = pyogrio.read_info(str(_project.PROJECT_TEMPLATE), layer=layer)
            assert built["features"] == shipped["features"] > 0
            assert built["crs"] == "EPSG:32632"

    def test_empty_template_has_no_rows(self, tmp_path):
        gpkg, _ = _files(create_project(tmp_path / "p"))
        for layer in LAYERS:
            assert pyogrio.read_info(str(gpkg), layer=layer)["features"] == 0


class TestSessionCreation:
    def test_reopen_after_creation_in_an_empty_folder(self, tmp_path):
        root = tmp_path / "proj"
        root.mkdir()
        open_gmc_session(root, epsg_code=32632)
        session = open_gmc_session(root, epsg_code=32632)
        assert session.path_qgis_project.exists()

    def test_default_is_the_empty_geodatabase_in_the_session_crs(self, tmp_path):
        session = open_gmc_session(tmp_path / "proj", epsg_code=32632)
        assert session._geomorphs.empty
        info = pyogrio.read_info(str(session.path_geodb), layer="Pzones")
        assert info["crs"] == "EPSG:32632"

    @pytest.mark.parametrize(
        "kwargs", [{"template": "project"}, {"empty_geodatabase": False}]
    )
    def test_the_prefilled_template_is_still_reachable(self, tmp_path, kwargs):
        session = open_gmc_session(tmp_path / "proj", epsg_code=32632, **kwargs)
        assert len(session._geomorphs) > 0

    def test_empty_geodatabase_true_still_means_empty(self, tmp_path):
        session = open_gmc_session(
            tmp_path / "proj", epsg_code=32632, empty_geodatabase=True
        )
        assert session._geomorphs.empty

    def test_a_lost_mapset_is_restored(self, tmp_path):
        root = tmp_path / "proj"
        open_gmc_session(root, epsg_code=32632)
        _project.mapset_path(root).unlink()
        session = open_gmc_session(root, epsg_code=32632)
        assert session.path_qgis_project.exists()

    def test_inserted_pzone_is_stored_in_the_project_crs(self, tmp_path):
        """Stored CRS == session CRS: the cause of the "502 columns" quirk is gone."""
        session = open_gmc_session(tmp_path / "proj", epsg_code=32632)
        x0, y0, w = 500000.0, 5100000.0, 1500.0
        session.insert_pzone(
            [(x0, y0 - w), (x0 + w, y0 - w), (x0 + w, y0), (x0, y0)], "Utm", "U"
        )
        stored = gpd.read_file(session.path_geodb, layer="Pzones", engine="pyogrio")
        assert stored.crs.to_epsg() == 32632
        assert stored.total_bounds.tolist() == [x0, y0 - w, x0 + w, y0]
