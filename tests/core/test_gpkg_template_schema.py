#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_gpkg_template_schema.py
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
"""The geodatabase schema: layer columns, shipped templates, key columns.

``THUMB_LAYER_COLUMNS`` / ``PAIR_LAYER_COLUMNS`` are the one list of columns;
``to_pdserie`` emits them and every shipped template must carry them. The
templates drifted before (``th_res``, ``th_type``, ``pa_type`` were written by
the code but absent from both files), and this test stops that from
happening again. Fix a failure with ``tools/update_gpkg_templates.py``.
"""

from __future__ import annotations

import pathlib

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
import rasterio
from rasterio.transform import from_origin

from geomulticorr import open_gmc_session
from geomulticorr.core.pair import PAIR_LAYER_COLUMNS
from geomulticorr.core.session import project_template_location
from geomulticorr.core.thumb import THUMB_LAYER_COLUMNS

TEMPLATES = sorted(project_template_location.glob("GMC_geodatabase_*.gpkg"))
LAYERS = {"Thumbs": THUMB_LAYER_COLUMNS, "Pairs": PAIR_LAYER_COLUMNS}

EPSG = 32632
X0, Y0, RES, SIZE = 500000.0, 5100000.0, 3.0, 16
PZ = "Keypz"
DATES = ("2020-01-01", "2020-03-01", "2020-06-01")


def _fields(path, layer) -> set[str]:
    return set(pyogrio.read_info(str(path), layer=layer)["fields"])


class TestTemplates:
    def test_both_templates_are_shipped(self):
        names = {p.name for p in TEMPLATES}
        assert names == {"GMC_geodatabase_empty.gpkg", "GMC_geodatabase_project.gpkg"}

    @pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: p.stem)
    @pytest.mark.parametrize("layer", sorted(LAYERS))
    def test_template_carries_every_schema_column(self, template, layer):
        missing = set(LAYERS[layer]) - _fields(template, layer)
        assert not missing, (
            f"{template.name}:{layer} lacks {sorted(missing)}; "
            f"run tools/update_gpkg_templates.py"
        )

    @pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: p.stem)
    def test_template_is_not_in_wal_mode(self, template):
        """A WAL template leaves -wal/-shm files beside itself on every read."""
        assert template.read_bytes()[18:20] == b"\x01\x01"

    def test_no_sqlite_side_file_is_shipped(self):
        assert not list(project_template_location.glob("*.gpkg-*"))


# --------------------------------------------------------------------------- #
# A real project: keys written by update_thumbs / update_pairs, then backfill.
# --------------------------------------------------------------------------- #


def _write_thumb(path: pathlib.Path):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=SIZE,
        width=SIZE,
        count=1,
        dtype="uint8",
        crs=f"EPSG:{EPSG}",
        nodata=0,
        transform=from_origin(X0, Y0, RES, RES),
    ) as dst:
        dst.write(np.full((SIZE, SIZE), 7, dtype="uint8"), 1)


@pytest.fixture
def project(tmp_path):
    session = open_gmc_session(tmp_path / "keyproj", epsg_code=EPSG)
    w = SIZE * RES
    session.insert_pzone(
        [(X0, Y0 - w), (X0 + w, Y0 - w), (X0 + w, Y0), (X0, Y0)], PZ, "K"
    )
    optical = tmp_path / "keyproj" / PZ / "optical"
    optical.mkdir(parents=True, exist_ok=True)
    for date in DATES:
        _write_thumb(optical / f"{PZ}_{date}_planetscope.tif")
    session.update_thumbs()
    session.validate_all_thumbs()
    session.update_pairs(strategy="consecutive")
    return session


def _layer(session, name) -> gpd.GeoDataFrame:
    return gpd.read_file(session.path_geodb, layer=name, engine="pyogrio")


class TestKeysInTheLayers:
    def test_thumbs_layer_holds_th_key(self, project):
        thumbs = _layer(project, "Thumbs")
        assert len(thumbs) == len(DATES)
        for key, path in zip(thumbs["th_key"], thumbs["th_path"]):
            assert key == pathlib.Path(path).stem

    def test_pairs_layer_holds_the_three_keys(self, project):
        pairs = _layer(project, "Pairs")
        assert len(pairs) > 0
        for _, row in pairs.iterrows():
            assert row["pa_key"] == pathlib.Path(row["pa_path"]).name
            pz = row["pa_key"].split("_", 1)[0]
            rest = row["pa_key"].split("_", 1)[1].split("__")
            assert row["pa_left_key"] == f"{pz}_{rest[0]}"
            assert row["pa_right_key"] == f"{pz}_{rest[1]}"

    def test_signed_angles_are_float_nan_columns(self, project):
        for layer, col in (("Thumbs", "th_signed_angle"), ("Pairs", "pa_signed_angle")):
            values = _layer(project, layer)[col]
            assert values.dtype.kind == "f" and values.isna().all()

    def test_a_second_update_thumbs_keeps_th_key_on_old_rows(self, project):
        project.update_thumbs()
        thumbs = _layer(project, "Thumbs")
        assert thumbs["th_key"].notna().all() and (thumbs["th_key"] != "").all()

    def test_pairs_layer_holds_pa_strategy(self, project):
        assert set(_layer(project, "Pairs")["pa_strategy"]) == {"1:consecutive"}

    def test_layers_hold_every_schema_column(self, project):
        for layer, schema in LAYERS.items():
            assert set(schema) <= _fields(project.path_geodb, layer)


class TestBackfillKeys:
    def _strip(self, session):
        """Rewrite both layers as an older GeoMultiCorr wrote them."""
        thumbs = _layer(session, "Thumbs").drop(columns=["th_key", "th_signed_angle"])
        pairs = _layer(session, "Pairs").drop(
            columns=[
                "pa_key",
                "pa_left_key",
                "pa_right_key",
                "pa_signed_angle",
                "pa_strategy",
            ]
        )
        thumbs.to_file(session.path_geodb, layer="Thumbs")
        pairs.to_file(session.path_geodb, layer="Pairs")
        session._thumbs, session._pairs = thumbs, pairs
        return thumbs, pairs

    def test_fills_a_geodatabase_without_the_columns(self, project):
        thumbs, pairs = self._strip(project)
        counts = project.backfill_keys()
        assert counts == {"thumbs": len(thumbs), "pairs": len(pairs), "old_format": 0}
        th = _layer(project, "Thumbs")
        pa = _layer(project, "Pairs")
        assert list(th["th_key"]) == [pathlib.Path(p).stem for p in th["th_path"]]
        assert list(pa["pa_key"]) == [pathlib.Path(p).name for p in pa["pa_path"]]
        assert pa["pa_left_key"].str.startswith(f"{PZ}_").all()
        assert th["th_signed_angle"].isna().all() and pa["pa_signed_angle"].isna().all()
        # The call that made those pairs is unknown: empty, never a guess.
        assert pa["pa_strategy"].fillna("").eq("").all()

    def test_is_idempotent(self, project):
        self._strip(project)
        project.backfill_keys()
        before = pathlib.Path(project.path_geodb).stat().st_mtime_ns
        assert project.backfill_keys() == {"thumbs": 0, "pairs": 0, "old_format": 0}
        assert pathlib.Path(project.path_geodb).stat().st_mtime_ns == before

    def test_old_format_key_is_kept_and_warned(self, project, caplog_gmc):
        _, pairs = self._strip(project)
        old = str(pathlib.Path(pairs.loc[0, "pa_path"]).parent / f"{PZ}_2020-01-01-a_b")
        pairs.loc[0, "pa_path"] = old
        pairs.to_file(project.path_geodb, layer="Pairs")
        project._pairs = pairs
        counts = project.backfill_keys()
        assert counts["old_format"] == 1
        pa = _layer(project, "Pairs")
        assert pa.loc[0, "pa_key"] == f"{PZ}_2020-01-01-a_b"
        assert pa.loc[0, "pa_left_key"] in ("", None)
        assert "old format" in caplog_gmc.text

    def test_pz_name_restricts_the_pass(self, project):
        self._strip(project)
        assert project.backfill_keys(pz_name="Other") == {
            "thumbs": 0,
            "pairs": 0,
            "old_format": 0,
        }
