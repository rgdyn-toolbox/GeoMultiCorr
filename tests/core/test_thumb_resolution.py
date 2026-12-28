#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_thumb_resolution.py
# creation date: 2026-09-14.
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
"""The ``th_res`` column on the Thumbs layer.

Resolution is read from each file's **header**, not from ``sieve_bulk``'s
``target_resolution`` argument: that argument is never persisted, and
``register_existing_thumbs`` bypasses the sieve entirely, so a value recorded
from it would be absent or wrong for those thumbs. The header is what ASP will
actually see.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import rasterio

from rasterio.transform import from_origin

from geomulticorr.core.thumb import Thumb


def _write_raster(path, res: float = 3.0, size: int = 8):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="uint16",
        crs="EPSG:32717",
        transform=from_origin(500000, 9800000, res, res),
    ) as dst:
        dst.write(np.ones((size, size), dtype="uint16"), 1)
    return path


@pytest.fixture
def thumb_file(tmp_path):
    return _write_raster(tmp_path / "Chimborazo_2020-01-01_planetscope.tif", res=3.0)


class TestThumbResolution:
    def test_reads_the_header(self, thumb_file):
        assert Thumb(thumb_file).th_res == pytest.approx(3.0)

    def test_is_a_real_float(self, thumb_file):
        """A mixed dtype would quietly turn the GPKG column to object."""
        assert isinstance(Thumb(thumb_file).th_res, float)

    def test_reflects_the_actual_file_not_a_nominal_sensor_value(self, tmp_path):
        """A resampled thumb must report what it really is."""
        path = _write_raster(
            tmp_path / "Chimborazo_2020-02-01_planetscope.tif", res=1.5
        )
        assert Thumb(path).th_res == pytest.approx(1.5)

    def test_positive_even_though_north_up_rasters_have_negative_y_scale(
        self, thumb_file
    ):
        assert Thumb(thumb_file).th_res > 0

    def test_unreadable_resolution_degrades_to_nan(self, thumb_file):
        """One odd header must not block registering a whole project."""

        class _NoRes:
            res = ()

        assert np.isnan(Thumb._read_resolution(_NoRes()))

    @pytest.mark.parametrize("broken", [object(), None])
    def test_read_resolution_never_raises(self, broken):
        assert np.isnan(Thumb._read_resolution(broken))


class TestToPdserie:
    def test_carries_th_key(self, thumb_file):
        assert Thumb(thumb_file).to_pdserie()["th_key"] == thumb_file.stem

    def test_signed_angle_is_a_nan_float_placeholder(self, thumb_file):
        value = Thumb(thumb_file).to_pdserie()["th_signed_angle"]
        assert isinstance(value, float) and np.isnan(value)

    def test_keys_are_the_layer_schema_in_order(self, thumb_file):
        from geomulticorr.core.thumb import THUMB_LAYER_COLUMNS

        keys = list(Thumb(thumb_file).to_pdserie().index)
        assert keys == [*THUMB_LAYER_COLUMNS, "geometry"]

    def test_carries_th_res(self, thumb_file):
        assert Thumb(thumb_file).to_pdserie()["th_res"] == pytest.approx(3.0)

    def test_th_res_is_float_in_the_serie(self, thumb_file):
        assert isinstance(Thumb(thumb_file).to_pdserie()["th_res"], float)

    def test_schema_is_otherwise_unchanged(self, thumb_file):
        """Adding a column must not disturb the existing ones (th_type added 0.6.x,
        th_key and th_signed_angle 0.9.x)."""
        keys = set(Thumb(thumb_file).to_pdserie().index)
        assert keys == {
            "th_pz_name",
            "th_key",
            "th_path",
            "th_sensor",
            "th_date",
            "th_year",
            "th_date_dec",
            "th_date_datetime",
            "th_valid",
            "th_res",
            "th_type",
            "th_signed_angle",
            "geometry",
        }


class TestLayerRoundTrip:
    """``update_thumbs`` keeps existing rows in full and appends new ones, so a
    concatenation of both must not produce an object column."""

    def test_concat_of_old_and_new_rows_stays_float(self, thumb_file):
        new = pd.DataFrame([Thumb(thumb_file).to_pdserie()])
        # a row as it comes back from the GPKG: float64 already
        old = pd.DataFrame({"th_path": ["/other.tif"], "th_res": [1.5]})
        merged = pd.concat([old, new], ignore_index=True)
        assert pd.api.types.is_float_dtype(merged["th_res"])

    def test_missing_column_on_old_rows_becomes_nan_not_string(self, thumb_file):
        new = pd.DataFrame([Thumb(thumb_file).to_pdserie()])
        old = pd.DataFrame({"th_path": ["/other.tif"]})  # pre-th_res layer
        merged = pd.concat([old, new], ignore_index=True)
        assert pd.api.types.is_float_dtype(merged["th_res"])
        assert np.isnan(merged["th_res"].iloc[0])


class TestThumbDelegates:
    """One-line wrappers around gdal / geoutils."""

    def test_repr_names_the_object(self, thumb_file):
        text = repr(Thumb(thumb_file))
        assert "GMC_Thumb" in text
        assert "Chimborazo" in text
        assert "planetscope" in text

    def test_get_ds_opens_a_gdal_dataset(self, thumb_file):
        ds = Thumb(thumb_file).get_ds()
        assert ds is not None
        assert ds.RasterXSize == ds.RasterYSize

    def test_get_ds_without_gdal_raises_with_install_hint(
        self, thumb_file, monkeypatch
    ):
        """pip install has no osgeo: get_ds says how to get it."""
        import geomulticorr.core.thumb as gmc_thumb

        thumb = Thumb(thumb_file)  # built while GDAL is there; only get_ds needs it
        monkeypatch.setattr(gmc_thumb, "gdal", None)
        with pytest.raises(ImportError, match="conda install -c conda-forge gdal"):
            thumb.get_ds()

    def test_get_raster_returns_a_geoutils_raster(self, thumb_file):
        import geoutils as gu

        ras = Thumb(thumb_file).get_raster()
        assert isinstance(ras, gu.Raster)
        assert ras.res[0] == pytest.approx(3.0)

    def test_show_info_delegates_to_raster_info(self, thumb_file, monkeypatch):
        import geoutils as gu

        calls = []
        monkeypatch.setattr(gu.Raster, "info", lambda self, *a, **k: calls.append(1))
        Thumb(thumb_file).show_info()
        assert calls == [1]

    def test_plot_delegates_to_raster_plot(self, thumb_file, monkeypatch):
        import geoutils as gu

        calls = []
        monkeypatch.setattr(gu.Raster, "plot", lambda self, *a, **k: calls.append(1))
        Thumb(thumb_file).plot()
        assert calls == [1]
