#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_batch_report.py
# creation date: 2026-12-23.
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
"""Batch methods print the main steps only, and raise no RuntimeWarning (TO_DO/05 A.0, A.4)."""

import logging
import warnings

import numpy as np
import pytest
import rasterio
from affine import Affine

import geomulticorr.corrections as gc
from geomulticorr._logging import logger, severity
from geomulticorr.core._batch_report import (
    BatchWarnings,
    first_items,
    log_done,
    log_failures,
    log_skipped,
)
from tests.similarity.conftest import EPSG, make_similarity_project

SHAPE = (80, 90)


def _messages(caplog, level=None):
    return [
        r.getMessage() for r in caplog.records if level is None or r.levelno == level
    ]


def _main_lines(caplog):
    """Lines below WARNING, without the bar's own (progress.py) lines."""
    return [
        r.getMessage()
        for r in caplog.records
        if logging.DEBUG < severity(r.levelno) < logging.WARNING
        and not r.pathname.endswith("progress.py")
    ]


class TestHelpers:
    def test_first_items_counts_the_rest(self):
        assert first_items(["a", "b", "c"]) == "a, b, c"
        assert first_items(list("abcde")) == "a, b, c (+2 more)"

    def test_many_failures_give_one_console_line(self, caplog_gmc):
        with caplog_gmc.at_level(logging.INFO, logger="GMC"):
            log_failures("Similarity", [(f"p{i}", "boom") for i in range(5)])
        assert _messages(caplog_gmc) == [
            "Similarity: 5 failed: p0: boom; p1: boom; p2: boom (+2 more)"
        ]

    def test_the_full_list_is_at_debug_level(self, caplog_gmc):
        with caplog_gmc.at_level(logging.DEBUG, logger="GMC"):
            log_skipped("Extraction", "no file", ["a", "b", "c", "d"])
        assert len(_messages(caplog_gmc, logging.DEBUG)) == 4
        assert _messages(caplog_gmc, logging.WARNING) == [
            "Extraction: 4 skipped, no file: a, b, c (+1 more)"
        ]

    def test_nothing_to_report_logs_nothing(self, caplog_gmc):
        log_failures("X", [])
        log_skipped("X", "why", [])
        assert not caplog_gmc.records

    def test_done_hides_zero_counts_except_the_first(self, caplog_gmc):
        log_done("Extraction", 0.0, extracted=0, already_done=2, failed=0)
        assert _messages(caplog_gmc)[0].endswith("— 0 extracted, 2 already done")


class TestBatchWarnings:
    def test_a_repeated_log_warning_is_shown_once_then_counted(self, caplog_gmc):
        with BatchWarnings("Corrections"):
            for _ in range(4):
                logger.warning("DEM misaligned\n  details")
            logger.warning("something else")
        assert _messages(caplog_gmc) == [
            "DEM misaligned\n  details",
            "something else",
            "Corrections: shown once, raised 4 times: DEM misaligned",
        ]
        logger.warning("after")  # the filter is gone
        logger.warning("after")
        assert _messages(caplog_gmc).count("after") == 2

    def test_errors_are_never_collapsed(self, caplog_gmc):
        with BatchWarnings("Corrections"):
            logger.error("same")
            logger.error("same")
        assert _messages(caplog_gmc) == ["same", "same"]

    def test_python_warnings_are_counted_per_item(self, caplog_gmc, recwarn):
        with BatchWarnings("Extraction") as notes:
            for _ in range(3):
                with notes.item():
                    warnings.warn("nodata not set\nlong advice", UserWarning)
        assert _messages(caplog_gmc) == [
            "Extraction: 3 Python warning(s): UserWarning: nodata not set ×3"
        ]
        assert not recwarn.list

    def test_deprecations_stay_out_of_the_console(self, caplog_gmc):
        with BatchWarnings("X") as notes, notes.item():
            warnings.simplefilter("always")
            warnings.warn("use @", PendingDeprecationWarning)
        assert not caplog_gmc.records

    def test_the_filters_in_force_are_respected(self, caplog_gmc):
        with warnings.catch_warnings(), BatchWarnings("X") as notes:
            warnings.simplefilter("ignore", UserWarning)
            warnings.filterwarnings("error", category=RuntimeWarning)
            with notes.item():
                warnings.warn("ignored by the user", UserWarning)
            with pytest.raises(RuntimeWarning), notes.item():
                warnings.warn("escalated", RuntimeWarning)
        assert not caplog_gmc.records

    def test_disabled_lets_everything_through(self, caplog_gmc):
        with BatchWarnings("X", enabled=False) as notes:
            logger.warning("w")
            logger.warning("w")
            with pytest.warns(UserWarning, match="seen"), notes.item():
                warnings.warn("seen", UserWarning)
        assert _messages(caplog_gmc) == ["w", "w"]


def _write_disparity(path, kind, origin):
    """An ASP-like ``-F.tif``: 3 float32 bands, 0 = no match, no nodata tag."""
    rng = np.random.default_rng(3)
    dx = rng.normal(0.5, 0.2, SHAPE).astype("float32")
    dy = rng.normal(-0.3, 0.2, SHAPE).astype("float32")
    valid = np.ones(SHAPE, dtype=bool)
    valid[:, :12] = valid[30:40, 30:50] = False  # an empty border and a hole
    if kind == "empty":
        valid[:] = False
    profile = dict(
        driver="GTiff", height=SHAPE[0], width=SHAPE[1], dtype="float32",
        crs=f"EPSG:{EPSG}", transform=Affine(3, 0, origin[0], 0, -3, origin[1]),
    )  # fmt: skip
    with rasterio.open(path, "w", count=3, **profile) as dst:
        for band, data in enumerate((dx, dy, np.ones(SHAPE, "float32")), 1):
            dst.write(np.where(valid, data, 0).astype("float32"), band)
    ncc = path.with_name(path.name.replace("-F.tif", "-F-ncc.tif"))
    with rasterio.open(ncc, "w", count=1, nodata=-32768, **profile) as dst:
        dst.write(np.where(valid, 0.8, 0).astype("float32"), 1)


@pytest.fixture
def project(tmp_path):
    """Pairs with a normal, a fully empty and (all others) a missing disparity."""
    session = make_similarity_project(tmp_path)
    session.update_pairs(strategy="redundancy", max_step=99)
    pairs = session.get_pairs()
    assert len(pairs) >= 6
    for pair, kind in zip(pairs, ("normal", "empty")):
        pair.pa_path.mkdir(parents=True, exist_ok=True)
        b = session._pzone_vector("TestPz").bounds
        _write_disparity(pair.pa_disparity_f_path, kind, (b.left, b.top))
    return session


@pytest.fixture
def dem(project):
    import geoutils as gu

    b = project._pzone_vector("TestPz").bounds
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    z = 1000 + 2.0 * xx + 1.5 * yy + 20 * np.sin(xx / 7.0)
    return gu.Raster.from_array(
        z.astype("float32"),
        transform=Affine(3, 0, b.left, 0, -3, b.top),
        crs=EPSG,
        nodata=-9999,
    )


PIPELINES = {
    "median+toporamp": lambda: gc.MedianCentering() + gc.TopoRampCorrection(),
    "ramp+topo": lambda: gc.RampCorrection() + gc.TopoCorrection(),
    "sloperamp": lambda: gc.SlopeRampCorrection(),
    "directional": lambda: gc.DirectionalBiasCorrection(),
}


class TestBatchMethods:
    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize("resolution", [None, 3.0])
    def test_extraction(self, project, caplog_gmc, resolution):
        n = len(project.get_pairs())
        with warnings.catch_warnings(record=True) as caught:
            out = project.extract_pairs_raw_displacements(
                target_resolution=resolution, print_summary=False
            )
        assert sum(v is not None for v in out.values()) == 2
        assert not [w for w in caught if w.category is UserWarning]
        assert len(_main_lines(caplog_gmc)) <= 5
        problems = _messages(caplog_gmc, logging.WARNING)
        assert len(problems) == 1
        assert f"{n - 2} skipped, disparity raster not found" in problems[0]
        assert not _messages(caplog_gmc, logging.ERROR)

    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize("name", sorted(PIPELINES))
    def test_corrections(self, project, dem, caplog_gmc, name):
        project.extract_pairs_raw_displacements(save_plot=False, print_summary=False)
        caplog_gmc.clear()
        out = project.apply_pairs_corrections(
            PIPELINES[name](), gc.CCFilter(0.2), dem=dem, moving_areas=None,
            print_summary=False,
        )  # fmt: skip
        assert len(_main_lines(caplog_gmc)) <= 5
        # The normal pair is corrected; the empty one is refused with a clear reason.
        assert sum(bool(v) for v in out.values()) == 1
        errors = _messages(caplog_gmc, logging.ERROR)
        assert len(errors) == 1 and "Too few" in errors[0]
        # one aggregated line for the pairs without input, no Python warning
        problems = _messages(caplog_gmc, logging.WARNING)
        assert len(problems) == 1 and "EW/NS rasters not found" in problems[0]


def test_an_empty_raster_has_a_nan_shift():
    from geomulticorr.corrections.fit import compute_shift

    empty = np.ma.masked_all((4, 4), dtype="float32")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert np.isnan(compute_shift(empty, np.ones((4, 4), dtype=bool), "median"))
