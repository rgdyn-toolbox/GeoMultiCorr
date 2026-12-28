#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_plot_similarity_pair.py
# creation date: 2026-12-28.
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
"""Session.plot_similarity_pair and compute_thumbs_similarity(pair_plots=n)."""

from __future__ import annotations

import logging

import geopandas as gpd
import matplotlib.pyplot as plt
import pytest
from shapely.geometry import box

from tests.similarity.conftest import (
    EPSG,
    ORIGIN,
    PS_SAME_1,
    SPOT,
    make_similarity_project,
    scene,
    write_tif,
)

KW = dict(kernel=21, search=4, tile=32, progress=False, plots=False)


@pytest.fixture
def session(tmp_path):
    yield make_similarity_project(tmp_path)
    plt.close("all")


def _pair_files(session):
    folder = session.pz_dir("TestPz", "figures") / "similarity"
    return sorted(p.name for p in folder.glob("*_similarity_pair_*"))


def _name(left, right):
    left, right = (k.removeprefix("TestPz_") for k in (left, right))
    return f"TestPz_similarity_pair_{left}__{right}.png"


def _box(fig):
    return next(t.get_text() for t in fig.axes[2].texts if "Pearson" in t.get_text())


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def _add_moving_areas(session):
    session.build_reference_grid("TestPz", resolution=6.0)
    poly = box(ORIGIN[0], ORIGIN[1] - 150, ORIGIN[0] + 150, ORIGIN[1])
    session.load_moving_areas("TestPz", gpd.GeoDataFrame(geometry=[poly], crs=EPSG))


def test_written_with_the_stored_indices(session):
    f = session.compute_thumbs_similarity("TestPz", **KW)
    row = f[(f.left_key == SPOT) & (f.right_key == PS_SAME_1)].iloc[0]
    fig, path = session.plot_similarity_pair("TestPz", SPOT, PS_SAME_1)
    assert path.exists() and _pair_files(session) == [_name(SPOT, PS_SAME_1)]
    text = _box(fig)
    assert f"trial_peak_median = {row['trial_peak_median']:.2f}" in text
    assert f"n = {row['n_pixels']:,} pixels" in text


def test_reversed_couple_and_save_false(session):
    session.compute_thumbs_similarity("TestPz", **KW)
    fig, path = session.plot_similarity_pair("TestPz", PS_SAME_1, SPOT, save=False)
    assert path is None and _pair_files(session) == []
    assert fig.axes[0].get_title() == SPOT.removeprefix("TestPz_")  # earlier first


@pytest.mark.parametrize("grid", ["coarser", "reference"])
def test_draws_the_pixels_of_the_run(session, grid, caplog_gmc):
    """Same grid, moving areas and buffer as the run: the pixel counts agree."""
    _add_moving_areas(session)
    session.compute_thumbs_similarity("TestPz", grid=grid, moving_buffer=12.0, **KW)
    with caplog_gmc.at_level(logging.WARNING, logger="GMC"):
        fig, _ = session.plot_similarity_pair("TestPz", SPOT, PS_SAME_1, save=False)
    assert _warnings(caplog_gmc) == []
    assert fig.axes[2].get_title() == "stable ground"
    assert f"grid {3 if grid == 'coarser' else 6} m" in fig.get_suptitle()


def test_warns_when_the_pixels_changed_since_the_run(session, caplog_gmc):
    session.compute_thumbs_similarity("TestPz", **KW)
    _, ps = scene(seed=0)
    ps[:20] = 0  # no-data
    write_tif(session.thumb_dir("TestPz") / f"{PS_SAME_1}.tif", ps, 3.0)
    with caplog_gmc.at_level(logging.WARNING, logger="GMC"):
        session.plot_similarity_pair("TestPz", SPOT, PS_SAME_1, save=False)
    assert sum("overwrite=True" in m for m in _warnings(caplog_gmc)) == 1


def test_errors(session):
    with pytest.raises(FileNotFoundError, match="compute_thumbs_similarity"):
        session.plot_similarity_pair("TestPz", SPOT, PS_SAME_1)
    session.compute_thumbs_similarity("TestPz", **KW)
    with pytest.raises(KeyError, match="not in this similarity run"):
        session.plot_similarity_pair("TestPz", SPOT, "TestPz_1999-01-01_spot6")
    (session.thumb_dir("TestPz") / f"{PS_SAME_1}.tif").unlink()
    with pytest.raises(FileNotFoundError, match="thumb not found"):
        session.plot_similarity_pair("TestPz", SPOT, PS_SAME_1)


class TestPairPlots:
    def test_best_and_worst(self, session):
        f = session.compute_thumbs_similarity("TestPz", pair_plots=1, **KW)
        ranked = f.sort_values("score", ascending=False, kind="stable")
        ends = [ranked.iloc[0], ranked.iloc[-1]]
        expected = sorted(_name(r.left_key, r.right_key) for r in ends)
        assert _pair_files(session) == expected
        assert plt.get_fignums() == []

    def test_off_by_default(self, session):
        session.compute_thumbs_similarity("TestPz", **KW)
        assert _pair_files(session) == []

    def test_a_couple_is_drawn_once(self, session):
        """More figures asked than couples: every couple once, reused run included."""
        session.compute_thumbs_similarity("TestPz", **KW)
        session.compute_thumbs_similarity("TestPz", pair_plots=50, **KW)
        assert len(_pair_files(session)) == 6

    def test_custom_moving_areas_are_the_ones_drawn(self, session, caplog_gmc):
        """They are not stored in the trace, but the call that has them uses them."""
        poly = box(ORIGIN[0], ORIGIN[1] - 150, ORIGIN[0] + 150, ORIGIN[1])
        areas = gpd.GeoDataFrame(geometry=[poly], crs=EPSG)
        with caplog_gmc.at_level(logging.WARNING, logger="GMC"):
            session.compute_thumbs_similarity(
                "TestPz", moving_areas=areas, pair_plots=1, **KW
            )
        assert _warnings(caplog_gmc) == [] and len(_pair_files(session)) == 2

    def test_a_failed_figure_never_raises(self, session, monkeypatch, caplog_gmc):
        from geomulticorr.utils import gmc_functions

        def _boom(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(gmc_functions, "plot_similarity_pair", _boom)
        with caplog_gmc.at_level(logging.WARNING, logger="GMC"):
            f = session.compute_thumbs_similarity("TestPz", pair_plots=2, **KW)
        assert len(f) == 6 and _pair_files(session) == []
        assert sum("Similarity pair figures" in m for m in _warnings(caplog_gmc)) == 1

    def test_negative_raises(self, session):
        with pytest.raises(ValueError, match="pair_plots"):
            session.compute_thumbs_similarity("TestPz", pair_plots=-1, **KW)
