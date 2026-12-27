#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_corrections_summary.py
# creation date: 2026-12-26.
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
"""Session side of the correction gain: frame, figure file, no stale steps (TO_DO/05 B.2)."""

import geoutils as gu
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from affine import Affine  # noqa: E402

import geomulticorr.corrections as gc  # noqa: E402
from geomulticorr.core import session as gmc_session  # noqa: E402
from geomulticorr.stats import stats as gmc_stats  # noqa: E402
from tests.similarity.conftest import make_similarity_project  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def project(tmp_path):
    """``(session, pairs)``; the first pair has raw maps with a ramp."""
    session = make_similarity_project(tmp_path)
    session.update_pairs(strategy="redundancy", max_step=1)
    pairs = session.get_pairs()
    pair = pairs[0]
    pair.pa_path.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(1).normal(5, 0.2, (60, 80))
    data = (noise + 0.1 * np.arange(80)).astype("float32")
    raster = gu.Raster.from_array(
        data, transform=Affine(3, 0, 900_000, 0, -3, 6_450_000), crs=2154, nodata=0
    )
    raster.to_file(pair.pa_ew_path)
    raster.to_file(pair.pa_ns_path)
    return session, pairs


def _correct(pair, corrections, fp=gc.OutlierFilter((-50, 50))):
    gmc_session._correct_one_pair(
        pair, {}, fp=fp and gc.FilterPipeline([fp]), correction_pipeline=corrections,
        kwargs={}, save_plot=False, plot_opts=gmc_session.PLOT_LEVELS["light"],
        ew_corr=pair.pa_path / "ew.tif", ns_corr=pair.pa_path / "ns.tif",
    )  # fmt: skip


def test_a_new_run_forgets_the_steps_of_the_last_one(project):
    _, (pair, *_) = project
    _correct(pair, gc.RampCorrection() + gc.MedianCentering())
    _correct(pair, gc.MedianCentering())
    js = gmc_stats.load_pair_stats(pair)
    for section in ("correction_stats", "correction_stats_stable"):
        assert list(js[section]) == ["MedianCentering"]
    _correct(pair, gc.MedianCentering(), fp=None)
    js = gmc_stats.load_pair_stats(pair)
    assert not js["raw_corr_stats_stable"] and not js["final_corrected_stats_stable"]
    assert js["metadata"]["pair_key"] == pair.pa_key  # other sections are kept


def test_figure_is_written_in_the_pzone_folder(project, caplog_gmc):
    session, (pair, other, *_) = project
    with pytest.raises(ValueError, match="no corrected pair"):
        session.plot_corrections_summary()
    _correct(pair, gc.MedianCentering() + gc.RampCorrection())
    other.pa_path.mkdir(parents=True, exist_ok=True)
    other.pa_stats_path.write_text("{ broken")

    frame = session.corrections_gain_frame()
    assert set(frame["pa_key"]) == {pair.pa_key}
    assert "1 pair(s) with an unreadable stats file" in caplog_gmc.text

    fig, path = session.plot_corrections_summary()
    folder = session.pz_dir("TestPz", "figures") / "corrections"
    assert path == folder / "TestPz_corrections_summary.png"
    assert path.stat().st_size > 0
    assert "1 pairs" in fig._suptitle.get_text()

    year = pair.pa_key.split("_")[1][:4]
    _, path = session.plot_corrections_summary(["/testpz/", year], image_type="opt")
    assert path.name == f"TestPz_corrections_summary_{year}.png"
    assert session.plot_corrections_summary(save=False)[1] is None
