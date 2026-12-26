#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_final_figure.py
# creation date: 2026-12-24.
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
"""The final corrected figure: raw layout, raw colour scale; and the dashboard (TO_DO/05 B.1)."""

import numpy as np
import pytest
from affine import Affine

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import geoutils as gu  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

import geomulticorr.corrections as gc  # noqa: E402
from geomulticorr.core import session as gmc_session  # noqa: E402
from geomulticorr.utils import gmc_functions as fn  # noqa: E402
from geomulticorr.utils.gmc_functions import (  # noqa: E402
    get_rounded_limits,
    plot_show_corrected_results,
    plot_show_final_results,
    plot_show_raw_results,
    shared_disp_limit,
)
from tests.similarity.conftest import make_similarity_project  # noqa: E402

SHAPE = (60, 80)
TRANSFORM = Affine(3.0, 0.0, 740000.0, 0.0, -3.0, 9840000.0)


def _raster(scale, offset=0.0, hole=False):
    data = np.random.default_rng(1).normal(offset, scale, SHAPE).astype("float32")
    data = np.ma.array(data, mask=np.zeros(SHAPE, bool))
    if hole:
        data[:, :60] = 0
        data[:, :60] = np.ma.masked
    return gu.Raster.from_array(data, transform=TRANSFORM, crs=32717, nodata=0)


@pytest.fixture(autouse=True)
def _no_leaked_figure():
    yield
    left = plt.get_fignums()
    plt.close("all")
    assert left == []


def _map(fig, title):
    (ax,) = [a for a in fig.axes if a.get_title() == title]
    return ax


def test_limits_ignore_nodata_pixels():
    # 3/4 of the pixels are nodata, stored as 0: they used to pull the limit down
    r = _raster(0.1, offset=4.0, hole=True)
    assert get_rounded_limits(r) == pytest.approx(4.16, abs=0.05)


def test_final_figure_has_the_raw_layout_and_colour_limits():
    x_raw, y_raw = _raster(1.0, 5.0), _raster(1.0, -2.0)
    raw = plot_show_raw_results(x_raw, y_raw, None)
    vlim = shared_disp_limit(x_raw, y_raw)
    final = plot_show_final_results(_raster(0.3), _raster(0.3), None, vlim=vlim)
    assert vlim == 7
    assert len(raw.axes) == len(final.axes)
    for comp in ("EW", "NS"):
        a = _map(raw, f"Raw {comp}-Disp").images[0].get_clim()
        b = _map(final, f"Corr. {comp}-Disp").images[0].get_clim()
        assert a == b == (-7, 7)
    plt.close(raw)
    plt.close(final)


def test_nmad_ellipse_has_the_announced_half_width():
    x, y = _raster(1.0), _raster(2.0)
    fig = plot_show_raw_results(x, y, None)
    ax = _map(fig, "Pixel-wise displacement density")
    (ellipse,) = [p for p in ax.patches if isinstance(p, Ellipse)]
    assert ellipse.width / 2 == pytest.approx(fn.nmad(np.asarray(x.data).ravel()))
    plt.close(fig)


def test_histogram_bars_have_one_width_and_are_not_cut():
    narrow = np.random.default_rng(0).normal(0, 1, 20_000)
    wide = np.random.default_rng(1).normal(0, 2, 20_000)
    wide[0] = 500  # one outlier used to make the EW bars wider than the NS ones
    fig, ax, stats = fn.plot_diff_histogram([wide, narrow], ["EW", "NS"], bins=50)
    bars = list(ax.patches)
    assert len(bars) == 100
    assert np.ptp([p.get_width() for p in bars]) == pytest.approx(0, abs=1e-9)
    assert max(p.get_height() for p in bars) < ax.get_ylim()[1]
    assert stats[0]["std"] > 3  # the statistics still count the outlier
    plt.close(fig)


@pytest.mark.parametrize("value", [0.0, np.nan])
def test_histogram_of_constant_or_empty_maps(value):
    fig, ax, _ = fn.plot_diff_histogram([np.full(50, value)] * 2, ["EW", "NS"])
    assert ax.get_xlim()[0] < ax.get_xlim()[1]
    plt.close(fig)


def test_final_figure_draws_no_outline_on_the_maps():
    fig = plot_show_final_results(_raster(1.0), _raster(1.0), None)
    for comp in ("EW", "NS"):
        ax = _map(fig, f"Corr. {comp}-Disp")
        assert not ax.collections and not ax.lines
    plt.close(fig)


DENSITY = "Displacement density ({})"
HIST = "Corrected displacement histograms"


def _counts(ax):
    (hexbin,) = ax.collections
    return hexbin.get_array().sum()


@pytest.mark.parametrize("preview_px", [None, 40])
def test_dashboard_shows_all_pixels_then_the_stable_ones(preview_px):
    keep = np.ones(SHAPE, bool)
    keep[:, :40] = False  # moving ground: half of the map
    x, y = _raster(1.0), _raster(1.0)
    x.data[:, :40] += 6
    fig = plot_show_corrected_results(
        x, y, x, x_stable=keep, y_stable=keep, preview_px=preview_px
    )
    titles = [a.get_title() for a in fig.axes if a.get_title()]
    assert len(titles) == len(set(titles)) == 9  # 3 x 3, no empty panel
    all_, stable = (
        _map(fig, DENSITY.format(k)) for k in ("all corrected", "stable area")
    )
    assert _counts(stable) == _counts(all_) / 2
    # same cells and colours, so the counts of the two panels compare
    assert all_.collections[0].get_clim() == stable.collections[0].get_clim()
    paths = [a.collections[0].get_paths()[0].vertices for a in (all_, stable)]
    assert np.allclose(*paths)
    h_all, h_stable = _map(fig, HIST), _map(fig, f"{HIST} (stable area)")
    assert h_all.get_xlim() == h_stable.get_xlim()
    med_all, med_stable = (
        float(h.texts[0].get_text().split("median:")[1]) for h in (h_all, h_stable)
    )
    assert abs(med_stable) < 0.3 and med_all > 1  # the moving half is left out
    plt.close(fig)


def test_dashboard_without_any_stable_pixel():
    none = np.zeros(SHAPE, bool)
    fig = plot_show_corrected_results(
        _raster(1.0), _raster(1.0), None, x_stable=none, y_stable=none
    )
    fig.canvas.draw()
    plt.close(fig)


@pytest.fixture
def pair(tmp_path):
    """A pair of a real project, with raw maps but no correlation output."""
    session = make_similarity_project(tmp_path)
    session.update_pairs(strategy="redundancy", max_step=1)
    p = session.get_pairs()[0]
    p.pa_path.mkdir(parents=True, exist_ok=True)
    _raster(1.0, 5.0).to_file(p.pa_ew_path)
    _raster(1.0, -2.0).to_file(p.pa_ns_path)
    return p


def _figure(pair, name):
    return pair.pa_path / f"{pair.pa_key}_{name}.jpg"


def _correct(pair, fp):
    return gmc_session._correct_one_pair(
        pair, {}, fp=fp, correction_pipeline=gc.MedianCentering(), kwargs={},
        save_plot=True, plot_opts=gmc_session.PLOT_LEVELS["light"],
        ew_corr=pair.pa_path / "ew.tif", ns_corr=pair.pa_path / "ns.tif",
    )  # fmt: skip


@pytest.mark.parametrize("with_mask", [True, False])
def test_corrections_write_the_final_figure(pair, monkeypatch, caplog_gmc, with_mask):
    seen = {}
    real = fn.plot_show_final_results

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(fn, "plot_show_final_results", spy)
    fp = gc.FilterPipeline([gc.OutlierFilter((-20, 20))]) if with_mask else None
    _correct(pair, fp)
    assert _figure(pair, "final_disp").stat().st_size > 0
    assert _figure(pair, "corrections_disp").exists()
    assert seen["vlim"] == 7  # the scale of the raw maps, not of the corrected ones
    where = "stable ground" if with_mask else "all pixels"
    assert where in seen["nmad_text"]
    if with_mask:
        assert "?" not in seen["nmad_text"]
    assert not [r for r in caplog_gmc.records if r.levelname == "WARNING"]


def test_a_failing_figure_never_costs_the_rasters(pair, monkeypatch, caplog_gmc):
    def boom(*a, **k):
        raise RuntimeError("no figure")

    monkeypatch.setattr(fn, "plot_show_final_results", boom)
    out = _correct(pair, None)
    assert out["ew"].exists() and out["ns"].exists()
    assert _figure(pair, "corrections_disp").exists()
    assert "Could not save the final figure: no figure" in caplog_gmc.text
