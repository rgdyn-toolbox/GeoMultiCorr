#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_plot_similarity_before_after.py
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
"""plot_similarity_before_after: an index before correlation vs what ASP achieved."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from geomulticorr.utils import gmc_functions as gmc_fn

METRIC = "trial_peak_median"


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def frame():
    x = np.linspace(0.5, 0.9, 10)
    return pd.DataFrame(
        {
            "cross_sensor": [True, False] * 5,
            METRIC: x,
            f"{METRIC}_raw": x + 0.05,
            f"{METRIC}_corr": x[::-1],
            "coh_mean": x,
            "coh_mean_raw": x,
            "ncc_median": x + 0.1,
            "nmad_corr_ew_m": 3 - x,
            "nmad_corr_ns_m": 4 - 2 * x,
        }
    )


def _labels(ax):
    return ax.get_legend_handles_labels()[1]


def test_rho_of_each_panel(frame):
    raw, corr, ncc, nmad = gmc_fn.plot_similarity_before_after(frame).axes
    assert raw.get_title() == "ρ = 1.00 (n = 10)"
    assert corr.get_title() == "ρ = -1.00 (n = 10)"
    assert ncc.get_title() == "ρ = 1.00 (n = 10)"
    assert nmad.get_title() == "EW: ρ = -1.00 (n = 10), NS: ρ = -1.00 (n = 10)"


def test_groups_and_one_to_one_line(frame):
    axes = gmc_fn.plot_similarity_before_after(frame).axes
    assert _labels(axes[0]) == ["same sensor", "cross-sensor", "1:1"]
    assert sum(len(c.get_offsets()) for c in axes[0].collections) == 10
    assert "1:1" in _labels(axes[2]) and "1:1" not in _labels(axes[3])
    axes = gmc_fn.plot_similarity_before_after(frame, "coh_mean").axes
    assert "1:1" not in _labels(axes[2])  # a coherence is not an NCC


def test_missing_values_and_missing_corrections(frame):
    frame.loc[0, f"{METRIC}_raw"] = np.nan
    before = frame.drop(columns=[f"{METRIC}_corr", "nmad_corr_ew_m", "nmad_corr_ns_m"])
    raw, corr, _, nmad = gmc_fn.plot_similarity_before_after(before).axes
    assert "(n = 9)" in raw.get_title()
    for ax in (corr, nmad):
        assert [t.get_text() for t in ax.texts] == ["not measured"]


def test_metric_without_a_value_after_correlation(frame):
    frame["score"] = 0.5
    with pytest.raises(ValueError, match="score"):
        gmc_fn.plot_similarity_before_after(frame, "score")
