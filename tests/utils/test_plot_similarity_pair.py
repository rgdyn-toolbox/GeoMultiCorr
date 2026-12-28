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
"""plot_similarity_pair: the control figure of one couple of images."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from geomulticorr.similarity.metrics import pearson, spearman
from geomulticorr.utils import gmc_functions as gmc_fn
from tests.similarity.conftest import texture


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def images():
    left = 400 + 80 * texture(96, seed=0)
    noise = np.random.default_rng(1).normal(size=left.shape)
    return left, 3 * left + 200 + 30 * noise


def _box(fig):
    return next(t.get_text() for t in fig.axes[2].texts if "Pearson" in t.get_text())


def _lines(fig):
    return {line.get_label(): line for line in fig.axes[2].get_lines()}


def test_box_gives_the_indices_of_the_masked_pixels(images):
    left, right = images
    keep = np.ones(left.shape, bool)
    keep[:30] = False
    right[:30] = right[:30][::-1]  # the excluded ground does not agree
    text = _box(gmc_fn.plot_similarity_pair(left, right, mask=keep))
    r = pearson(left, right, keep)
    assert f"Pearson r = {r:.2f}" in text and f"R² = {r**2:.2f}" in text
    assert f"{spearman(left, right, keep):.2f}" in text
    assert f"n = {keep.sum():,} pixels" in text
    assert f"{pearson(left, right):.2f}" != f"{r:.2f}"  # the mask matters here
    assert "trial_peak_median" not in text  # not measured, so not shown


def test_report_is_written_as_given(images):
    report = {
        "pearson": -0.5,
        "spearman": None,
        "trial_peak_median": 0.71,
        "coh_mean": np.nan,
        "n_pixels": 1234,
    }
    text = _box(gmc_fn.plot_similarity_pair(*images, report=report))
    assert "R² = 0.25" in text and "Pearson r = -0.50" in text
    assert "Spearman ρ = nan" in text and "coh_mean = nan" in text
    assert "trial_peak_median = 0.71" in text and "n = 1,234 pixels" in text


def test_one_to_one_line_removes_gain_and_offset(images):
    left, _ = images
    fig = gmc_fn.plot_similarity_pair(left, 3 * left + 200)
    line = _lines(fig)["1:1 after gain and offset"]
    np.testing.assert_allclose(line.get_ydata(), 3 * line.get_xdata() + 200)
    assert "1:1 (raw values)" not in _lines(fig)  # other units: out of the view


def test_raw_line_is_drawn_when_the_units_agree(images):
    left, _ = images
    assert "1:1 (raw values)" in _lines(gmc_fn.plot_similarity_pair(left, left + 5))


def test_sample_and_preview_do_not_change_the_indices(images):
    full = gmc_fn.plot_similarity_pair(*images, sample=None, preview_px=None)
    light = gmc_fn.plot_similarity_pair(*images, sample=500, preview_px=32)
    assert _box(full) == _box(light)
    assert light.axes[0].images[0].get_array().shape == (32, 32)
    assert light.axes[2].collections[0].get_array().sum() <= 500


@pytest.mark.parametrize("case", ["no common pixel", "all masked", "constant"])
def test_degenerate_images_are_drawn(images, case):
    left, right = images
    mask = None
    if case == "no common pixel":
        left[:48], right[48:] = np.nan, np.nan
    elif case == "all masked":
        mask = np.zeros(left.shape, bool)
    else:
        right[:] = 7.0
    fig = gmc_fn.plot_similarity_pair(left, right, mask=mask)
    fig.canvas.draw()
    assert "Pearson r = nan" in _box(fig)


def test_shapes_must_match(images):
    with pytest.raises(ValueError, match="same grid"):
        gmc_fn.plot_similarity_pair(images[0], images[1][:-1])
