#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_corrections_frame.py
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
"""Corrections frame: NMAD per pair and step, gains, and the two gain figures (TO_DO/05 B.2)."""

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from geomulticorr.utils._corrections_frame import (  # noqa: E402
    CORRECTIONS_FRAME_COLUMNS,
    corrections_gain_frame,
    corrections_gain_summary,
    nmad_column,
    pair_gains,
    step_gains,
)
from geomulticorr.utils.gmc_functions import (  # noqa: E402
    plot_correction_gain,
    plot_corrections_summary,
)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _block(ew, ns):
    return {"ew": {"nmad": ew}, "ns": {"nmad": ns}}


def _js(key="a", stable=True, sensors=("spot6", "planetscope"), scale=1.0, **meta):
    js = {
        "metadata": {
            "pair_key": key,
            "pzone": "P",
            "left_sensor": sensors[0],
            "right_sensor": sensors[1],
            "dt_days": 365,
            **meta,
        },
        "raw_corr_stats": _block(9.0, 9.0),
        "correction_stats": {
            "MedianCentering": _block(9.0, 9.0),
            "RampCorrection": _block(8.0, 8.0),
        },
        "final_corrected_stats": _block(8.0, 8.0),
    }
    if stable:
        js["raw_corr_stats_stable"] = _block(3.0, 4.0)
        js["correction_stats_stable"] = {
            "MedianCentering": _block(3.0, 4.0),
            "RampCorrection": _block(1.5 * scale, 2.0 * scale),
        }
    return js


def test_one_row_per_step_and_component():
    frame = corrections_gain_frame([_js()])
    assert tuple(frame.columns) == CORRECTIONS_FRAME_COLUMNS
    assert len(frame) == 6
    assert list(frame["step"].unique()) == ["raw", "MedianCentering", "RampCorrection"]
    assert set(frame["sensor"]) == {"planetscope+spot6"}  # sorted, not by date
    last = frame[(frame["order"] == 2) & (frame["comp"] == "NS")].iloc[0]
    assert (last["nmad_all"], last["nmad_stable"]) == (8.0, 2.0)


def test_gains_are_measured_on_stable_ground():
    frame = corrections_gain_frame([_js()])
    (pair,) = pair_gains(frame).to_dict("records")
    assert (pair["raw"], pair["final"]) == (5.0, 2.5)  # hypot(3, 4) and half of it
    assert pair["gain"] == pair["gain_ew"] == pair["gain_ns"] == 50
    steps = step_gains(frame).groupby("step")["gain"].median()
    assert steps.to_dict() == {"MedianCentering": 0, "RampCorrection": 50}


def test_falls_back_to_all_pixels_only_without_any_stable_ground():
    without = corrections_gain_frame([_js(stable=False)])
    assert nmad_column(without) == "nmad_all"
    assert corrections_gain_summary(without)["ground"] == "all valid pixels"
    mixed = corrections_gain_frame([_js(), _js("b", stable=False)])
    info = corrections_gain_summary(mixed)
    assert (info["n_pairs"], info["n_left_out"]) == (1, 1)


def test_a_pair_that_got_worse_is_counted():
    info = corrections_gain_summary(corrections_gain_frame([_js(), _js("b", scale=3)]))
    assert info["n_worse"] == 1
    assert info["step_gain_pct"] == {"MedianCentering": 0.0, "RampCorrection": 0.0}


def test_steps_left_by_a_longer_run_are_dropped():
    js = _js()
    js["correction_stats"]["SlopeRampCorrection"] = _block(1.0, 1.0)
    assert "SlopeRampCorrection" not in set(corrections_gain_frame([js])["step"])


def test_same_key_of_two_image_types_stays_two_pairs():
    frame = corrections_gain_frame([_js(), _js(image_type="hillshade", scale=2)])
    assert sorted(pair_gains(frame)["gain"]) == [0, 50]


def test_missing_and_zero_values():
    broken = _js("b")
    broken["correction_stats_stable"]["RampCorrection"]["ew"]["nmad"] = None
    zero = _js("c")
    zero["raw_corr_stats_stable"] = _block(0.0, 0.0)
    frame = corrections_gain_frame([{}, {"correction_stats": {}}, broken, zero, _js()])
    assert set(frame["pa_key"]) == {"a", "b", "c"}
    # a missing final value must not be replaced by the step before it
    assert set(pair_gains(frame)["pa_key"]) == {"a", "c"}
    assert corrections_gain_summary(frame)["median_gain_pct"] == 50


def test_empty_frame():
    frame = corrections_gain_frame([])
    assert tuple(frame.columns) == CORRECTIONS_FRAME_COLUMNS
    info = corrections_gain_summary(frame)
    assert info["n_pairs"] == 0 and info["median_gain_pct"] is None
    with pytest.raises(ValueError, match="no pair"):
        plot_corrections_summary(frame)
    with pytest.raises(ValueError, match="no correction statistics"):
        plot_correction_gain({})
    assert plt.get_fignums() == []


@pytest.mark.parametrize("stable, where", [(True, "stable"), (False, "all valid")])
def test_pair_figure(stable, where):
    fig, ax = plot_correction_gain(_js(stable=stable))
    assert [t.get_text() for t in ax.get_xticklabels()][0] == "raw"
    assert where in ax.get_ylabel()
    ew = ax.lines[0].get_ydata()
    assert np.allclose(ew, [3, 3, 1.5] if stable else [9, 9, 8])
    _, same = plt.subplots()
    assert plot_correction_gain(_js(), ax=same)[1] is same


def test_summary_figure():
    pairs = [_js(), _js("b", sensors=("spot6", "spot6"), scale=3)]
    pairs.append(_js("c", stable=False))
    fig = plot_corrections_summary(corrections_gain_frame(pairs), fig_name="P")
    left, right = fig.axes
    labels = [t.get_text() for t in left.get_legend().get_texts()]
    assert labels[:2] == ["planetscope+spot6 (1)", "spot6 (1)"]
    assert left.get_xlim() == left.get_ylim()
    ticks = [t.get_text() for t in right.get_xticklabels()]
    assert ticks == ["MedianCentering", "RampCorrection"]
    title = fig._suptitle.get_text()
    assert title.startswith("P\n2 pairs, median NMAD gain 0 %")
    assert "1 worse" in title and "1 without stable ground left out" in title
