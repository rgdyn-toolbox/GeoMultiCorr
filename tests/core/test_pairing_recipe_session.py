#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_pairing_recipe_session.py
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
"""``update_pairs`` writes the pairing recipe and ``pa_strategy`` (TO_DO 04 #31)."""

from __future__ import annotations

import json
import pathlib

import geopandas as gpd
import matplotlib.pyplot as plt
import pytest

import geomulticorr.utils._pairing_recipe as rc
from tests.similarity.conftest import PS_SAME_1, PS_SAME_2, make_similarity_project

PZ = "TestPz"


@pytest.fixture
def session(tmp_path):
    return make_similarity_project(tmp_path)


def _layer(session) -> gpd.GeoDataFrame:
    return gpd.read_file(session.path_geodb, layer="Pairs", engine="pyogrio")


def _calls(session, image_type="opt"):
    return session.load_pairing_recipe(PZ, image_type)["calls"]


def test_path_is_in_image_correlation(session):
    path = session.pairing_recipe_path(PZ)
    assert path.parent == session.pz_dir(PZ, "image_correlation")
    assert path.name == "pairing_recipe_TestPz.json"
    assert session.pairing_recipe_path(PZ, "dem").name.endswith("_dem.json")


def test_no_recipe_is_an_empty_one(session):
    assert session.load_pairing_recipe(PZ) == rc.empty_recipe(PZ, "opt")


def test_append_appends_and_a_reset_keeps_one_call(session):
    session.update_pairs("consecutive")
    session.update_pairs("step", max_step=2, max_dt_days="2Y", append=True)
    calls = _calls(session)
    assert [(c["seq"], c["strategy"]) for c in calls] == [
        (1, "consecutive"),
        (2, "step"),
    ]
    # Resolved arguments: "2Y" is stored as days, every argument is there.
    assert calls[1]["params"]["max_dt_days"] == 730
    assert {"append", "image_type", "couples", "per_image"} <= set(calls[1]["params"])
    # step re-produces the 3 consecutive pairs: only the 2 others are new.
    assert calls[0]["n_pairs"] == 3 and calls[1]["n_pairs"] == 5
    assert calls[1]["n_added"] == 2
    assert set(calls[1]["pa_keys"]) == set(_layer(session)["pa_key"])

    session.update_pairs("consecutive")
    calls = _calls(session)
    assert [(c["seq"], c["strategy"]) for c in calls] == [(1, "consecutive")]


def test_pa_strategy_names_the_creating_call(session):
    session.update_pairs("consecutive")
    session.update_pairs("step", max_step=2, append=True)
    layer = _layer(session)
    assert layer["pa_strategy"].value_counts().to_dict() == {
        "1:consecutive": 3,
        "2:step": 2,
    }


def test_manual_couples_are_stored_as_lists(session):
    session.update_pairs("manual", couples=[(PS_SAME_1, PS_SAME_2)])
    (call,) = _calls(session)
    assert call["params"]["couples"] == [[PS_SAME_1, PS_SAME_2]]
    assert call["n_pairs"] == 2  # both directions
    assert set(_layer(session)["pa_strategy"]) == {"1:manual"}


def test_save_figure_writes_and_records_it(session):
    n_figs = len(plt.get_fignums())
    session.update_pairs("consecutive", save_figure=True)
    (call,) = _calls(session)
    path = pathlib.Path(session.path_root) / call["figure"]
    assert path.exists() and path.suffix == ".png"
    assert path.parent == session.pz_dir(PZ, "figures") / "pairs"
    assert path.stem.endswith("_call1")
    assert len(plt.get_fignums()) == n_figs


def test_no_figure_by_default(session):
    session.update_pairs("consecutive")
    assert _calls(session)[0]["figure"] is None


def test_figure_failure_is_logged_not_raised(session, monkeypatch, caplog_gmc):
    def boom(*a, **k):
        raise RuntimeError("no figure")

    monkeypatch.setattr(session, "save_pairs_figure", boom)
    layer = session.update_pairs("consecutive", save_figure=True)
    assert len(layer) == 3
    assert _calls(session)[0]["figure"] is None
    assert "not saved" in caplog_gmc.text


def test_write_failure_is_logged_not_raised(session, monkeypatch, caplog_gmc):
    monkeypatch.setattr(rc, "write_recipe", lambda *a, **k: None)
    layer = session.update_pairs("consecutive")
    assert len(layer) == 3 and len(_layer(session)) == 3
    assert not session.pairing_recipe_path(PZ).exists()
    assert "Pairing recipe of TestPz not written" in caplog_gmc.text


def test_unreadable_recipe_restarts(session, caplog_gmc):
    path = session.pairing_recipe_path(PZ)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    session.update_pairs("consecutive", append=True)
    assert [c["seq"] for c in _calls(session)] == [1]
    assert "unreadable" in caplog_gmc.text


def test_append_false_resets_the_other_recipes(session):
    other = session.pairing_recipe_path(PZ, "dem")
    doc = rc.add_call(
        rc.empty_recipe(PZ, "dem"),
        seq=1,
        params={"strategy": "consecutive", "append": False},
        pa_keys=["x"],
        n_added=1,
    )
    rc.write_recipe(other, doc)
    session.update_pairs("consecutive", append=True)
    assert len(json.loads(other.read_text())["calls"]) == 1  # append: untouched
    session.update_pairs("consecutive")
    assert json.loads(other.read_text())["calls"] == []


def test_similarity_call_records_the_run(session):
    session.compute_thumbs_similarity(
        PZ, kernel=21, search=4, tile=32, progress=False, plots=False
    )
    session.update_pairs("similarity", min_similarity=0.0)
    (call,) = _calls(session)
    runs = json.loads(session.similarity_path(PZ).read_text())["runs"]
    assert call["similarity_run"] in runs
    assert call["params"]["min_similarity"] == 0.0


def test_stash_still_splats(session):
    """The seven-key explorer stash still commits (new arguments are defaulted)."""
    session.explore_pairs_strategy(
        strategy="consecutive", interactive=False, savefig=False
    )
    session.update_pairs(**session._last_pairs_params)
    (call,) = _calls(session)
    assert call["strategy"] == "consecutive" and call["params"]["pz_name"] == ""
