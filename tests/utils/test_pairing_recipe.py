#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_pairing_recipe.py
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
"""The pairing-recipe trace (TO_DO 04 #31), pure functions."""

from __future__ import annotations

import json

import numpy as np
import pytest

from geomulticorr.utils import _pairing_recipe as rc


def _params(**kw):
    base = dict(strategy="redundancy", max_step=1, append=False, pz_name="P")
    base.update(kw)
    return base


def test_filename_omits_opt():
    assert rc.recipe_filename("P") == "pairing_recipe_P.json"
    assert rc.recipe_filename("P", "hillshade") == "pairing_recipe_P_hillshade.json"


def test_strategy_tag():
    assert rc.strategy_tag(3, "similarity") == "3:similarity"


class TestCalls:
    def test_append_false_resets_append_true_appends(self):
        doc = rc.empty_recipe("P")
        assert rc.next_seq(doc, append=False) == 1
        doc = rc.add_call(doc, seq=1, params=_params(), pa_keys=["a", "b"], n_added=2)
        assert rc.next_seq(doc, append=True) == 2
        doc = rc.add_call(
            doc, seq=2, params=_params(append=True), pa_keys=["c"], n_added=1
        )
        assert [c["seq"] for c in doc["calls"]] == [1, 2]
        assert rc.next_seq(doc, append=False) == 1
        doc = rc.add_call(doc, seq=1, params=_params(), pa_keys=["d"], n_added=1)
        assert [c["pa_keys"] for c in doc["calls"]] == [["d"]]

    def test_call_content(self):
        call = rc.add_call(
            rc.empty_recipe("P"),
            seq=1,
            params=_params(max_dt_days=np.int64(730), couples=(("a", "b"),)),
            pa_keys=["k1", "k2"],
            n_added=1,
            figure="P/figures/pairs/x.png",
            extra={"similarity_run": "abc"},
        )["calls"][0]
        assert call["strategy"] == "redundancy"
        assert call["n_pairs"] == 2 and call["n_added"] == 1
        assert call["params"]["max_dt_days"] == 730
        assert type(call["params"]["max_dt_days"]) is int
        assert call["params"]["couples"] == [["a", "b"]]
        assert call["figure"] == "P/figures/pairs/x.png"
        assert call["similarity_run"] == "abc"

    def test_input_is_not_mutated(self):
        doc = rc.empty_recipe("P")
        rc.add_call(doc, seq=1, params=_params(), pa_keys=[], n_added=0)
        assert doc["calls"] == []
        assert rc.reset_recipe({"calls": [1]}) == {"calls": []}


class TestReadWrite:
    def test_round_trip_and_strict_json(self, tmp_path):
        doc = rc.add_call(
            rc.empty_recipe("P"),
            seq=1,
            params=_params(min_similarity=float("nan")),
            pa_keys=["a"],
            n_added=1,
        )
        path = rc.write_recipe(tmp_path / "sub" / "r.json", doc)
        assert path is not None and not path.with_suffix(".json.part").exists()
        text = path.read_text()
        assert "NaN" not in text
        back = rc.read_recipe(path)
        assert back["calls"][0]["params"]["min_similarity"] is None
        assert back["written_utc"]

    def test_write_failure_returns_none(self, tmp_path):
        (tmp_path / "r.json").mkdir()  # a folder where the file should go
        assert rc.write_recipe(tmp_path / "r.json", rc.empty_recipe("P")) is None

    def test_read_rejects_other_json(self, tmp_path):
        path = tmp_path / "r.json"
        path.write_text(json.dumps({"format": 99}))
        with pytest.raises(ValueError):
            rc.read_recipe(path)
        with pytest.raises(FileNotFoundError):
            rc.read_recipe(tmp_path / "absent.json")


def _two_calls():
    doc = rc.add_call(
        rc.empty_recipe("P"),
        seq=1,
        params=_params(sensor_filter="planetscope"),
        pa_keys=["a", "b"],
        n_added=2,
    )
    return rc.add_call(
        doc,
        seq=2,
        params=_params(
            strategy="manual", max_step=None, append=True, couples=[("x", "y")]
        ),
        pa_keys=["c", "d"],
        n_added=2,
        figure="f.png",
    )


def test_recipe_table():
    rows = rc.recipe_table(_two_calls())
    assert [list(r) for r in rows] == [list(rc.RECIPE_TABLE_COLUMNS)] * 2
    assert [r["strategy"] for r in rows] == ["redundancy", "manual"]
    assert rows[0]["sensor_filter"] == "planetscope" and rows[0]["n_couples"] is None
    assert rows[1]["n_couples"] == 1 and rows[1]["figure"] == "f.png"


def test_replay_params_splat_back():
    params = rc.replay_params(_two_calls())
    assert [p["strategy"] for p in params] == ["redundancy", "manual"]
    assert params[1]["couples"] == [("x", "y")]
    assert all(p["pz_name"] == "P" for p in params)
