#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# conftest.py
# creation date: 2026-11-19.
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
"""A stub session recording every call, and a minimal config on a temp project."""

from __future__ import annotations

import pathlib

import pandas as pd
import pytest

from geomulticorr.cli.config import RunConfig


class StubSession:
    """Just enough of ``Session`` for the stages; every call is recorded."""

    def __init__(self, root: pathlib.Path, pzones=("Alpha",)):
        self.root = root
        self.calls: list[tuple[str, dict]] = []
        self.pzones = list(pzones)
        self.results: dict = {}

    def _rec(self, name, **kwargs):
        self.calls.append((name, kwargs))

    def called(self, name):
        return [kw for n, kw in self.calls if n == name]

    # ── read side ──────────────────────────────────────────────────────── #
    def get_pzones_overview(self, pz_name=""):
        return pd.DataFrame(
            {"pz_name": self.pzones, "pz_shortname": self.pzones, "pz_surf": 1.0}
        )

    def get_pairs_overview(self, criterias="", image_type=None):
        pz = self.pzones[0]
        base = self.root / pz / "image_correlation"
        return pd.DataFrame(
            {
                "pa_pz_name": [pz, pz],
                "pa_path": [
                    str(base / f"{pz}_2020-01-01_spot6__2021-01-01_spot7"),
                    str(base / f"{pz}_2021-01-01_spot7__2022-01-01_spot6"),
                ],
                "pa_left_date": ["2020-01-01", "2021-01-01"],
                "pa_right_date": ["2021-01-01", "2022-01-01"],
                "pa_left_sensor": ["spot6", "spot7"],
                "pa_right_sensor": ["spot7", "spot6"],
                "pa_dt_days": ["366", "365"],
                "pa_direction": ["forward", "forward"],
                "pa_status": ["corrected", "corrected"],
                "pa_ew_nmad_raw": [0.8, 1.2],
                "pa_ns_nmad_raw": [0.7, 1.0],
                "pa_ew_nmad_corr": [0.4, 0.9],
                "pa_ns_nmad_corr": [0.3, float("nan")],
            }
        )

    def get_thumbs_overview(self, criterias=""):
        return pd.DataFrame(
            {
                "th_date": ["2020-01-01", "2021-01-01", "2022-01-01"],
                "th_sensor": ["spot6", "spot7", "spot6"],
                "th_res": [1.5, 1.5, 1.5],
                "th_type": ["opt", "opt", "dem"],
            }
        )

    def get_moving_areas(self, pz):
        self._rec("get_moving_areas", pz=pz)
        return "MOVING"

    def pz_dir(self, pz, kind=None):
        return self.root / pz / (kind or "")

    def pairing_recipe_path(self, pz, image_type="opt"):
        return self.root / pz / "image_correlation" / f"pairing_recipe_{pz}.json"

    def load_pairing_recipe(self, pz, image_type="opt"):
        # One recorded call per update_pairs call made so far, like the real trace.
        calls = [
            {
                "seq": i + 1,
                "strategy": kw["strategy"],
                "params": dict(kw),
                "n_pairs": 2,
                "n_added": 2,
                "pa_keys": ["a", "b"],
                "figure": f"{pz}/figures/pairs/net_call{i + 1}.png",
            }
            for i, kw in enumerate(self.called("update_pairs"))
        ]
        return {"format": 1, "pz_name": pz, "image_type": image_type, "calls": calls}

    # ── write side ─────────────────────────────────────────────────────── #
    def update_pairs(self, **kwargs):
        self._rec("update_pairs", **kwargs)

    def save_pairs_figure(self, view, **kwargs):
        self._rec("save_pairs_figure", view=view, **kwargs)
        return {"png": self.root / "figures" / f"{view}.png"}

    def extract_pairs_raw_displacements(self, **kwargs):
        self._rec("extract_pairs_raw_displacements", **kwargs)
        return self.results.get("extract", {"a": {"ok": 1}, "b": None})

    def apply_pairs_corrections(
        self, correction_pipeline=None, filter_pipeline=None, **kwargs
    ):
        self._rec(
            "apply_pairs_corrections",
            correction_pipeline=correction_pipeline,
            filter_pipeline=filter_pipeline,
            **kwargs,
        )
        return {"a": {"ew": "x"}, "b": {"ew": "y"}}

    def corrections_gain_frame(self, criterias="", image_type=None):
        from geomulticorr.utils._corrections_frame import corrections_gain_frame

        self._rec("corrections_gain_frame", criterias=criterias, image_type=image_type)
        block = lambda v: {"ew": {"nmad": v}, "ns": {"nmad": v}}  # noqa: E731
        return corrections_gain_frame(
            {
                "metadata": {"pair_key": key, "pzone": self.pzones[0]},
                "raw_corr_stats": block(2.0),
                "correction_stats": {"RampCorrection": block(1.5)},
                "raw_corr_stats_stable": block(1.0),
                "correction_stats_stable": {"RampCorrection": block(0.5)},
            }
            for key in ("a", "b")
        )

    def plot_corrections_summary(self, criterias="", image_type=None, save=True):
        import matplotlib.pyplot as plt

        self._rec("plot_corrections_summary", criterias=criterias)
        return plt.figure(), self.root / "Alpha" / "figures" / "gain.png"

    def prepare_pairs_correlation(self, **kwargs):
        self._rec("prepare_pairs_correlation", **kwargs)
        return ["s1", "s2"]

    def launch_pairs_correlation(
        self,
        criterias="",
        cluster=None,
        dry_run=False,
        overwrite=False,
        image_type=None,
    ):
        self._rec(
            "launch_pairs_correlation",
            criterias=criterias,
            cluster=cluster,
            dry_run=dry_run,
            overwrite=overwrite,
            image_type=image_type,
        )
        return [0, 1]

    def sync_pairs_after_cluster(self, **kwargs):
        self._rec("sync_pairs_after_cluster", **kwargs)


@pytest.fixture
def stub_session(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    return StubSession(root)


@pytest.fixture
def make_cfg(stub_session):
    def _make(**sections) -> RunConfig:
        data = {"project": {"path": str(stub_session.root)}, "pzones": ["Alpha"]}
        data.update(sections)
        return RunConfig.model_validate(data)

    return _make
