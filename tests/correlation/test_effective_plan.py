#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# test_effective_plan.py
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
"""The effective correlation plan ``prepare_pairs_correlation`` writes.

Every prepare leaves a trace of what each pair actually got after
``scalar -> group -> override``, in
``<pz>/image_correlation/correlation_plan_<name>[_<type>]_effective.json``:
a run started with scalar arguments alone used to leave none. Driven with the
stub session of ``test_prepare_per_pair.py`` plus ``pz_dir``.
"""

from __future__ import annotations

import json
import os
import pathlib
import types
from unittest.mock import patch

import numpy as np
import pytest

from geomulticorr.cli.record import StageRecord
from geomulticorr.cli.stages import correlate as correlate_stage
from geomulticorr.core.session import Session
from geomulticorr.correlation._correlation_plan import (
    SCALAR_GROUP,
    build_correlation_plan,
    build_effective_plan,
    effective_plan_path,
    plan_path,
    read_correlation_plan,
    write_correlation_plan,
)
from geomulticorr.utils._corrparams_frame import corrparams_frame_from_plan

PZ = "Pz"


class _StubPair:
    def __init__(self, key: str, root: pathlib.Path, dt: int, pa_type="opt"):
        self.pa_key = key
        self.pa_pz_name = PZ
        self.pa_type = pa_type
        self.pa_dt_days = dt
        sub = root / PZ / "image_correlation"
        self.pa_path = (sub if pa_type == "opt" else sub / pa_type) / key
        self.pa_left = types.SimpleNamespace(th_res=3.0, th_sensor="planetscope")
        self.pa_right = types.SimpleNamespace(th_res=3.0, th_sensor="planetscope")

    def get_status(self):
        return "clipped"

    def check_corr_outputs(self):
        return {"disparity": False}

    def clip(self):
        pass


def _session(tmp_path, specs=(("a", 30), ("b", 400)), pa_type="opt", pz_dir=None):
    pairs = [_StubPair(k, tmp_path, dt, pa_type) for k, dt in specs]
    session = types.SimpleNamespace(
        get_pairs=lambda criterias="", image_type=None: list(pairs),
        _corr_params_changed=lambda *a, **kw: Session._corr_params_changed(
            session, *a, **kw
        ),
        pz_dir=pz_dir or (lambda pz, kind=None: tmp_path / pz / "image_correlation"),
        pairs=pairs,
    )
    return session


def _prepare(session, **kwargs):
    def _fake_write(pair, **kw):
        path = pair.pa_path / f"{pair.pa_key}_CorrelationJob.sh"
        path.write_text("# fake\n")
        return path

    with (
        patch("shutil.which", return_value="/fake/parallel_stereo"),
        patch(
            "geomulticorr.correlation.correlation.ASP.write_bash_script",
            side_effect=_fake_write,
        ),
    ):
        return Session.prepare_pairs_correlation(session, print_summary=False, **kwargs)


def _effective(tmp_path, name="prepared", pa_type="opt") -> dict:
    return read_correlation_plan(
        effective_plan_path(tmp_path / PZ / "image_correlation", name, pa_type)
    )


class TestWithoutAPlan:
    def test_writes_one_scalar_group_with_every_pair(self, tmp_path):
        session = _session(tmp_path)
        _prepare(session, corr_kernel=(15, 15))
        doc = _effective(tmp_path)
        assert doc["kind"] == "effective" and doc["name"] == "prepared"
        assert doc["pzone"] == PZ and doc["image_type"] == "opt"
        assert list(doc["groups"]) == [SCALAR_GROUP]
        assert doc["groups"][SCALAR_GROUP]["n_pairs"] == 2
        assert doc["groups"][SCALAR_GROUP]["params"]["corr_kernel"] == [15, 15]
        assert [p["pa_key"] for p in doc["pairs"]] == ["a", "b"]
        assert {p["source"] for p in doc["pairs"]} == {"scalar"}
        assert doc["overrides"] == {} and doc["input_plan"] is None

    def test_pair_rows_carry_facts_params_and_action(self, tmp_path):
        session = _session(tmp_path)
        _prepare(session)
        row = _effective(tmp_path)["pairs"][1]
        assert row["dt_days"] == 400 and row["resolution_m"] == 3.0
        assert row["sensor_i"] == row["sensor_j"] == "planetscope"
        assert row["params"]["corr_kernel"] == [21, 21]
        assert row["action"] == "written"

    def test_a_second_call_records_reused_scripts(self, tmp_path):
        session = _session(tmp_path)
        _prepare(session)
        _prepare(session)
        assert {p["action"] for p in _effective(tmp_path)["pairs"]} == {"reused"}

    def test_frame_is_rebuilt_from_the_effective_plan(self, tmp_path):
        session = _session(tmp_path)
        _prepare(session, corr_kernel=(15, 15), corr_search=(-40, -40, 40, 40))
        frame = corrparams_frame_from_plan(_effective(tmp_path))
        assert list(frame["pa_key"]) == ["a", "b"]
        assert set(frame["group"]) == {SCALAR_GROUP}
        assert set(frame["kernel_px"]) == {15}
        assert set(frame["search_px"]) == {40.0}

    def test_stash_lists_the_written_file(self, tmp_path):
        session = _session(tmp_path)
        _prepare(session)
        assert session._last_effective_plans == [
            effective_plan_path(tmp_path / PZ / "image_correlation")
        ]

    def test_write_plan_false_writes_nothing(self, tmp_path):
        session = _session(tmp_path)
        _prepare(session, write_plan=False)
        assert not list((tmp_path / PZ / "image_correlation").glob("correlation_plan*"))
        assert session._last_effective_plans == []

    def test_other_image_types_get_their_own_file(self, tmp_path):
        session = _session(tmp_path, pa_type="hillshade")
        _prepare(session)
        doc = _effective(tmp_path, pa_type="hillshade")
        assert doc["image_type"] == "hillshade"
        assert effective_plan_path(tmp_path, "prepared", "hillshade").name == (
            "correlation_plan_prepared_hillshade_effective.json"
        )


class TestWithAPlan:
    def _plan(self, tmp_path) -> dict:
        plan = build_correlation_plan(
            name="mine",
            pzone=PZ,
            assumptions={"velocity_m_yr": 2.0},
            groups={"planetscope|long": {"params": {"corr_kernel": (9, 9)}}},
            pairs=[{"pa_key": "b", "group": "planetscope|long"}],
        )
        write_correlation_plan(
            plan_path(tmp_path / PZ / "image_correlation", "mine"), plan
        )
        return plan

    def test_input_plan_is_never_overwritten(self, tmp_path):
        plan = self._plan(tmp_path)
        source = plan_path(tmp_path / PZ / "image_correlation", "mine")
        before = source.read_text()
        _prepare(_session(tmp_path), plan=str(source))
        assert source.read_text() == before
        assert _effective(tmp_path, "mine")["input_plan"] == "mine"
        assert plan["name"] == "mine"

    def test_groups_are_what_the_pairs_got(self, tmp_path):
        self._plan(tmp_path)
        source = plan_path(tmp_path / PZ / "image_correlation", "mine")
        _prepare(_session(tmp_path), plan=str(source), corr_kernel=(21, 21))
        doc = _effective(tmp_path, "mine")
        assert doc["groups"]["planetscope|long"]["params"]["corr_kernel"] == [9, 9]
        assert doc["groups"]["planetscope|long"]["origin"] == "plan"
        # "a" is not in the plan: it took the scalars.
        assert doc["groups"][SCALAR_GROUP]["params"]["corr_kernel"] == [21, 21]
        assert doc["assumptions"] == {"velocity_m_yr": 2.0}
        by_key = {p["pa_key"]: p for p in doc["pairs"]}
        assert by_key["a"]["group"] == SCALAR_GROUP
        assert by_key["b"]["group"] == "planetscope|long"

    def test_overrides_keep_only_the_pairs_they_applied_to(self, tmp_path):
        _prepare(
            _session(tmp_path),
            params_by_pair={
                "a": {"corr_kernel": (7, 7)},
                "zz": {"corr_kernel": (5, 5)},
            },
        )
        doc = _effective(tmp_path)
        assert doc["overrides"] == {"a": {"corr_kernel": [7, 7]}}
        by_key = {p["pa_key"]: p for p in doc["pairs"]}
        assert by_key["a"]["source"] == "override"
        frame = corrparams_frame_from_plan(doc).set_index("pa_key")
        assert frame.loc["a", "kernel_px"] == 7 and frame.loc["b", "kernel_px"] == 21


class TestNeverRaises:
    def test_read_only_folder_logs_and_keeps_the_scripts(self, tmp_path, caplog_gmc):
        if os.geteuid() == 0:
            pytest.skip("root ignores directory permissions")
        locked = tmp_path / "locked"
        locked.mkdir()
        locked.chmod(0o500)
        try:
            session = _session(tmp_path, pz_dir=lambda pz, kind=None: locked)
            scripts = _prepare(session)
        finally:
            locked.chmod(0o700)
        assert len(scripts) == 2
        assert "Could not write correlation plan" in caplog_gmc.text
        assert session._last_effective_plans == []

    def test_unresolvable_directory_logs(self, tmp_path, caplog_gmc):
        def _raise(pz, kind=None):
            raise ValueError("no such pzone")

        scripts = _prepare(_session(tmp_path, pz_dir=_raise))
        assert len(scripts) == 2
        assert "not written" in caplog_gmc.text

    def test_session_without_pz_dir(self, tmp_path):
        session = _session(tmp_path)
        del session.pz_dir
        assert len(_prepare(session)) == 2


class TestBuildEffectivePlan:
    def test_unknown_group_falls_back_to_scalar(self):
        doc = build_effective_plan(
            name="p",
            pzone=PZ,
            image_type="opt",
            scalars={"corr_kernel": (21, 21), "not_a_param": 1},
            pairs=[{"pa_key": "a", "group": "gone", "source": "scalar", "params": {}}],
            plan_document={"name": "p", "groups": {}},
        )
        assert doc["pairs"][0]["group"] == SCALAR_GROUP
        assert doc["scalars"] == {"corr_kernel": [21, 21]}
        json.dumps(doc)  # JSON-safe

    def test_nan_resolution_stays_json_safe(self):
        doc = build_effective_plan(
            name="p",
            pzone=PZ,
            image_type="opt",
            scalars={},
            pairs=[{"pa_key": "a", "resolution_m": np.nan, "source": "scalar"}],
        )
        assert isinstance(doc["pairs"][0]["resolution_m"], float)


class TestCliRecord:
    def test_effective_groups_reach_the_record(self, tmp_path):
        session = _session(tmp_path)
        _prepare(session)
        rec = StageRecord(stage="correlate")
        ctx = types.SimpleNamespace(project_root=tmp_path)
        correlate_stage._record_effective_plans(ctx, session, PZ, rec)
        groups = rec.summary["effective_plans"][PZ]
        assert groups[0]["group"] == SCALAR_GROUP and groups[0]["n_pairs"] == 2
        assert rec.artifacts[f"{PZ}/correlation_plan_effective"].endswith(
            "correlation_plan_prepared_effective.json"
        )

    def test_no_stash_records_nothing(self):
        rec = StageRecord(stage="correlate")
        correlate_stage._record_effective_plans(
            types.SimpleNamespace(project_root=pathlib.Path(".")),
            types.SimpleNamespace(),
            PZ,
            rec,
        )
        assert "effective_plans" not in rec.summary
