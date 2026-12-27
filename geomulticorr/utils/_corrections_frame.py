#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# _corrections_frame.py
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
"""The *corrections frame*: how much each correction step gained, per pair.

Built from the pair stats JSON files only (no raster is opened), so it is
cheap for a whole archive. One row per pair, step and component; the first step
of every pair is :data:`RAW_STEP`.

Read ``nmad_stable`` first: raw and corrected values are measured on the same
stable-ground pixels. ``nmad_all`` also moves with the moving ground, and its raw
value is taken before the quality masks removed the bad matches.

The NMAD measures a spread: a constant shift, i.e. ``MedianCentering``, does not
change it, so the gain of that step is 0 by construction.

This module is pure pandas/numpy: no plotting, no ``geomulticorr.core``.

- :func:`corrections_gain_frame`: build the frame.
- :func:`nmad_column`: which NMAD the frame can be judged on.
- :func:`pair_gains` / :func:`step_gains`: gain per pair, and per step.
- :func:`corrections_gain_summary`: the numbers of the figure title and records.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

#: Name of the first step: the displacement before any correction.
RAW_STEP = "raw"

#: Columns every corrections frame carries, in order.
CORRECTIONS_FRAME_COLUMNS: tuple[str, ...] = (
    "pa_key",
    "pz",
    "image_type",  # the same pa_key may exist for several image types
    "sensor",  # "planetscope", or "planetscope+spot6" for a mixed pair
    "dt_days",
    "order",  # 0 for the raw field, then 1, 2… as the steps were applied
    "step",  # RAW_STEP or the class name of the correction
    "comp",  # "EW" | "NS"
    "nmad_all",  # NMAD (m) on every valid pixel
    "nmad_stable",  # NMAD (m) on stable ground, nan without masks
)

#: What identifies one pair in the frame.
_PAIR = ["image_type", "pa_key"]


def _nmad(block: Mapping | None, comp: str) -> float:
    value = ((block or {}).get(comp) or {}).get("nmad")
    return float("nan") if value is None else float(value)


def _applied_steps(js: Mapping) -> list[str]:
    """Correction steps in order, up to the one that gave the final field.

    Older files may still hold, after it, the steps of an earlier, longer run
    (see ``stats.reset_correction_stats``).
    """
    steps = js.get("correction_stats") or {}
    final = js.get("final_corrected_stats")
    names = list(steps)
    if final:
        same = [i for i, name in enumerate(names) if steps[name] == final]
        if same:
            names = names[: same[-1] + 1]
    return names


def corrections_gain_frame(stats_jsons: Iterable[Mapping]) -> pd.DataFrame:
    """NMAD of every pair before the corrections and after each step.

    A pair without any correction step is left out. A correction used twice in
    one pipeline has a single row, since the stats JSON is keyed by class name.

    :param stats_jsons: Pair stats dicts, as returned by
        :func:`~geomulticorr.stats.stats.load_pair_stats`.
    :returns: A frame with :data:`CORRECTIONS_FRAME_COLUMNS`, possibly empty.
    :rtype: pandas.DataFrame
    """
    rows = []
    for js in stats_jsons:
        steps = _applied_steps(js)
        if not steps:
            continue
        meta = js.get("metadata") or {}
        sensors = {
            str(meta[k]).lower() for k in ("left_sensor", "right_sensor") if meta.get(k)
        }
        pair = (
            meta.get("pair_key", ""),
            meta.get("pzone", ""),
            meta.get("image_type", "opt"),
            "+".join(sorted(sensors)),
            meta.get("dt_days"),
        )
        every = js["correction_stats"]
        stable = js.get("correction_stats_stable") or {}
        blocks = [(RAW_STEP, js.get("raw_corr_stats"), js.get("raw_corr_stats_stable"))]
        blocks += [(name, every[name], stable.get(name)) for name in steps]
        for order, (step, on_all, on_stable) in enumerate(blocks):
            for comp in ("ew", "ns"):
                rows.append(
                    (*pair, order, step, comp.upper())
                    + (_nmad(on_all, comp), _nmad(on_stable, comp))
                )
    frame = pd.DataFrame(rows, columns=list(CORRECTIONS_FRAME_COLUMNS))
    numeric = ["dt_days", "nmad_all", "nmad_stable"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    return frame


def nmad_column(frame: pd.DataFrame) -> str:
    """``"nmad_stable"`` if any pair has it, otherwise ``"nmad_all"``."""
    return "nmad_stable" if frame["nmad_stable"].notna().any() else "nmad_all"


def _gain(before, after):
    """Reduction in percent; nan where *before* is 0 or missing."""
    before = before.where(before > 0)
    return 100.0 * (1.0 - after / before)


def pair_gains(frame: pd.DataFrame, column: str | None = None) -> pd.DataFrame:
    """One row per pair: NMAD before and after all the corrections.

    :param frame: Output of :func:`corrections_gain_frame`.
    :param column: ``"nmad_stable"`` or ``"nmad_all"``; default
        :func:`nmad_column`. Pairs without a value in that column are left out.
    :returns: Columns ``image_type``, ``pa_key``, ``sensor``, ``dt_days``,
        ``raw_ew``, ``raw_ns``, ``final_ew``, ``final_ns``, ``raw`` and ``final``
        (``hypot`` of the two components), and the gains in percent ``gain``,
        ``gain_ew``, ``gain_ns``. A negative gain means the pair got worse.
    :rtype: pandas.DataFrame
    """
    column = column or nmad_column(frame)
    ordered = frame.sort_values("order", kind="stable")
    out = ordered.groupby(_PAIR)[["sensor", "dt_days"]].first()
    for comp in ("EW", "NS"):
        # iloc and not first()/last(), which would skip a missing value
        by_pair = ordered[ordered["comp"] == comp].groupby(_PAIR)[column]
        out[f"raw_{comp.lower()}"] = by_pair.agg(lambda s: s.iloc[0])
        out[f"final_{comp.lower()}"] = by_pair.agg(lambda s: s.iloc[-1])
    for when in ("raw", "final"):
        out[when] = np.hypot(out[f"{when}_ew"], out[f"{when}_ns"])
    out["gain"] = _gain(out["raw"], out["final"])
    for comp in ("ew", "ns"):
        out[f"gain_{comp}"] = _gain(out[f"raw_{comp}"], out[f"final_{comp}"])
    return out.dropna(subset=["raw", "final"]).reset_index()


def step_gains(frame: pd.DataFrame, column: str | None = None) -> pd.DataFrame:
    """Gain of each correction step over the state just before it, in percent.

    :param frame: Output of :func:`corrections_gain_frame`.
    :param column: See :func:`pair_gains`.
    :returns: Columns ``image_type``, ``pa_key``, ``order``, ``step``, ``comp``,
        ``gain``.
    :rtype: pandas.DataFrame
    """
    column = column or nmad_column(frame)
    ordered = frame.sort_values("order", kind="stable")
    before = ordered.groupby([*_PAIR, "comp"])[column].shift()
    out = ordered.assign(gain=_gain(before, ordered[column]))
    out = out[out["order"] > 0].dropna(subset=["gain"])
    return out[[*_PAIR, "order", "step", "comp", "gain"]].reset_index(drop=True)


def corrections_gain_summary(frame: pd.DataFrame) -> dict:
    """Archive-wide numbers, JSON-ready.

    :returns: ``n_pairs`` (with a usable NMAD), ``n_left_out``, ``ground``
        (``"stable ground"`` or ``"all valid pixels"``), ``median_gain_pct``,
        ``median_ew_gain_pct``, ``median_ns_gain_pct``, ``n_worse`` (pairs whose
        NMAD increased by more than 1 %) and ``step_gain_pct``
        (``{step: median gain}``, both components together). The medians are
        ``None`` for an empty frame.
    :rtype: dict
    """
    column = nmad_column(frame)
    pairs = pair_gains(frame, column)
    steps = step_gains(frame, column)

    def _median(values):
        return None if values.dropna().empty else round(float(values.median()), 1)

    return {
        "n_pairs": len(pairs),
        "n_left_out": len(frame[_PAIR].drop_duplicates()) - len(pairs),
        "ground": "stable ground" if column == "nmad_stable" else "all valid pixels",
        "median_gain_pct": _median(pairs["gain"]),
        "median_ew_gain_pct": _median(pairs["gain_ew"]),
        "median_ns_gain_pct": _median(pairs["gain_ns"]),
        "n_worse": int((pairs["gain"] < -1).sum()),
        "step_gain_pct": {
            step: _median(group["gain"])
            for step, group in steps.sort_values("order").groupby("step", sort=False)
        },
    }
