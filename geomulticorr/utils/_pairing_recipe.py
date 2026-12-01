#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# _pairing_recipe.py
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
"""The pairing recipe: a JSON trace of the ``update_pairs`` calls of one pzone.

File: ``<pz>/image_correlation/pairing_recipe_<pz>[_<type>].json`` (the type
suffix is omitted for ``"opt"``)::

    {"format": 1, "pz_name": "PasDeLours", "image_type": "opt",
     "written_utc": "...",
     "calls": [
        {"seq": 1, "written_utc": "...", "strategy": "redundancy",
         "params": {...every update_pairs argument, resolved...},
         "n_pairs": 120, "n_added": 120, "pa_keys": ["..."],
         "figure": "PasDeLours/figures/pairs/..._call1.png"}]}

- ``update_pairs(append=False)`` rewrites the Pairs layer, so it **resets**
  ``calls`` to this one call; ``append=True`` appends a call with the next
  ``seq``.
- ``pa_keys`` are the pairs the call produced; ``n_added`` those that were not
  already in the layer. A pair produced again keeps the ``pa_strategy`` of the
  call that first created it.
- Each pair of the Pairs layer stores ``pa_strategy = "<seq>:<strategy>"``.
- Writes are atomic (``.part`` + rename) and **never raise**, like the other
  traces: losing a trace must not cost the pairs.

Pure: no ``geomulticorr.core`` import (``Session`` calls it).
"""

from __future__ import annotations

import json
import math
import pathlib
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

import numpy as np

RECIPE_FORMAT = 1
RECIPE_PREFIX = "pairing_recipe"

#: Columns of :func:`recipe_table`, in order (the report and the CLI record).
RECIPE_TABLE_COLUMNS = (
    "seq",
    "strategy",
    "append",
    "max_step",
    "min_dt_days",
    "max_dt_days",
    "sensor_filter",
    "min_similarity",
    "similarity_metric",
    "per_image",
    "cross_sensor_only",
    "n_couples",
    "n_pairs",
    "n_added",
    "figure",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def recipe_filename(pz_name: str, image_type: str = "opt") -> str:
    """``pairing_recipe_<pz>[_<type>].json``; no suffix for ``"opt"``."""
    suffix = "" if str(image_type) == "opt" else f"_{image_type}"
    return f"{RECIPE_PREFIX}_{pz_name}{suffix}.json"


def strategy_tag(seq: int, strategy: str) -> str:
    """The ``pa_strategy`` value: ``"<seq>:<strategy>"``."""
    return f"{int(seq)}:{strategy}"


def _jsonable(value):
    """Plain JSON value: numpy scalars unwrapped, NaN → None, tuples → lists."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def empty_recipe(pz_name: str, image_type: str = "opt") -> dict:
    """A recipe with no call yet."""
    return {
        "format": RECIPE_FORMAT,
        "pz_name": pz_name,
        "image_type": image_type,
        "written_utc": None,
        "calls": [],
    }


def read_recipe(path: pathlib.Path | str) -> dict:
    """Read a recipe. Raises ``FileNotFoundError`` / ``ValueError`` (bad JSON or
    unknown format), so a caller can tell "absent" from "unreadable"."""
    path = pathlib.Path(path)
    with open(path) as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or doc.get("format") != RECIPE_FORMAT:
        raise ValueError(f"{path} is not a pairing recipe (format {RECIPE_FORMAT})")
    doc.setdefault("calls", [])
    return doc


def next_seq(doc: Mapping, append: bool) -> int:
    """``seq`` of the next call: 1 after a reset, else the last ``seq`` + 1."""
    if not append:
        return 1
    return max((int(c.get("seq", 0)) for c in doc.get("calls", [])), default=0) + 1


def add_call(
    doc: Mapping,
    *,
    seq: int,
    params: Mapping,
    pa_keys: Sequence[str],
    n_added: int,
    figure: str | None = None,
    extra: Mapping | None = None,
) -> dict:
    """A copy of *doc* with one more call; ``params["append"]`` False resets.

    *params* are the ``update_pairs`` arguments (``couples`` as a list of
    ``[left, right]``); ``strategy`` is also stored at the call's top level.
    *extra* keys are added to the call (e.g. ``similarity_run``).
    """
    params = _jsonable(dict(params))
    call = {
        "seq": int(seq),
        "written_utc": _now(),
        "strategy": params.get("strategy"),
        "params": params,
        "n_pairs": len(pa_keys),
        "n_added": int(n_added),
        "pa_keys": [str(k) for k in pa_keys],
        "figure": figure,
    }
    call.update(_jsonable(dict(extra or {})))
    calls = list(doc.get("calls", [])) if params.get("append") else []
    return dict(doc, calls=calls + [call])


def reset_recipe(doc: Mapping) -> dict:
    """A copy of *doc* with no call (the Pairs layer was rewritten without it)."""
    return dict(doc, calls=[])


def write_recipe(path: pathlib.Path | str, doc: Mapping) -> pathlib.Path | None:
    """Write *doc* as indented JSON. **Never raises**; None on failure."""
    path = pathlib.Path(path)
    try:
        out = _jsonable(dict(doc, written_utc=_now()))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        with open(tmp, "w") as f:
            json.dump(out, f, indent=2, allow_nan=False)
        tmp.replace(path)
    except (OSError, TypeError, ValueError):
        return None
    return path


def replay_params(doc: Mapping) -> list[dict]:
    """The ``update_pairs`` arguments of every call, in order.

    ``update_pairs(**p)`` for each ``p`` rebuilds the same recipe (on the
    thumbs present at that time). ``pz_name`` is set to the recipe's pzone.
    """
    out = []
    for call in sorted(doc.get("calls", []), key=lambda c: int(c.get("seq", 0))):
        p = dict(call.get("params", {}))
        p["pz_name"] = doc.get("pz_name", p.get("pz_name", ""))
        if p.get("couples") is not None:
            p["couples"] = [tuple(c) for c in p["couples"]]
        out.append(p)
    return out


def recipe_table(doc: Mapping) -> list[dict]:
    """One row per call with :data:`RECIPE_TABLE_COLUMNS` (for records/report)."""
    rows = []
    for call in sorted(doc.get("calls", []), key=lambda c: int(c.get("seq", 0))):
        p = call.get("params", {})
        couples = p.get("couples")
        row = {
            "seq": call.get("seq"),
            "strategy": call.get("strategy", p.get("strategy")),
            "n_couples": len(couples) if couples is not None else None,
            "n_pairs": call.get("n_pairs"),
            "n_added": call.get("n_added"),
            "figure": call.get("figure"),
        }
        for key in RECIPE_TABLE_COLUMNS:
            if key not in row:
                row[key] = p.get(key)
        rows.append({k: row[k] for k in RECIPE_TABLE_COLUMNS})
    return rows
