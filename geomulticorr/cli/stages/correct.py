#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# correct.py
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
"""``gmc correct`` — stable-ground masks + correction pipeline, per pair."""

from __future__ import annotations

from geomulticorr._logging import logger
from geomulticorr.cli.registry import (
    AUTO,
    build_correction_pipeline,
    build_filter_pipeline,
    describe_steps,
)
from geomulticorr.cli.stages._common import (
    StageContext,
    add_figure_paths,
    log_section,
    median,
    pairs_table,
    pz_criterias,
)


def moving_areas_resolver(session, pz: str):
    """``{StableAreaMask: auto}`` → the pzone's stored moving-area outlines."""

    def resolve(name: str):
        areas = session.get_moving_areas(pz)
        if areas is None:
            raise ValueError(
                f"{name}: 'auto' but pzone {pz!r} has no moving areas; "
                "load them in the 'prepare' stage (moving_areas:)"
            )
        return areas

    return resolve


def resolve_options(session, pz: str, options: dict) -> dict:
    """``dem: auto`` → the pzone's reference DEM."""
    out = dict(options)
    if out.get("dem") == AUTO:
        out["dem"] = session.get_pzones(pz)[0].get_dem()
    return out


def run(ctx: StageContext, section, rec) -> None:
    session = ctx.open_session()
    image_type = ctx.image_type("correct")
    names = ctx.pz_names()
    corrections = build_correction_pipeline(section.corrections)

    per_pz = {}
    for pz in names:
        log_section("correct", pz)
        crit = pz_criterias(pz, section.criterias)
        masks = build_filter_pipeline(
            section.masks, resolve_auto=moving_areas_resolver(session, pz)
        )
        results = (
            session.apply_pairs_corrections(
                corrections,
                masks,
                criterias=crit,
                overwrite=section.overwrite,
                save_plot=section.save_plot,
                plot_level=section.plot_level,
                verbose=section.verbose,
                moving_areas=section.moving_areas,
                image_type=image_type,
                **resolve_options(session, pz, section.options),
            )
            or {}
        )
        if section.derived:
            derived = session.write_derived_rasters(
                criterias=crit,
                image_type=image_type,
                products=tuple(section.derived),
                overwrite=section.overwrite,
                print_summary=False,
            )
            n_derived_failed = sum(v is None for v in derived.values())
        else:
            n_derived_failed = 0
        failed = sorted(k for k, v in results.items() if not v)
        rows = pairs_table(session, crit, image_type)
        per_pz[pz] = {
            "n_pairs": len(results),
            "n_failed": len(failed),
            "n_derived_failed": n_derived_failed,
            "failed": failed,
            **_nmad_summary(rows),
            **_gain_summary(ctx, rec, session, pz, crit, image_type),
        }
        if failed:
            rec.status = "partial"
        rec.pairs.extend(rows)

    rec.pzones = names
    rec.summary["image_type"] = image_type
    rec.summary["masks"] = section.masks
    rec.summary["corrections"] = describe_steps(corrections)
    rec.summary["derived"] = list(section.derived)
    rec.summary["pzones"] = per_pz


def _gain_summary(ctx, rec, session, pz, crit, image_type) -> dict:
    """Gain of the corrections, and its figure as an artifact. Never raises."""
    from geomulticorr.utils._corrections_frame import corrections_gain_summary

    try:
        frame = session.corrections_gain_frame(crit, image_type)
        if frame.empty:
            return {}
        out = {f"gain_{k}": v for k, v in corrections_gain_summary(frame).items()}
    except Exception as exc:
        logger.warning(f"corrections gain of {pz!r} not computed: {exc}")
        return {}
    try:
        import matplotlib.pyplot as plt

        fig, path = session.plot_corrections_summary(crit, image_type=image_type)
        plt.close(fig)
        add_figure_paths(rec, ctx, f"{pz}/corrections_summary", [path])
    except Exception as exc:  # a figure must never cost the stage
        logger.warning(f"corrections summary figure of {pz!r} not written: {exc}")
    return out


def _nmad_summary(rows: list[dict]) -> dict:
    out = {}
    for comp in ("ew", "ns"):
        raw = median(r.get(f"{comp}_nmad_raw") for r in rows)
        corr = median(r.get(f"{comp}_nmad_corr") for r in rows)
        out[f"median_{comp}_nmad_raw"] = raw
        out[f"median_{comp}_nmad_corr"] = corr
        ratios = [
            r[f"{comp}_nmad_corr"] / r[f"{comp}_nmad_raw"]
            for r in rows
            if r.get(f"{comp}_nmad_raw") and r.get(f"{comp}_nmad_corr") is not None
        ]
        out[f"median_{comp}_nmad_ratio"] = median(ratios)
    return out
