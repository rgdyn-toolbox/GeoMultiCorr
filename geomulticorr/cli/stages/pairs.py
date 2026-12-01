#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# pairs.py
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
"""``gmc pairs`` — commit the pair network, one ``update_pairs`` call per group.

The record lists the pzone's pairing recipe (the trace ``update_pairs``
writes) under ``summary["recipes"][pz]``, one row per call.
"""

from __future__ import annotations

from geomulticorr._logging import logger
from geomulticorr.cli.stages._common import (
    StageContext,
    add_figure_paths,
    clean,
    log_section,
    pairs_table,
    pz_criterias,
    thumbs_table,
)


def run(ctx: StageContext, section, rec) -> None:
    session = ctx.open_session()
    image_type = ctx.image_type("pairs")
    names = ctx.pz_names()

    first_call = True
    per_pz = {}
    recipes = {}
    if not section.groups:
        logger.info("pairs: no group — the committed pairs are kept and reported")
    for pz in names:
        log_section("pairs", pz)
        for group in section.groups:
            kwargs = group.model_dump()
            if not first_call and not kwargs["append"]:
                # `append=False` overwrites the whole Pairs layer: honoured for
                # the first call only, or the stage would delete what it just
                # created for the previous group or pzone.
                logger.info("pairs: later groups append to the pairs just written")
                kwargs["append"] = True
            # The network figure of each call is written by update_pairs and
            # listed in the pairing recipe, read back below.
            session.update_pairs(
                pz_name=pz,
                image_type=image_type,
                save_figure=True,
                figure_formats=tuple(section.formats),
                **kwargs,
            )
            first_call = False

        recipes[pz] = _record_recipe(ctx, session, pz, image_type, rec)

        for view in section.figures:
            written = session.save_pairs_figure(
                view,
                criterias=pz_criterias(pz),
                formats=tuple(section.formats),
                pz_name=pz,
            )
            add_figure_paths(rec, ctx, f"{pz}/pairs_{view}", written)

        per_pz[pz] = _network_summary(session, pz, image_type)
        rec.pairs.extend(pairs_table(session, pz_criterias(pz), image_type))

    rec.pzones = names
    rec.summary["image_type"] = image_type
    rec.summary["pzones"] = per_pz
    rec.summary["recipes"] = {pz: rows for pz, rows in recipes.items() if rows}


def _record_recipe(ctx, session, pz: str, image_type: str, rec) -> list[dict]:
    """The pairing recipe of *pz* as table rows; its JSON and figures as artifacts.

    Read from the trace ``update_pairs`` writes, so it also shows calls made
    before this stage (e.g. in a notebook). Never raises.
    """
    from geomulticorr.utils._pairing_recipe import recipe_table

    try:
        doc = session.load_pairing_recipe(pz, image_type)
        rows = recipe_table(doc)
        if not rows:
            return []
        path = session.pairing_recipe_path(pz, image_type)
        rec.artifacts[f"{pz}/pairing_recipe"] = ctx.rel(path)
        for row in rows:
            if row.get("figure"):
                label = f"{pz}/pairing_recipe_call{row['seq']}.png"
                rec.artifacts[label] = row["figure"]
        return [{k: clean(v) for k, v in row.items()} for row in rows]
    except Exception as exc:  # a trace never fails the stage
        logger.warning(f"pairs: pairing recipe of {pz} not read: {exc}")
        return []


def _network_summary(session, pz: str, image_type: str) -> dict:
    from geomulticorr.inversion.tio_inversion import connected_date_components
    from geomulticorr.utils._pairs_frame import pairs_frame_from_overview, pairs_stats

    overview = session.get_pairs_overview(pz_criterias(pz), image_type=image_type)
    if overview is None or not len(overview):
        return {"n_pairs": 0}
    stats = pairs_stats(pairs_frame_from_overview(overview))
    edges = [
        (str(r["pa_left_date"]), str(r["pa_right_date"]))
        for _, r in overview.iterrows()
    ]
    try:
        components = connected_date_components(edges)
        stats["n_components"] = len(components)
    except Exception as exc:  # connectivity is informative, never blocking
        logger.debug(f"pairs: connectivity not computed: {exc}")
    stats["thumbs"] = thumbs_table(session, pz, image_type)
    return {k: clean(v) for k, v in stats.items()}
