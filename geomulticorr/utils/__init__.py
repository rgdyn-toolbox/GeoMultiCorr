#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# __init__.py
# creation date: 2026-05-12.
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
from geomulticorr.utils.hpc_tools import (
    CLUSTER_CHOICES,
    validate_cluster,
    oar_header,
    cluster_base_env,
    oarsub_submit,
    run_local,
)
from geomulticorr.utils.gmc_functions import (
    plot_show_raw_results,
    plot_show_corrected_results,
    plot_show_final_results,
    plot_correction_gain,
    plot_corrections_summary,
    plot_median_centering,
    plot_ramp_correction,
    plot_topo_correction,
    plot_slope_correction,
    plot_correction_result,
    plot_directional_bias_correction,
    plot_destriping_correction,
    plot_disp_vs_elev_raw,
    plot_disp_vs_elev_bins,
    plot_disp_vs_elev_hexbin,
    plot_pairs_network,
    plot_pairs_chord,
    plot_pairs_baseline,
    plot_pairs_dt_hist,
    plot_cumulative_time_series,
    plot_similarity_pair,
    plot_similarity_before_after,
)
