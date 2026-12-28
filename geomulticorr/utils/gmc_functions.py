#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# gmc_functions.py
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

import os
import sys
import shutil
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import pathlib
import subprocess
import geoutils as gu
import rasterstats
from affine import Affine
from collections.abc import Mapping
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpl_patches
import matplotlib.lines as mlines
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Ellipse
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import linregress

from geomulticorr.stats import nmad
from geomulticorr.corrections.corrections import (
    RampCorrection,
    TopoCorrection,
    TopoRampCorrection,
    SlopeRampCorrection,
    DirectionalBiasCorrection,
    AlongTrackDestriping,
    AcrossTrackDestriping,
)
from geomulticorr.corrections.fit import compute_slope
from geomulticorr.utils._grid import regrid_to_ref
from geomulticorr.utils._pairs_frame import date_summary, unique_couples, unique_dates
from geomulticorr.utils._pairs_geometry import (
    CircularTimeScale,
    arc_heights,
    arc_ylim,
    chord_polylines,
    color_ring_mesh,
    polar_to_xy,
    polyline_point_and_tangent,
    timeline_arc_polylines,
    year_label_placement,
    year_tick_segments,
)


def outlier_filter(
    disp_array: np.array, disp_threshold: tuple[int, float] = (-10, 10)
) -> np.array:
    """Filter array value based on min & max threshold.

    :param disp_array: 2D displacements array.
    :param disp_threshold: Min & max threshold values for filter. Defaults to (-10, 10).
    :returns: Filtered array.
    """
    # TODO: add condition for open since we provide a text or pathlib object.
    diap_array_out = np.where(
        np.logical_or(disp_array <= disp_threshold[0], disp_array >= disp_threshold[1]),
        np.nan,
        disp_array,
    )
    return diap_array_out


# END def


def cc_threshold_fiter(
    disp_array: np.array, cc_array: np.array, cc_threshold: float = 0.5
) -> np.array:
    """Filter array based on cross correlation (CC) threshold.

    :param disp_array: 2D displacements array.
    :param cc_array: 2D cross-correlation array.
    :param cc_threshold: min value for cross-correlation threshold. Defaults to 0.5.
    :returns: Filtered array.
    """
    # Getting ncc map as boolean following threshold
    cc_arr_bool = np.where(cc_array >= cc_threshold, 1, 0)

    # Filter displacements using CC values
    disp_array[cc_arr_bool == 0] = np.nan
    return disp_array


# END def
# TO look at the end: this function is double.
# def remove_outliers(disp_array: np.array,
#                     cc_array: np.array,
#                     ncc_threshold: float = 0.5,
#                     disp_treshold: tuple[int, float] = (-10, 10)):

#     # Getting ncc map as boolean following threshold
#     cc_arr_bool = np.where(cc_array >= ncc_threshold, 1, 0)

#     # Filtering outliers values grater than threshold. disp_treshold parameter
#     disp_array_out = np.where(np.logical_or(disp_array <= disp_treshold[0],
#                                         disp_array >= disp_treshold[1]),
#                                         np.nan,
#                                         disp_array)
#     #Filter displacements using CC values
#     disp_array_out[cc_arr_bool == 0] = np.nan
#     return disp_array_out
# #END def


def center_disp(disp_array: np.array, stat: str = "median") -> np.array:
    # Center values using the median value
    # TODO: add check function to check stat method.
    if stat == "median":
        center_disp_array = disp_array - np.nanmedian(disp_array)
    if stat == "mean":
        center_disp_array = disp_array - np.mean(disp_array)
    return center_disp_array


def remove_deramping():
    # Very similar to ondulations?
    return


# END def


def remove_destriping():
    # TODO:
    # Main concempt
    # 1. rotate timage to put it vertical.
    # 2. get average/median of rows and columns
    # 3. where average/median value is far from 0, substract average/median vaue.
    # 4. Ask again to pascal to be sure.
    return


# END def

################################################################################
# TODO: Functions to visualize and explore data
################################################################################


def quick_view(array: np.array, ax: str = None, **plt_kwargs: any) -> None:
    """Quick view for 2D array. This function includes colorbar within the plot.

    :param array: 2D np.array.
    :param ax: axis for subplots. Defaults to None.
    :param **plt_kwargs: most common used parameters for figure plotting.
    """
    if ax is None:
        ax = plt.gca()
    # END if
    im = ax.imshow(array, **plt_kwargs)
    plt.colorbar(im, ax=ax, fraction=0.049, pad=0.04)


# END def


def quick_disp_plot(
    xDisp_array, yDisp_array, arr_freq=None, ax=None, **plt_kwargs
):  # arr_scale=50,
    if ax is None:
        ax = plt.gca()
    # END if
    magn_disp = np.sqrt((xDisp_array * xDisp_array) + (yDisp_array * yDisp_array))
    im = plt.imshow(magn_disp, **plt_kwargs)
    plt.colorbar(im, ax=ax, fraction=0.049, pad=0.04)

    nrows, ncols = xDisp_array.shape
    x, y = np.arange(0, ncols, 1), np.arange(0, nrows, 1)
    xi, yi = np.meshgrid(x, y, indexing="xy")
    if arr_freq is None:
        qver = plt.quiver(
            xi,
            yi,
            xDisp_array,
            yDisp_array,
            color="k",
            pivot="mid",
            units="inches",
            scale_units="inches",
        )  # , scale=arr_scale)
    else:
        arr_scale = arr_freq / 2
        qver = plt.quiver(
            xi[::arr_freq, ::arr_freq],
            yi[::arr_freq, ::arr_freq],
            xDisp_array[::arr_freq, ::arr_freq],
            yDisp_array[::arr_freq, ::arr_freq],
            color="k",
            pivot="mid",
            units="inches",
            scale_units="inches",
            scale=arr_scale,
        )
    # END if
    qver_key = plt.quiverkey(
        qver,
        0.79,
        0.82,
        arr_scale,
        f"{arr_scale} m",
        coordinates="figure",
        labelpos="W",
    )


# END def


def _as_nan_ndarray(arr) -> np.ndarray:
    """Convert array-like (ndarray, masked array) to 1-D float64 with NaN for masked values."""
    if np.ma.is_masked(arr):
        return arr.filled(np.nan).astype(float).ravel()
    return np.asarray(arr, dtype=float).ravel()


def compute_stats(arr: np.ndarray) -> dict:
    """Compute NMAD, median, mean, std on finite values of a 1-D float array."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"nmad": np.nan, "median": np.nan, "mean": np.nan, "std": np.nan}
    med = float(np.median(finite))
    return {
        "nmad": float(1.4826 * np.median(np.abs(finite - med))),
        "median": med,
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
    }


def _draw_histogram_on_ax(
    ax,
    arrays,
    array_keys,
    error_metrics=None,
    xlim=None,
    ylim=None,
    alpha: float = 0.5,
    bins: int = 100,
    symmetric_xlim: bool = True,
    cmap: str | None = None,
    cmaps: list[str] | None = None,
    colors: list | None = None,
) -> list:
    """Draw histograms with stat annotations on an existing axis.

    All the arrays share the same *bins* bars, which cover the visible range
    (*xlim*, by default the 1st-99th percentiles). The statistics use every
    finite value, including those outside that range.

    Returns stats_list (one dict per input array).
    """
    if error_metrics is None:
        error_metrics = ["nmad", "median"]
    supported = ["nmad", "median", "mean", "std"]
    em_valid = [m for m in error_metrics if m in supported] or ["nmad", "median"]

    clean = [_as_nan_ndarray(a) for a in arrays]
    stats_list = [compute_stats(a) for a in clean]

    cmap_fn = plt.get_cmap("brg_r")
    color_cycle = [cmap_fn(v) for v in np.linspace(0.15, 1.0, max(len(clean), 1))]

    if xlim is not None:
        ax.set_xlim(*xlim)
    else:
        vals = np.concatenate([a[np.isfinite(a)] for a in clean])
        if vals.size > 0:
            low, up = np.percentile(vals, [1, 99])
            if symmetric_xlim:
                lim = max(abs(low), abs(up)) or 1.0  # every value may be 0
                ax.set_xlim(-lim, lim)
            else:
                ax.set_xlim(low, up)

    # The same bars for every array, spread over the visible range: bars of
    # different widths have heights that cannot be compared.
    edges = np.linspace(*ax.get_xlim(), bins + 1)
    top = 0
    for i, (arr, key) in enumerate(zip(clean, array_keys)):
        counts, _, _ = ax.hist(
            arr[np.isfinite(arr)],
            bins=edges,
            edgecolor="none",
            alpha=alpha,
            label=key,
            color=color_cycle[i],
        )
        top = max(top, counts.max())

    if ylim is not None:
        ax.set_ylim(*ylim)
    elif top > 0:
        ax.set_ylim(0, 1.35 * top)  # room for the annotation boxes

    # Annotation positioning: top-left for index 0, top-right for index 1
    ANCHORS = [
        (0.02, 0.98, "left", "top"),
        (0.98, 0.98, "right", "top"),
    ]
    for i, (key, stats) in enumerate(zip(array_keys, stats_list)):
        lines = [key] + [f"{m}: {stats[m]:.1f}" for m in em_valid]
        x, y, ha, va = ANCHORS[i]
        ax.text(
            x,
            y,
            "\n".join(lines),
            transform=ax.transAxes,
            va=va,
            ha=ha,
            fontsize=9,
            color=color_cycle[i],
            bbox=dict(
                boxstyle="round,pad=0.2", fc="white", alpha=0.6, ec=color_cycle[i], lw=1
            ),
        )

    ax.axvline(0, color="black", alpha=0.5, linestyle=":")
    return stats_list


def plot_diff_histogram(
    diff_arrays: list,
    array_keys: list[str],
    error_metrics: list[str] | None = None,
    xlim: tuple | None = None,
    ylim: tuple | None = None,
    figsize: tuple = (5, 5),
    alpha: float = 0.5,
    bins: int = 256,
    cmap: str | None = None,
    cmaps: list[str] | None = None,
    colors: list | None = None,
):
    """Plot histograms of one or more displacement/difference arrays with metric annotations.

    :param diff_arrays: List of array-like of displacement or difference values
        (NaNs and masked values allowed).
    :param array_keys: List of str, labels corresponding to each array.
    :param error_metrics: List of ``"nmad"``, ``"median"``, ``"mean"``,
        ``"std"``; metrics to annotate on the plot. Defaults to
        ['nmad', 'median'].
    :param xlim: Explicit x-axis limits (tuple). Auto-computed when None.
    :param ylim: Explicit y-axis limits (tuple). Auto-computed when None.
    :param figsize: Figure size in inches.
    :param alpha: Histogram bar transparency.
    :param bins: Number of histogram bins over the visible range, common to all
        arrays.
    :param cmap: Colormap to use for histogram bars (color sampled at array
        median).
    :param cmaps: Per-array colormaps (one per array). Overrides cmap.
    :param colors: Explicit list of colors for histogram bars (overrides cmaps
        and cmap).
    :returns: ``fig, ax, stats_list``: figure, axis, and list of per-array stats
        dicts.
    :raises ValueError: ``diff_arrays`` and ``array_keys`` differ in length.
    """
    if len(diff_arrays) != len(array_keys):
        raise ValueError("diff_arrays and array_keys must have the same length.")
    if error_metrics is None:
        error_metrics = ["nmad", "median"]
    fig, ax = plt.subplots(1, figsize=figsize)
    stats_list = _draw_histogram_on_ax(
        ax,
        diff_arrays,
        array_keys,
        error_metrics,
        xlim,
        ylim,
        alpha,
        bins,
        symmetric_xlim=True,
        cmap=cmap,
        cmaps=cmaps,
        colors=colors,
    )
    ax.set_xlabel("Displacement / difference (m)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    return fig, ax, stats_list


def get_rounded_limits(
    raster: gu.Raster, round_to: float | None = None, symmetric: bool = True
) -> float:
    """Return a display limit for a raster based on the 95th percentile of absolute values.

    :param raster: Raster whose values are examined; masked and non-finite
        pixels are ignored.
    :param round_to: If given, round the limit *up* to the nearest multiple of
        this value. If ``None`` (default), return the raw 95th-percentile value.
    :param symmetric: Not used by the function.
    :returns: The display limit.
    """
    arr = np.ma.compressed(raster.data)  # masked (nodata) pixels must not count
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(round_to) if round_to is not None else 0.0
    lim = float(np.percentile(np.abs(arr), 95))
    if round_to is None:
        return lim
    if lim == 0:  # a pair without any valid pixel: vmin == vmax cannot be drawn
        return float(round_to)
    return float(np.ceil(lim / round_to) * round_to)


# --------------------------------------------------------------------------- #
# Display decimation
# --------------------------------------------------------------------------- #
# Correlation output is routinely 10+ Mpx, while the largest panel in these
# control figures renders at well under 1000 px.  Drawing at full resolution
# costs seconds per figure and is discarded by the rasteriser, so every public
# ``plot_*`` decimates its inputs first.  ``PLOT_PREVIEW_PX`` is the target size
# of the longest raster axis; ``None`` disables decimation entirely.
PLOT_PREVIEW_PX: int | None = 1400


def _preview_stride(shape: tuple[int, int], target_px: int | None) -> int:
    """Integer stride that brings *shape*'s longest axis down to ``target_px``.

    Returns ``1`` (no decimation) when *target_px* is ``None`` or the raster is
    already small enough.
    """
    if target_px is None or target_px <= 0:
        return 1
    return max(1, int(np.ceil(max(shape) / target_px)))


def _preview(raster: gu.Raster, target_px: int | None = PLOT_PREVIEW_PX) -> gu.Raster:
    """Return a strided-decimated copy of *raster* for display.

    The georeferencing is preserved — the origin is unchanged and the pixel size
    is scaled by the stride — so decimated panels stay spatially aligned with
    full-resolution ones.  The decimated extent can overshoot the original by up
    to ``stride - 1`` pixels on the right/bottom edge, which is sub-panel-pixel
    at any realistic stride.

    Returns the input **unchanged** (same object, no copy) when no decimation is
    needed, so small rasters pay nothing.
    """
    if raster is None:
        return None
    k = _preview_stride(raster.shape, target_px)
    if k == 1:
        return raster
    t = raster.transform
    return gu.Raster.from_array(
        raster.data[::k, ::k],
        # t * Affine.scale(k), written out: affine 3 deprecates "*" between
        # transforms and affine 2 has no "@".
        transform=Affine(t.a * k, t.b * k, t.c, t.d * k, t.e * k, t.f),
        crs=raster.crs,
        nodata=raster.nodata,
    )


def _preview_mask(keep, target_px: int | None = PLOT_PREVIEW_PX):
    """Decimate a boolean *keep* mask with the same stride :func:`_preview` uses.

    *keep* must be full-grid (same shape as the raster it accompanies).
    """
    if keep is None:
        return None
    arr = np.asarray(keep)
    k = _preview_stride(arr.shape, target_px)
    return arr if k == 1 else arr[::k, ::k]


# Hue convention shared by every correction diagnostic panel:
# EW = orange family (matches PuOr), NS = green family (matches PiYG);
# "before" is lighter/dashed, "after" is darker/solid.
_EW_BEFORE = "#f0a860"
_EW_AFTER = "#b2560a"
_NS_BEFORE = "#8fce6a"
_NS_AFTER = "#1a7a3a"


def _bin_disp_by_predictor(
    disp_vals: np.ndarray,
    pred_vals: np.ndarray,
    edges: np.ndarray,
    min_pixels: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median + NMAD of ``disp_vals`` within predictor bands defined by ``edges``.

    Bands with fewer than ``min_pixels`` valid pixels are dropped.

    :param disp_vals: 1-D array of displacement values.
    :param pred_vals: 1-D array of predictor values, aligned with ``disp_vals``.
    :param edges: Edges of the predictor bands.
    :param min_pixels: Minimum pixel count required to keep a band.
    :returns: ``(bin_centers, medians, nmads)`` as 1-D float arrays.
    """
    finite = np.isfinite(disp_vals) & np.isfinite(pred_vals)
    disp_vals, pred_vals = disp_vals[finite], pred_vals[finite]
    centers, medians, nmads = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (pred_vals >= lo) & (pred_vals < hi)
        if mask.sum() < min_pixels:
            continue
        v = disp_vals[mask]
        centers.append((lo + hi) / 2)
        medians.append(float(np.median(v)))
        nmads.append(nmad(v))
    return np.asarray(centers), np.asarray(medians), np.asarray(nmads)


def _draw_disp_vs_predictor_component_on_ax(
    ax,
    before: np.ndarray,
    after: np.ndarray,
    predictor: np.ndarray,
    *,
    label_prefix: str,
    c_before: str,
    c_after: str,
    bin_width: float,
    predictor_label: str = "Elevation (m)",
    min_pixels: int = 10,
    show_nmad: bool = True,
) -> None:
    """Binned median displacement vs predictor for one component (before & after only).

    Plots a single component's before/after curves on the given axis, with a title
    set to "{label_prefix} displacement vs {predictor_label}".
    """
    pred_finite = predictor[np.isfinite(predictor)]
    if pred_finite.size == 0:
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No predictor data available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return

    lo, hi = np.percentile(pred_finite, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(pred_finite.min()), float(pred_finite.max())
    n_bins = max(int(np.ceil((hi - lo) / bin_width)), 1)
    edges = lo + np.arange(n_bins + 1) * bin_width

    series = [
        (before, f"{label_prefix} before", c_before, "--"),
        (after, f"{label_prefix} after", c_after, "-"),
    ]
    for disp, label, color, ls in series:
        centers, medians, nmads = _bin_disp_by_predictor(
            disp, predictor, edges, min_pixels=min_pixels
        )
        if centers.size == 0:
            continue
        ax.plot(
            medians, centers, marker="o", ms=3, lw=1.8, ls=ls, color=color, label=label
        )
        if show_nmad:
            ax.fill_betweenx(
                centers, medians - nmads, medians + nmads, color=color, alpha=0.12
            )

    ax.axvline(0, color="k", lw=0.8, ls="--", alpha=0.6)
    ax.set_xlabel("Displacement (m)")
    ax.set_ylabel(predictor_label)
    ax.set_title(
        f"{label_prefix} displacement vs {predictor_label.split(' (')[0].lower()}"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)


def _draw_disp_vs_predictor_on_ax(
    ax,
    ew_before: np.ndarray,
    ew_after: np.ndarray,
    ns_before: np.ndarray,
    ns_after: np.ndarray,
    predictor: np.ndarray,
    *,
    bin_width: float,
    predictor_label: str = "Elevation (m)",
    min_pixels: int = 10,
    show_nmad: bool = True,
) -> None:
    """Binned median displacement vs a topographic predictor for EW & NS, before & after.

    All five arrays are 1-D and pixel-aligned (same shape, NaNs allowed).  The
    ``predictor`` (elevation or terrain slope) is binned into ``bin_width``-wide
    bands; the median (± NMAD envelope) of each displacement series is plotted
    with displacement on the x-axis and the predictor on the y-axis.
    """
    pred_finite = predictor[np.isfinite(predictor)]
    if pred_finite.size == 0:
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No predictor data available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return

    lo, hi = np.percentile(pred_finite, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(pred_finite.min()), float(pred_finite.max())
    n_bins = max(int(np.ceil((hi - lo) / bin_width)), 1)
    edges = lo + np.arange(n_bins + 1) * bin_width

    series = [
        (ew_before, "EW before", _EW_BEFORE, "--"),
        (ew_after, "EW after", _EW_AFTER, "-"),
        (ns_before, "NS before", _NS_BEFORE, "--"),
        (ns_after, "NS after", _NS_AFTER, "-"),
    ]
    for disp, label, color, ls in series:
        centers, medians, nmads = _bin_disp_by_predictor(
            disp, predictor, edges, min_pixels=min_pixels
        )
        if centers.size == 0:
            continue
        ax.plot(
            medians, centers, marker="o", ms=3, lw=1.8, ls=ls, color=color, label=label
        )
        if show_nmad:
            ax.fill_betweenx(
                centers, medians - nmads, medians + nmads, color=color, alpha=0.12
            )

    ax.axvline(0, color="k", lw=0.8, ls="--", alpha=0.6)
    ax.set_xlabel("Displacement (m)")
    ax.set_ylabel(predictor_label)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)


def shared_disp_limit(
    xDisp, yDisp, round_to: float = 1, preview_px: int | None = PLOT_PREVIEW_PX
) -> float:
    """Colour limit (m) common to the EW and NS maps of one pair.

    The larger of the two 95th percentiles of the absolute displacement,
    rounded up to a multiple of *round_to*. The raw figure uses it; pass the
    value obtained from the raw maps as ``vlim`` to
    :func:`plot_show_final_results` to compare both figures at the same scale.

    :param xDisp: EW displacement raster.
    :param yDisp: NS displacement raster.
    :param round_to: Rounding step, in metres.
    :param preview_px: Decimation applied first, as in the figures.
    :returns: The limit; the maps are drawn over ``[-limit, limit]``.
    """
    return max(
        get_rounded_limits(_preview(r, preview_px), round_to=round_to)
        for r in (xDisp, yDisp)
    )


def _draw_disp_hist_on_ax(ax, xDisp, yDisp, *, title: str, xlim=None) -> None:
    """Draw the EW and NS histograms of one pair, with their NMAD and median."""
    _draw_histogram_on_ax(ax, [xDisp.data, yDisp.data], ["xDisp", "yDisp"], xlim=xlim)
    ax.set_title(title)
    ax.set_xlabel("Displacement (m)")
    ax.set_ylabel("Pixel count")


def _draw_disp_density_on_ax(
    ax,
    xDisp,
    yDisp,
    vlim_x: float,
    vlim_y: float,
    *,
    title: str,
    gridsize: int,
    cmap: str,
    nmad_multiplier: float,
    log_scale: bool,
    like: dict | None = None,
) -> dict:
    """Draw the EW-vs-NS density (hexbin), its NMAD ellipse and its colorbar.

    :param ax: Target matplotlib Axes.
    :param xDisp: EW displacement raster.
    :param yDisp: NS displacement raster.
    :param vlim_x: The x axis spans ``[-vlim_x, vlim_x]``.
    :param vlim_y: The y axis spans ``[-vlim_y, vlim_y]``.
    :param title: Panel title.
    :param gridsize: Hexbin grid size.
    :param cmap: Hexbin colormap.
    :param nmad_multiplier: Half-axes of the ellipse, in number of NMAD.
    :param log_scale: Logarithmic colour scale.
    :param like: The dict returned for another panel: its cells and colour scale
        are reused, so that the pixel counts of the two panels can be compared.
    :returns: ``{"nmad_ew", "nmad_ns", "extent", "clim"}``; the NMAD is that of
        the drawn pixels (display quality), ``extent`` and ``clim`` are ``None``
        when no pixel is valid.
    """
    x_flat = np.ma.filled(xDisp.data, np.nan).ravel()
    y_flat = np.ma.filled(yDisp.data, np.nan).ravel()
    valid = np.isfinite(x_flat) & np.isfinite(y_flat)
    x_flat, y_flat = x_flat[valid], y_flat[valid]
    nmad_x, nmad_y = nmad(x_flat), nmad(y_flat)

    extent = clim = None
    if x_flat.size:
        # float64: hexbin's edge padding is lost in float32, and the extreme pixel with it
        extent = tuple(
            float(v) for v in (x_flat.min(), x_flat.max(), y_flat.min(), y_flat.max())
        )
        if like is not None and like["extent"] is not None:
            extent, clim = like["extent"], like["clim"]

    hb = ax.hexbin(
        x_flat,
        y_flat,
        gridsize=gridsize,
        extent=extent,
        cmap=cmap,
        mincnt=1,
        # a log scale has no limits when no pixel is valid
        bins="log" if log_scale and x_flat.size else None,
    )
    if clim is not None:
        hb.set_clim(*clim)
    ellipse = Ellipse(
        (0, 0),
        # full axes, so twice the "±" half-width announced in the legend
        width=2 * nmad_multiplier * nmad_x,
        height=2 * nmad_multiplier * nmad_y,
        edgecolor="white",
        facecolor="none",
        lw=1.5,
        label=f"± {nmad_multiplier} NMAD",
    )
    ax.add_patch(ellipse)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlim(-vlim_x, vlim_x)
    ax.set_ylim(-vlim_y, vlim_y)
    ax.set_aspect("equal")
    ax.set_xlabel("EW displacement (m)")
    ax.set_ylabel("NS displacement (m)")
    ax.set_title(title)
    ax.legend(fontsize=8)

    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.1)
    ax.figure.colorbar(hb, cax=cax, label="pixel count")
    return {
        "nmad_ew": nmad_x,
        "nmad_ns": nmad_y,
        "extent": extent,
        "clim": hb.get_clim() if x_flat.size else None,
    }


def _draw_disp_panels_on_ax(
    axs,
    xDisp,
    yDisp,
    ncc,
    vlim_x: float,
    vlim_y: float,
    *,
    label: str,
    cmap_ew: str,
    cmap_ns: str,
    cmap_cc: str,
    hexbin_gridsize: int,
    hexbin_cmap: str,
    hexbin_nmad_multiplier: float,
    hexbin_log_scale: bool,
    hist_title: str = "Displacement histograms",
    density_title: str = "Pixel-wise displacement density",
) -> dict:
    """Draw the panels common to the raw, final and dashboard figures.

    :param axs: Maps ``xDisp``, ``yDisp``, ``ncc``, ``xyDisp_hist`` and
        ``xyDisp_comp`` to Axes.
    :param xDisp: EW displacement raster, already decimated.
    :param yDisp: NS displacement raster, already decimated.
    :param ncc: Correlation coefficient raster, already decimated, or ``None``.
    :param vlim_x: Colour limit of the EW map and x limit of the density.
    :param vlim_y: Colour limit of the NS map and y limit of the density.
    :param label: Starts the map titles (``"Raw"``, ``"Corr."``).
    :param cmap_ew: Colormap of the EW map.
    :param cmap_ns: Colormap of the NS map.
    :param cmap_cc: Colormap of the NCC map.
    :param hexbin_gridsize: Grid size of the density panel.
    :param hexbin_cmap: Colormap of the density panel.
    :param hexbin_nmad_multiplier: Half-axes of the density ellipse, in number
        of NMAD.
    :param hexbin_log_scale: Logarithmic colour scale of the density panel.
    :param hist_title: Title of the histogram panel.
    :param density_title: Title of the density panel.
    :returns: The dict of :func:`_draw_disp_density_on_ax`.
    """
    for key, raster, cmap, vlim, comp in (
        ("xDisp", xDisp, cmap_ew, vlim_x, "EW"),
        ("yDisp", yDisp, cmap_ns, vlim_y, "NS"),
    ):
        raster.plot(
            ax=axs[key],
            cmap=cmap,
            vmin=-vlim,
            vmax=vlim,
            title=f"{label} {comp}-Disp",
            cbar_title="Surf. disp (m)",
        )

    # NCC raster
    if ncc is not None:
        ncc.plot(
            ax=axs["ncc"], cmap=cmap_cc, vmin=0, vmax=1, title="NCC", cbar_title="NCC"
        )
    else:
        axs["ncc"].set_title("NCC (not available)")
        axs["ncc"].axis("off")

    _draw_disp_hist_on_ax(axs["xyDisp_hist"], xDisp, yDisp, title=hist_title)
    return _draw_disp_density_on_ax(
        axs["xyDisp_comp"],
        xDisp,
        yDisp,
        vlim_x,
        vlim_y,
        title=density_title,
        gridsize=hexbin_gridsize,
        cmap=hexbin_cmap,
        nmad_multiplier=hexbin_nmad_multiplier,
        log_scale=hexbin_log_scale,
    )


def plot_show_raw_results(
    xDisp,
    yDisp,
    ncc,
    figsize: tuple[float, float] = (12, 6),
    cmap_ew: str = "PuOr",
    cmap_ns: str = "PiYG",
    cmap_cc: str = "binary_r",
    fig_name=None,
    symmetric_limits: bool = True,
    hexbin_gridsize: int = 200,
    hexbin_cmap: str = "viridis",
    hexbin_nmad_multiplier: float = 1.0,
    hexbin_log_scale: bool = True,
    preview_px: int | None = PLOT_PREVIEW_PX,
) -> plt.Figure:
    """Compact displacement control figure with hexbin scatter and histograms.

    Layout: 2 rows × 3 cols with hexbin spanning both rows on the right.
    - xDisp (raster) | yDisp (raster)     | xyDisp_comp (hexbin, spans both)
    - ncc (raster)   | xyDisp_hist (hist) |

    Rasters are decimated to *preview_px* before drawing (see :func:`_preview`);
    pass ``preview_px=None`` to render at full resolution.  The histogram and
    NMAD annotations are therefore computed on the decimated sample — they are
    display-quality.  Authoritative statistics come from the pair stats JSON
    written by :func:`~geomulticorr.stats.stats.save_corrected_stats`.
    """
    xDisp = _preview(xDisp, preview_px)
    yDisp = _preview(yDisp, preview_px)
    ncc = _preview(ncc, preview_px)

    fig, axs = plt.subplot_mosaic(
        [["xDisp", "yDisp", "xyDisp_comp"], ["ncc", "xyDisp_hist", "xyDisp_comp"]],
        width_ratios=[1, 1, 1.5],
        figsize=figsize,
    )
    if fig_name:
        fig.suptitle(fig_name)

    # Colour limits, to the metre; the same for both components by default
    if symmetric_limits:
        vlim_x = vlim_y = shared_disp_limit(xDisp, yDisp, preview_px=None)
    else:
        vlim_x = get_rounded_limits(xDisp, round_to=1)
        vlim_y = get_rounded_limits(yDisp, round_to=1)

    _draw_disp_panels_on_ax(
        axs,
        xDisp,
        yDisp,
        ncc,
        vlim_x,
        vlim_y,
        label="Raw",
        cmap_ew=cmap_ew,
        cmap_ns=cmap_ns,
        cmap_cc=cmap_cc,
        hexbin_gridsize=hexbin_gridsize,
        hexbin_cmap=hexbin_cmap,
        hexbin_nmad_multiplier=hexbin_nmad_multiplier,
        hexbin_log_scale=hexbin_log_scale,
    )

    fig.tight_layout(pad=1.0, w_pad=0.3, h_pad=0.4)
    return fig


def plot_show_final_results(
    xDisp,
    yDisp,
    ncc,
    vlim: float | None = None,
    nmad_text: str | None = None,
    figsize: tuple[float, float] = (12, 6),
    cmap_ew: str = "PuOr",
    cmap_ns: str = "PiYG",
    cmap_cc: str = "binary_r",
    fig_name: str | None = None,
    hexbin_gridsize: int = 200,
    hexbin_cmap: str = "viridis",
    hexbin_nmad_multiplier: float = 1.0,
    hexbin_log_scale: bool = True,
    preview_px: int | None = PLOT_PREVIEW_PX,
) -> plt.Figure:
    """Final corrected maps of a pair, in the layout of :func:`plot_show_raw_results`.

    Drawn with the colour limits of the raw figure (``vlim``), so the two can be
    compared side by side. As there, the numbers inside the panels come from the
    decimated sample; *nmad_text* carries the authoritative ones.

    :param xDisp: Corrected EW displacement raster.
    :param yDisp: Corrected NS displacement raster.
    :param ncc: Correlation coefficient raster, or ``None``.
    :param vlim: Colour limit in metres, normally :func:`shared_disp_limit` of
        the raw maps. ``None`` takes it from the corrected maps.
    :param nmad_text: Second title line, e.g. the NMAD before → after.
    :param figsize: Figure size.
    :param cmap_ew: Colormap of the EW map.
    :param cmap_ns: Colormap of the NS map.
    :param cmap_cc: Colormap of the NCC map.
    :param fig_name: Title, normally the ``pa_key``.
    :param hexbin_gridsize: Grid size of the density panel.
    :param hexbin_cmap: Colormap of the density panel.
    :param hexbin_nmad_multiplier: Half-axes of the density ellipse, in number
        of NMAD.
    :param hexbin_log_scale: Logarithmic colour scale of the density panel.
    :param preview_px: Decimation target; ``None`` draws at full resolution.
    :returns: The figure; the caller saves and closes it.
    """
    xDisp = _preview(xDisp, preview_px)
    yDisp = _preview(yDisp, preview_px)
    ncc = _preview(ncc, preview_px)
    if vlim is None:
        vlim = shared_disp_limit(xDisp, yDisp, preview_px=None)

    fig, axs = plt.subplot_mosaic(
        [["xDisp", "yDisp", "xyDisp_comp"], ["ncc", "xyDisp_hist", "xyDisp_comp"]],
        width_ratios=[1, 1, 1.5],
        figsize=figsize,
    )
    title = "\n".join(t for t in (fig_name, nmad_text) if t)
    if title:
        fig.suptitle(title)

    _draw_disp_panels_on_ax(
        axs,
        xDisp,
        yDisp,
        ncc,
        vlim,
        vlim,
        label="Corr.",
        cmap_ew=cmap_ew,
        cmap_ns=cmap_ns,
        cmap_cc=cmap_cc,
        hexbin_gridsize=hexbin_gridsize,
        hexbin_cmap=hexbin_cmap,
        hexbin_nmad_multiplier=hexbin_nmad_multiplier,
        hexbin_log_scale=hexbin_log_scale,
    )

    fig.tight_layout(pad=1.0, w_pad=0.3, h_pad=0.4)
    return fig


def _apply_keep_mask(raster: gu.Raster, keep) -> gu.Raster:
    """Return a copy of *raster* with non-kept (``keep == False``) pixels masked out."""
    if keep is None:
        return raster
    import numpy.ma as ma

    base_mask = np.ma.getmaskarray(raster.data)
    new_mask = base_mask | ~np.asarray(keep, dtype=bool)
    return raster.copy(new_array=ma.array(raster.data.data, mask=new_mask))


def plot_show_corrected_results(
    xDisp,
    yDisp,
    ncc,
    x_stable=None,
    y_stable=None,
    figsize: tuple[float, float] = (14, 12),
    cmap_ew: str = "PuOr",
    cmap_ns: str = "PiYG",
    cmap_cc: str = "binary_r",
    fig_name=None,
    symmetric_limits: bool = True,
    hexbin_gridsize: int = 200,
    hexbin_cmap: str = "viridis",
    hexbin_nmad_multiplier: float = 1.0,
    hexbin_log_scale: bool = True,
    preview_px: int | None = PLOT_PREVIEW_PX,
) -> plt.Figure:
    """Corrected-displacement dashboard (3×3) with stable-area panels.

    Layout::

        EW disp   | NS disp             | EW-vs-NS density, all corrected pixels
        EW stable | NS stable           | EW-vs-NS density, stable area
        NCC       | histograms, all     | histograms, stable area

    The *stable* panels show the corrected displacement with non-stable pixels
    masked out (the pixels the corrections were fitted on).  ``x_stable`` /
    ``y_stable`` are boolean *keep* masks; if ``None`` the full field is shown.
    The two density panels share their cells and colour scale, the two
    histogram panels their displacement axis and bars.

    Rasters and stable masks are decimated to *preview_px* before drawing (see
    :func:`_preview`); pass ``preview_px=None`` to render at full resolution.
    The histogram and NMAD annotations are therefore computed on the decimated
    sample — they are display-quality.  Authoritative statistics come from the
    pair stats JSON written by
    :func:`~geomulticorr.stats.stats.save_corrected_stats`.
    """
    xDisp = _preview(xDisp, preview_px)
    yDisp = _preview(yDisp, preview_px)
    ncc = _preview(ncc, preview_px)
    x_stable = _preview_mask(x_stable, preview_px)
    y_stable = _preview_mask(y_stable, preview_px)

    fig, axs = plt.subplot_mosaic(
        [
            ["xDisp", "yDisp", "xyDisp_comp"],
            ["xStable", "yStable", "xyStable_comp"],
            ["ncc", "xyDisp_hist", "xyStable_hist"],
        ],
        figsize=figsize,
    )
    if fig_name:
        fig.suptitle(fig_name)

    vlim_x = get_rounded_limits(xDisp, round_to=1, symmetric=True)
    vlim_y = get_rounded_limits(yDisp, round_to=1, symmetric=True)
    if symmetric_limits:
        vlim_x = vlim_y = max(vlim_x, vlim_y)

    density = _draw_disp_panels_on_ax(
        axs,
        xDisp,
        yDisp,
        ncc,
        vlim_x,
        vlim_y,
        label="Corrected",
        cmap_ew=cmap_ew,
        cmap_ns=cmap_ns,
        cmap_cc=cmap_cc,
        hexbin_gridsize=hexbin_gridsize,
        hexbin_cmap=hexbin_cmap,
        hexbin_nmad_multiplier=hexbin_nmad_multiplier,
        hexbin_log_scale=hexbin_log_scale,
        hist_title="Corrected displacement histograms",
        density_title="Displacement density (all corrected)",
    )

    # Stable-area-only displacement (non-stable pixels greyed out)
    x_on_stable = _apply_keep_mask(xDisp, x_stable)
    y_on_stable = _apply_keep_mask(yDisp, y_stable)
    x_on_stable.plot(
        ax=axs["xStable"],
        cmap=cmap_ew,
        vmin=-vlim_x,
        vmax=vlim_x,
        title="EW (stable area)",
        cbar_title="Surf. disp (m)",
    )
    y_on_stable.plot(
        ax=axs["yStable"],
        cmap=cmap_ns,
        vmin=-vlim_y,
        vmax=vlim_y,
        title="NS (stable area)",
        cbar_title="Surf. disp (m)",
    )
    _draw_disp_density_on_ax(
        axs["xyStable_comp"],
        x_on_stable,
        y_on_stable,
        vlim_x,
        vlim_y,
        title="Displacement density (stable area)",
        gridsize=hexbin_gridsize,
        cmap=hexbin_cmap,
        nmad_multiplier=hexbin_nmad_multiplier,
        log_scale=hexbin_log_scale,
        like=density,
    )
    _draw_disp_hist_on_ax(
        axs["xyStable_hist"],
        x_on_stable,
        y_on_stable,
        title="Corrected displacement histograms (stable area)",
        xlim=axs["xyDisp_hist"].get_xlim(),
    )

    fig.tight_layout(pad=1.0, w_pad=0.3, h_pad=0.4)
    return fig


def plot_correction_gain(
    pair_stats: dict,
    fig_name: str | None = None,
    figsize: tuple[float, float] = (6, 4),
    ax=None,
) -> tuple[plt.Figure, plt.Axes]:
    """NMAD of one pair, before the corrections and after each step.

    Measured on stable ground, or on all the valid pixels when the pair was
    corrected without masks (the y label says which). ``MedianCentering`` only
    shifts the values, so it never changes the NMAD.

    :param pair_stats: The pair stats dict, from
        :func:`~geomulticorr.stats.stats.load_pair_stats`.
    :param fig_name: Title; default the pair key.
    :param figsize: Figure size, ignored when *ax* is given.
    :param ax: Axes to draw into; a new figure is created when ``None``.
    :returns: ``(fig, ax)``; the caller saves and closes the figure.
    :raises ValueError: The pair has no correction statistics.
    """
    from geomulticorr.utils._corrections_frame import (
        corrections_gain_frame,
        nmad_column,
    )
    from geomulticorr.utils._weights_frame import WEIGHT_DIRECTION_COLORS

    frame = corrections_gain_frame([pair_stats])
    if frame.empty:
        raise ValueError("no correction statistics: run apply_pairs_corrections first")
    column = nmad_column(frame)
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=figsize)
    highest = frame.groupby("order")[column].transform("max")
    for comp, group in frame.assign(top=highest).groupby("comp"):
        color = WEIGHT_DIRECTION_COLORS[comp]
        ax.plot(group["order"], group[column], "o-", color=color, label=comp)
        for x, y, top in zip(group["order"], group[column], group["top"]):
            if np.isfinite(y):
                ax.annotate(
                    f"{y:.2f}", (x, y), xytext=(0, 6 if y == top else -14), textcoords="offset points",
                    ha="center", fontsize=8, color=color,
                )  # fmt: skip
    steps = frame.drop_duplicates("order")
    ax.set_xticks(steps["order"], steps["step"])
    ax.margins(x=0.1, y=0.15)
    ax.set_ylim(bottom=0)  # so that the drop is seen at its true size
    where = "stable ground" if column == "nmad_stable" else "all valid pixels"
    ax.set_ylabel(f"NMAD, {where} (m)")
    ax.set_title(fig_name or frame["pa_key"].iloc[0], fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_corrections_summary(
    frame: pd.DataFrame,
    fig_name: str | None = None,
    figsize: tuple[float, float] = (12, 5.5),
) -> plt.Figure:
    """How much the corrections gained over a whole archive.

    Left: NMAD before vs after all the corrections, one point per pair (``hypot``
    of EW and NS), coloured by sensor; below the 1:1 line the pair improved.
    Right: gain of each step over the state just before it, as box plots with
    whiskers at the 5th and 95th percentiles.

    :param frame: Output of
        :func:`~geomulticorr.utils._corrections_frame.corrections_gain_frame`.
    :param fig_name: First title line; the second gives the number of pairs and
        the median gain.
    :param figsize: Figure size.
    :returns: The figure; the caller saves and closes it.
    :raises ValueError: No pair has an NMAD before and after the corrections.
    """
    from geomulticorr.utils._corrections_frame import (
        corrections_gain_summary,
        pair_gains,
        step_gains,
    )
    from geomulticorr.utils._weights_frame import (
        WEIGHT_DIRECTION_COLORS,
        sensor_colors,
    )

    pairs, steps = pair_gains(frame), step_gains(frame)
    if pairs.empty:
        raise ValueError("no pair with an NMAD before and after the corrections")
    info = corrections_gain_summary(frame)
    fig, (left, right) = plt.subplots(1, 2, figsize=figsize)

    colors = sensor_colors(pairs["sensor"])
    for sensor, group in pairs.groupby("sensor"):
        left.scatter(
            group["raw"], group["final"], s=22, alpha=0.7, lw=0,
            color=colors[sensor], label=f"{sensor or 'unknown'} ({len(group)})",
        )  # fmt: skip
    top = 1.05 * float(pairs[["raw", "final"]].max().max()) or 1.0
    left.plot([0, top], [0, top], color="0.4", lw=1, ls="--", label="no change (1:1)")
    left.set(xlim=(0, top), ylim=(0, top), aspect="equal")
    left.set_xlabel("NMAD before the corrections (m)")
    left.set_ylabel("NMAD after the corrections (m)")
    left.set_title(f"Per pair, {info['ground']} (EW and NS combined)")
    left.grid(alpha=0.3)
    left.legend(fontsize=8, loc="upper left")

    names = list(steps.sort_values("order")["step"].unique())
    handles = []
    for shift, comp in ((-0.2, "EW"), (0.2, "NS")):
        values = steps[steps["comp"] == comp].groupby("step")["gain"]
        drawn = [(i, values.get_group(n)) for i, n in enumerate(names) if n in values.groups]  # fmt: skip
        if not drawn:
            continue
        box = right.boxplot(
            [v for _, v in drawn], positions=[i + shift for i, _ in drawn],
            widths=0.32, whis=(5, 95), patch_artist=True, manage_ticks=False,
            medianprops={"color": "k"}, flierprops={"markersize": 3, "alpha": 0.5},
        )  # fmt: skip
        for patch in box["boxes"]:
            patch.set(facecolor=WEIGHT_DIRECTION_COLORS[comp], alpha=0.6)
        handles.append((box["boxes"][0], comp))
    right.axhline(0, color="0.4", lw=1, ls="--")
    right.set_xticks(range(len(names)), names)
    right.set_xlim(-0.6, len(names) - 0.4)
    right.set_ylabel("NMAD gain over the previous step (%)")
    right.set_title("Per correction step")
    right.grid(axis="y", alpha=0.3)
    if handles:
        right.legend(*zip(*handles), fontsize=8)

    parts = [
        f"{info['n_pairs']} pairs",
        f"median NMAD gain {info['median_gain_pct']:.0f} % "
        f"(EW {info['median_ew_gain_pct']:.0f} %, NS {info['median_ns_gain_pct']:.0f} %)",
        f"{info['n_worse']} worse than before",
    ]
    if info["n_left_out"]:
        parts.append(f"{info['n_left_out']} without {info['ground']} left out")
    fig.suptitle("\n".join(t for t in (fig_name, ", ".join(parts)) if t))
    fig.tight_layout()
    return fig


def plot_median_centering(
    xDisp_before: gu.Raster,
    xDisp_after: gu.Raster,
    yDisp_before: gu.Raster,
    yDisp_after: gu.Raster,
    fig_name: str | None = None,
    figsize: tuple[float, float] = (12, 7),
    cmap_ew: str = "PuOr",
    cmap_ns: str = "PiYG",
    preview_px: int | None = PLOT_PREVIEW_PX,
) -> plt.Figure:
    """3-col × 2-row control figure for a MedianCentering correction step.

    Layout::

        a) EW before  |  b) EW after  |  c) EW histograms before / after
        d) NS before  |  e) NS after  |  f) NS histograms before / after

    Rasters are decimated to *preview_px* before drawing (see :func:`_preview`);
    pass ``preview_px=None`` to render at full resolution.
    """
    xDisp_before = _preview(xDisp_before, preview_px)
    xDisp_after = _preview(xDisp_after, preview_px)
    yDisp_before = _preview(yDisp_before, preview_px)
    yDisp_after = _preview(yDisp_after, preview_px)

    fig, axs = plt.subplot_mosaic(
        [["a)", "b)", "c)"], ["d)", "e)", "f)"]],
        figsize=figsize,
    )
    if fig_name:
        fig.suptitle(f"{fig_name} — Median centering")

    vlim_x = get_rounded_limits(xDisp_before, round_to=1, symmetric=True)
    vlim_y = get_rounded_limits(yDisp_before, round_to=1, symmetric=True)

    xDisp_before.plot(
        ax=axs["a)"], cmap=cmap_ew, vmin=-vlim_x, vmax=vlim_x, title="EW before"
    )
    xDisp_after.plot(
        ax=axs["b)"], cmap=cmap_ew, vmin=-vlim_x, vmax=vlim_x, title="EW after"
    )
    _draw_histogram_on_ax(
        axs["c)"],
        [xDisp_before.data, xDisp_after.data],
        ["EW before", "EW after"],
        symmetric_xlim=True,
        cmap=cmap_ew,
    )
    axs["c)"].set_title("EW histogram")
    axs["c)"].set_xlabel("Displacement (m)")
    axs["c)"].set_ylabel("Count")

    yDisp_before.plot(
        ax=axs["d)"], cmap=cmap_ns, vmin=-vlim_y, vmax=vlim_y, title="NS before"
    )
    yDisp_after.plot(
        ax=axs["e)"], cmap=cmap_ns, vmin=-vlim_y, vmax=vlim_y, title="NS after"
    )
    _draw_histogram_on_ax(
        axs["f)"],
        [yDisp_before.data, yDisp_after.data],
        ["NS before", "NS after"],
        symmetric_xlim=True,
        cmap=cmap_ns,
    )
    axs["f)"].set_title("NS histogram")
    axs["f)"].set_xlabel("Displacement (m)")
    axs["f)"].set_ylabel("Count")

    fig.tight_layout()
    return fig


def _finalize_diagnostic_panel(
    ax,
    drew: bool,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    hline_ls: str = "--",
) -> None:
    """Format and annotate a diagnostic panel (seam profile, stripe profile, etc.)

    If ``drew`` is True, adds axis labels, title, legend, grid, and horizontal
    reference line. If False, turns off the axis and displays a "no data" message.
    """
    if drew:
        ax.axhline(0, color="k", ls=hline_ls, lw=0.6, alpha=0.6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    else:
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No profile metadata available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )


def _draw_seam_profile_on_ax(ax, step, *, label_prefix, c_before, c_after) -> bool:
    """Draw one component's fitted seam profile (binned median vs residual after).

    Reads ``profile_centers`` / ``profile_median`` / ``profile_fitted`` from
    ``step.meta``.  ``before`` is the binned stable-ground median; ``after`` is
    ``median − fitted`` (the residual once the fitted profile is subtracted).
    Returns ``True`` if anything was drawn.
    """
    meta = getattr(step, "meta", {}) or {}
    centers = meta.get("profile_centers")
    median = meta.get("profile_median")
    fitted = meta.get("profile_fitted")
    if centers is None or median is None:
        return False
    centers = np.asarray(centers, dtype=float)
    median = np.asarray(median, dtype=float)
    ax.plot(
        centers,
        median,
        ls="--",
        lw=1.5,
        color=c_before,
        alpha=0.9,
        label=f"{label_prefix} before",
    )
    if fitted is not None:
        fitted = np.asarray(fitted, dtype=float)
        ax.plot(
            centers,
            median - fitted,
            ls="-",
            lw=1.8,
            color=c_after,
            label=f"{label_prefix} after",
        )
    return True


def plot_directional_bias_correction(
    step_ew,
    step_ns,
    xDisp_before: gu.Raster,
    xDisp_after: gu.Raster,
    yDisp_before: gu.Raster,
    yDisp_after: gu.Raster,
    fig_name: str | None = None,
    figsize: tuple[float, float] = (16, 13),
    cmap_ew: str = "PuOr",
    cmap_ns: str = "PiYG",
    cmap_bias: str = "RdBu_r",
    preview_px: int | None = PLOT_PREVIEW_PX,
) -> plt.Figure:
    """Control figure for a DirectionalBiasCorrection step.

    The removed bias is the surface that was subtracted (before − after).
    The bottom panel shows the fitted 1-D seam profiles of **both** components
    (EW & NS, side-by-side) from ``step_ew.meta`` / ``step_ns.meta``
    (``profile_centers`` / ``profile_median`` / ``profile_fitted``), with
    before (dashed) and residual after (solid) on each.

    Layout::

        a) EW before  |  b) EW bias  |  c) EW after  |  d) EW histogram
        e) NS before  |  f) NS bias  |  g) NS after  |  h) NS histogram
        i) EW seam profile  |  i) EW seam profile  |  j) NS seam profile  |  j) NS seam profile

    Raster panels are decimated to *preview_px* before drawing (see
    :func:`_preview`); pass ``preview_px=None`` to render at full resolution.
    The 1-D seam profiles come from ``step.meta`` and are unaffected.
    """
    xDisp_before = _preview(xDisp_before, preview_px)
    xDisp_after = _preview(xDisp_after, preview_px)
    yDisp_before = _preview(yDisp_before, preview_px)
    yDisp_after = _preview(yDisp_after, preview_px)

    fig, axs = plt.subplot_mosaic(
        [["a)", "b)", "c)", "d)"], ["e)", "f)", "g)", "h)"], ["i)", "i)", "j)", "j)"]],
        figsize=figsize,
    )
    angle_ew = step_ew.meta.get("angle_deg") if getattr(step_ew, "meta", None) else None
    angle_ns = step_ns.meta.get("angle_deg") if getattr(step_ns, "meta", None) else None
    title = "Directional bias correction"
    angles = [
        f"EW {angle_ew:.2f}°" if angle_ew is not None else None,
        f"NS {angle_ns:.2f}°" if angle_ns is not None else None,
    ]
    angles = [a for a in angles if a]
    if angles:
        title += " — angle: " + ", ".join(angles)
    if fig_name:
        title = f"{fig_name} — {title}"
    fig.suptitle(title)

    _draw_removed_surface_rows(
        axs,
        _ROW_KEYS,
        xDisp_before,
        xDisp_after,
        yDisp_before,
        yDisp_after,
        cmap_ew=cmap_ew,
        cmap_ns=cmap_ns,
        cmap_removed=cmap_bias,
        removed_label="bias",
    )

    # EW seam profile
    drew_ew = _draw_seam_profile_on_ax(
        axs["i)"], step_ew, label_prefix="EW", c_before=_EW_BEFORE, c_after=_EW_AFTER
    )
    m_ew = getattr(step_ew, "meta", {}) or {}
    sub_ew = []
    if m_ew.get("std_before") is not None and m_ew.get("std_after") is not None:
        sub_ew.append(f"std {m_ew['std_before']:.3f}→{m_ew['std_after']:.3f} m")
    title_ew = "EW seam profile" + (f"  ({'; '.join(sub_ew)})" if sub_ew else "")
    _finalize_diagnostic_panel(
        axs["i)"],
        drew_ew,
        title=title_ew,
        xlabel="Seam-normal coordinate s (m)",
        ylabel="Bias (m)",
        hline_ls=":",
    )

    # NS seam profile
    drew_ns = _draw_seam_profile_on_ax(
        axs["j)"], step_ns, label_prefix="NS", c_before=_NS_BEFORE, c_after=_NS_AFTER
    )
    m_ns = getattr(step_ns, "meta", {}) or {}
    sub_ns = []
    if m_ns.get("std_before") is not None and m_ns.get("std_after") is not None:
        sub_ns.append(f"std {m_ns['std_before']:.3f}→{m_ns['std_after']:.3f} m")
    title_ns = "NS seam profile" + (f"  ({'; '.join(sub_ns)})" if sub_ns else "")
    _finalize_diagnostic_panel(
        axs["j)"],
        drew_ns,
        title=title_ns,
        xlabel="Seam-normal coordinate s (m)",
        ylabel="Bias (m)",
        hline_ls=":",
    )

    fig.tight_layout()
    return fig


# END def


def _flat_disp(raster: gu.Raster) -> np.ndarray:
    """Displacement raster → 1-D float array with NaN for masked pixels."""
    return np.ma.filled(raster.data, np.nan).astype(float).ravel()


def _dem_on_grid(dem: gu.Raster, ref: gu.Raster) -> np.ndarray:
    """Reproject *dem* onto *ref*'s grid (if needed) → 2-D float array with NaNs.

    Unlike the correction-side regrid, a reprojection here is *expected*: the
    plotting path decimates rasters for display (see :func:`_preview`), so
    *ref* is usually a strided preview grid that no stored DEM will match.
    The comparison is still a full grid comparison rather than shape-only, so
    a genuinely misaligned DEM cannot slip through when the shapes happen to
    coincide.
    """
    d, _ = regrid_to_ref(dem, ref)
    return np.ma.filled(d.data, np.nan).astype(float)


def _draw_removed_surface_rows(
    axs: dict,
    keys: dict,
    xDisp_before: gu.Raster,
    xDisp_after: gu.Raster,
    yDisp_before: gu.Raster,
    yDisp_after: gu.Raster,
    *,
    cmap_ew: str,
    cmap_ns: str,
    cmap_removed: str,
    removed_label: str,
) -> tuple[gu.Raster, gu.Raster]:
    """Draw the standard *before | removed | after | hist* rows for EW and NS.

    The removed surface is what was subtracted (``before − after``).  ``keys``
    maps the 8 logical panels to mosaic axis labels: ``ew_before``,
    ``ew_removed``, ``ew_after``, ``ew_hist`` and the ``ns_*`` equivalents.

    Returns the ``(x_removed, y_removed)`` rasters for optional reuse.
    """
    import numpy.ma as ma

    x_removed_data = ma.array(
        xDisp_before.data.data - xDisp_after.data.data,
        mask=np.ma.getmaskarray(xDisp_before.data),
    )
    y_removed_data = ma.array(
        yDisp_before.data.data - yDisp_after.data.data,
        mask=np.ma.getmaskarray(yDisp_before.data),
    )
    x_removed = xDisp_before.copy(new_array=x_removed_data)
    y_removed = yDisp_before.copy(new_array=y_removed_data)

    vlim_x = get_rounded_limits(xDisp_before, round_to=1, symmetric=True)
    vlim_y = get_rounded_limits(yDisp_before, round_to=1, symmetric=True)
    vlim_rx = get_rounded_limits(x_removed, round_to=1, symmetric=True)
    vlim_ry = get_rounded_limits(y_removed, round_to=1, symmetric=True)

    xDisp_before.plot(
        ax=axs[keys["ew_before"]],
        cmap=cmap_ew,
        vmin=-vlim_x,
        vmax=vlim_x,
        title="EW before",
    )
    x_removed.plot(
        ax=axs[keys["ew_removed"]],
        cmap=cmap_removed,
        vmin=-vlim_rx,
        vmax=vlim_rx,
        title=f"EW {removed_label}",
    )
    xDisp_after.plot(
        ax=axs[keys["ew_after"]],
        cmap=cmap_ew,
        vmin=-vlim_x,
        vmax=vlim_x,
        title="EW after",
    )
    _draw_histogram_on_ax(
        axs[keys["ew_hist"]],
        [xDisp_before.data, xDisp_after.data],
        ["EW before", "EW after"],
        symmetric_xlim=True,
        cmap=cmap_ew,
    )
    axs[keys["ew_hist"]].set_title("EW histogram")
    axs[keys["ew_hist"]].set_xlabel("Displacement (m)")
    axs[keys["ew_hist"]].set_ylabel("Count")

    yDisp_before.plot(
        ax=axs[keys["ns_before"]],
        cmap=cmap_ns,
        vmin=-vlim_y,
        vmax=vlim_y,
        title="NS before",
    )
    y_removed.plot(
        ax=axs[keys["ns_removed"]],
        cmap=cmap_removed,
        vmin=-vlim_ry,
        vmax=vlim_ry,
        title=f"NS {removed_label}",
    )
    yDisp_after.plot(
        ax=axs[keys["ns_after"]],
        cmap=cmap_ns,
        vmin=-vlim_y,
        vmax=vlim_y,
        title="NS after",
    )
    _draw_histogram_on_ax(
        axs[keys["ns_hist"]],
        [yDisp_before.data, yDisp_after.data],
        ["NS before", "NS after"],
        symmetric_xlim=True,
        cmap=cmap_ns,
    )
    axs[keys["ns_hist"]].set_title("NS histogram")
    axs[keys["ns_hist"]].set_xlabel("Displacement (m)")
    axs[keys["ns_hist"]].set_ylabel("Count")

    return x_removed, y_removed


# The 8-panel (before | removed | after | hist) × (EW, NS) key map used by the
# ramp/topo/slope templates.
_ROW_KEYS = dict(
    ew_before="a)",
    ew_removed="b)",
    ew_after="c)",
    ew_hist="d)",
    ns_before="e)",
    ns_removed="f)",
    ns_after="g)",
    ns_hist="h)",
)


def plot_ramp_correction(
    xDisp_before: gu.Raster,
    xDisp_after: gu.Raster,
    yDisp_before: gu.Raster,
    yDisp_after: gu.Raster,
    fig_name: str | None = None,
    figsize: tuple[float, float] = (16, 7),
    cmap_ew: str = "PuOr",
    cmap_ns: str = "PiYG",
    cmap_ramp: str = "RdBu_r",
    preview_px: int | None = PLOT_PREVIEW_PX,
) -> plt.Figure:
    """4-col × 2-row control figure for a RampCorrection step.

    The ramp shown is the surface that was subtracted (before − after).

    Layout::

        a) EW before  |  b) EW ramp  |  c) EW after  |  d) EW histograms before / after
        e) NS before  |  f) NS ramp  |  g) NS after  |  h) NS histograms before / after

    Rasters are decimated to *preview_px* before drawing (see :func:`_preview`);
    pass ``preview_px=None`` to render at full resolution.
    """
    xDisp_before = _preview(xDisp_before, preview_px)
    xDisp_after = _preview(xDisp_after, preview_px)
    yDisp_before = _preview(yDisp_before, preview_px)
    yDisp_after = _preview(yDisp_after, preview_px)

    fig, axs = plt.subplot_mosaic(
        [["a)", "b)", "c)", "d)"], ["e)", "f)", "g)", "h)"]],
        figsize=figsize,
    )
    if fig_name:
        fig.suptitle(f"{fig_name} — Ramp correction")

    _draw_removed_surface_rows(
        axs,
        _ROW_KEYS,
        xDisp_before,
        xDisp_after,
        yDisp_before,
        yDisp_after,
        cmap_ew=cmap_ew,
        cmap_ns=cmap_ns,
        cmap_removed=cmap_ramp,
        removed_label="ramp",
    )

    fig.tight_layout()
    return fig


def _plot_topo_like_correction(
    xDisp_before: gu.Raster,
    xDisp_after: gu.Raster,
    yDisp_before: gu.Raster,
    yDisp_after: gu.Raster,
    *,
    predictor: np.ndarray | None,
    predictor_label: str,
    bin_width: float,
    suptitle: str,
    removed_label: str,
    fig_name: str | None,
    figsize: tuple[float, float],
    cmap_ew: str,
    cmap_ns: str,
    cmap_removed: str,
) -> plt.Figure:
    """Shared 4×3 template: removed-surface rows + disp-vs-predictor bottom panels (EW & NS).

    Expects *already-decimated* rasters and a *predictor* built on the same grid
    — the public wrappers decimate first so the DEM is regridded straight onto
    the preview grid rather than onto the full one.
    """
    fig, axs = plt.subplot_mosaic(
        [["a)", "b)", "c)", "d)"], ["e)", "f)", "g)", "h)"], ["i)", "i)", "j)", "j)"]],
        figsize=figsize,
    )
    if fig_name:
        fig.suptitle(f"{fig_name} — {suptitle}")

    _draw_removed_surface_rows(
        axs,
        _ROW_KEYS,
        xDisp_before,
        xDisp_after,
        yDisp_before,
        yDisp_after,
        cmap_ew=cmap_ew,
        cmap_ns=cmap_ns,
        cmap_removed=cmap_removed,
        removed_label=removed_label,
    )

    if predictor is None:
        for ax_key in ["i)", "j)"]:
            axs[ax_key].axis("off")
            axs[ax_key].text(
                0.5,
                0.5,
                "No DEM provided — predictor panel unavailable",
                ha="center",
                va="center",
                transform=axs[ax_key].transAxes,
            )
    else:
        _draw_disp_vs_predictor_component_on_ax(
            axs["i)"],
            _flat_disp(xDisp_before),
            _flat_disp(xDisp_after),
            predictor.ravel(),
            label_prefix="EW",
            c_before=_EW_BEFORE,
            c_after=_EW_AFTER,
            bin_width=bin_width,
            predictor_label=predictor_label,
        )
        _draw_disp_vs_predictor_component_on_ax(
            axs["j)"],
            _flat_disp(yDisp_before),
            _flat_disp(yDisp_after),
            predictor.ravel(),
            label_prefix="NS",
            c_before=_NS_BEFORE,
            c_after=_NS_AFTER,
            bin_width=bin_width,
            predictor_label=predictor_label,
        )

    fig.tight_layout()
    return fig


def plot_topo_correction(
    step_ew,
    step_ns,
    xDisp_before: gu.Raster,
    xDisp_after: gu.Raster,
    yDisp_before: gu.Raster,
    yDisp_after: gu.Raster,
    *,
    dem: gu.Raster | None = None,
    fig_name: str | None = None,
    figsize: tuple[float, float] = (16, 13),
    cmap_ew: str = "PuOr",
    cmap_ns: str = "PiYG",
    cmap_removed: str = "RdBu_r",
    elev_bin_width: float = 100.0,
    preview_px: int | None = PLOT_PREVIEW_PX,
) -> plt.Figure:
    """4-col × 3-row control figure for a TopoCorrection / TopoRampCorrection step.

    Rows 1–2 show *before | trend | after | histogram* for EW and NS.  Row 3
    (full width) shows binned-median displacement vs **elevation** (EW & NS,
    before & after) so the elevation-correlated bias and its removal are visible.
    Requires ``dem=`` (any grid; reprojected internally).

    Rasters are decimated to *preview_px* before drawing (see :func:`_preview`)
    and the DEM is regridded onto that preview grid; pass ``preview_px=None`` to
    render at full resolution.
    """
    xDisp_before = _preview(xDisp_before, preview_px)
    xDisp_after = _preview(xDisp_after, preview_px)
    yDisp_before = _preview(yDisp_before, preview_px)
    yDisp_after = _preview(yDisp_after, preview_px)

    predictor = _dem_on_grid(dem, xDisp_before) if dem is not None else None
    return _plot_topo_like_correction(
        xDisp_before,
        xDisp_after,
        yDisp_before,
        yDisp_after,
        predictor=predictor,
        predictor_label="Elevation (m)",
        bin_width=elev_bin_width,
        suptitle="Topographic correction",
        removed_label="trend",
        fig_name=fig_name,
        figsize=figsize,
        cmap_ew=cmap_ew,
        cmap_ns=cmap_ns,
        cmap_removed=cmap_removed,
    )


def plot_slope_correction(
    step_ew,
    step_ns,
    xDisp_before: gu.Raster,
    xDisp_after: gu.Raster,
    yDisp_before: gu.Raster,
    yDisp_after: gu.Raster,
    *,
    dem: gu.Raster | None = None,
    fig_name: str | None = None,
    figsize: tuple[float, float] = (16, 13),
    cmap_ew: str = "PuOr",
    cmap_ns: str = "PiYG",
    cmap_removed: str = "RdBu_r",
    slope_bin_width: float = 2.0,
    preview_px: int | None = PLOT_PREVIEW_PX,
) -> plt.Figure:
    """4-col × 3-row control figure for a SlopeRampCorrection step.

    Same layout as :func:`plot_topo_correction`, but the row-3 panel shows
    binned-median displacement vs **terrain slope** (degrees, derived from the
    DEM via :func:`~geomulticorr.corrections.fit.compute_slope`).
    Requires ``dem=``.

    Rasters are decimated to *preview_px* before drawing (see :func:`_preview`)
    and the DEM is regridded onto that preview grid; pass ``preview_px=None`` to
    render at full resolution.  Note that slope derived from a decimated DEM is
    slightly smoother than slope at native resolution — this panel is a
    diagnostic view, not the surface the correction was fitted on.
    """
    xDisp_before = _preview(xDisp_before, preview_px)
    xDisp_after = _preview(xDisp_after, preview_px)
    yDisp_before = _preview(yDisp_before, preview_px)
    yDisp_after = _preview(yDisp_after, preview_px)

    predictor = None
    if dem is not None:
        dem_arr = _dem_on_grid(dem, xDisp_before)
        predictor = compute_slope(dem_arr, xDisp_before.transform)
    return _plot_topo_like_correction(
        xDisp_before,
        xDisp_after,
        yDisp_before,
        yDisp_after,
        predictor=predictor,
        predictor_label="Terrain slope (°)",
        bin_width=slope_bin_width,
        suptitle="Slope-ramp correction",
        removed_label="trend",
        fig_name=fig_name,
        figsize=figsize,
        cmap_ew=cmap_ew,
        cmap_ns=cmap_ns,
        cmap_removed=cmap_removed,
    )


def _draw_stripe_profile_on_ax(ax, step, *, label_prefix, c_before, c_after) -> bool:
    """Draw one component's 1-D stripe profile (raw vs model vs residual).

    Reads ``profile_raw`` / ``profile_model`` / ``spacing`` from ``step.meta``.
    ``before`` = raw stable-ground profile; the fitted ``model`` is drawn thin;
    ``after`` = ``raw − model``.  Returns ``True`` if anything was drawn.
    """
    meta = getattr(step, "meta", {}) or {}
    profile_raw = meta.get("profile_raw")
    if profile_raw is None:
        return False
    profile_raw = np.asarray(profile_raw, dtype=float)
    profile_model = meta.get("profile_model")
    spacing = meta.get("spacing", 1.0)
    coord = np.arange(len(profile_raw)) * spacing
    ax.plot(
        coord,
        profile_raw,
        ls="--",
        lw=1.0,
        color=c_before,
        alpha=0.9,
        label=f"{label_prefix} before",
    )
    if profile_model is not None:
        profile_model = np.asarray(profile_model, dtype=float)
        ax.plot(
            coord,
            profile_model,
            ls=":",
            lw=1.4,
            color=c_after,
            alpha=0.7,
            label=f"{label_prefix} model",
        )
        ax.plot(
            coord,
            profile_raw - profile_model,
            ls="-",
            lw=1.6,
            color=c_after,
            label=f"{label_prefix} after",
        )
    return True


def _fmt_band(band) -> str | None:
    """Format a (lo, hi) wavelength band in metres as 'lo–hi m'."""
    if band is None:
        return None
    lo, hi = band
    return f"{lo:.0f}–{'∞' if hi is None else f'{hi:.0f}'} m"


def plot_destriping_correction(
    step_ew,
    step_ns,
    xDisp_before: gu.Raster,
    xDisp_after: gu.Raster,
    yDisp_before: gu.Raster,
    yDisp_after: gu.Raster,
    fig_name: str | None = None,
    figsize: tuple[float, float] = (16, 13),
    cmap_ew: str = "PuOr",
    cmap_ns: str = "PiYG",
    cmap_bias: str = "RdBu_r",
    preview_px: int | None = PLOT_PREVIEW_PX,
) -> plt.Figure:
    """Control figure for an Along-/Across-track destriping step.

    The removed undulation is the surface that was subtracted (before − after).
    The bottom panel shows the 1-D stripe profiles of **both** components
    (EW & NS, side-by-side) from ``step_ew.meta`` / ``step_ns.meta``
    (``profile_raw`` vs fitted ``profile_model`` vs residual).

    Layout::

        a) EW before  |  b) EW undulation  |  c) EW after  |  d) EW histogram
        e) NS before  |  f) NS undulation  |  g) NS after  |  h) NS histogram
        i) EW stripe profile  |  i) EW stripe profile  |  j) NS stripe profile  |  j) NS stripe profile

    Raster panels are decimated to *preview_px* before drawing (see
    :func:`_preview`); pass ``preview_px=None`` to render at full resolution.
    The 1-D stripe profiles come from ``step.meta`` and are unaffected.
    """
    xDisp_before = _preview(xDisp_before, preview_px)
    xDisp_after = _preview(xDisp_after, preview_px)
    yDisp_before = _preview(yDisp_before, preview_px)
    yDisp_after = _preview(yDisp_after, preview_px)

    fig, axs = plt.subplot_mosaic(
        [["a)", "b)", "c)", "d)"], ["e)", "f)", "g)", "h)"], ["i)", "i)", "j)", "j)"]],
        figsize=figsize,
    )
    band_ew = _fmt_band((getattr(step_ew, "meta", {}) or {}).get("band"))
    band_ns = _fmt_band((getattr(step_ns, "meta", {}) or {}).get("band"))
    title = "Destriping correction"
    bands = [f"EW {band_ew}" if band_ew else None, f"NS {band_ns}" if band_ns else None]
    bands = [b for b in bands if b]
    if bands:
        title += " — band: " + ", ".join(bands)
    if fig_name:
        title = f"{fig_name} — {title}"
    fig.suptitle(title)

    _draw_removed_surface_rows(
        axs,
        _ROW_KEYS,
        xDisp_before,
        xDisp_after,
        yDisp_before,
        yDisp_after,
        cmap_ew=cmap_ew,
        cmap_ns=cmap_ns,
        cmap_removed=cmap_bias,
        removed_label="undulation",
    )

    # EW stripe profile
    drew_ew = _draw_stripe_profile_on_ax(
        axs["i)"], step_ew, label_prefix="EW", c_before=_EW_BEFORE, c_after=_EW_AFTER
    )
    m_ew = getattr(step_ew, "meta", {}) or {}
    sub_ew = []
    if m_ew.get("std_before") is not None and m_ew.get("std_after") is not None:
        sub_ew.append(f"std {m_ew['std_before']:.3f}→{m_ew['std_after']:.3f} m")
    title_ew = "EW stripe profile" + (f"  ({'; '.join(sub_ew)})" if sub_ew else "")
    _finalize_diagnostic_panel(
        axs["i)"],
        drew_ew,
        title=title_ew,
        xlabel="Profile-axis coordinate (m)",
        ylabel="Displacement (m)",
        hline_ls="--",
    )

    # NS stripe profile
    drew_ns = _draw_stripe_profile_on_ax(
        axs["j)"], step_ns, label_prefix="NS", c_before=_NS_BEFORE, c_after=_NS_AFTER
    )
    m_ns = getattr(step_ns, "meta", {}) or {}
    sub_ns = []
    if m_ns.get("std_before") is not None and m_ns.get("std_after") is not None:
        sub_ns.append(f"std {m_ns['std_before']:.3f}→{m_ns['std_after']:.3f} m")
    title_ns = "NS stripe profile" + (f"  ({'; '.join(sub_ns)})" if sub_ns else "")
    _finalize_diagnostic_panel(
        axs["j)"],
        drew_ns,
        title=title_ns,
        xlabel="Profile-axis coordinate (m)",
        ylabel="Displacement (m)",
        hline_ls="--",
    )

    fig.tight_layout()
    return fig


def plot_correction_result(
    step_ew,
    step_ns,
    xDisp_before: gu.Raster,
    xDisp_after: gu.Raster,
    yDisp_before: gu.Raster,
    yDisp_after: gu.Raster,
    fig_name: str | None = None,
    *,
    dem: gu.Raster | None = None,
    preview_px: int | None = PLOT_PREVIEW_PX,
    **_,
) -> plt.Figure:
    """Dispatch to the appropriate before/after figure for a correction step.

    ``step_ew`` / ``step_ns`` are the fitted EW and NS steps (their ``.meta`` feeds
    the diagnostic bottom panels); routing is decided on ``type(step_ew)``:

    - ``DirectionalBiasCorrection`` → :func:`plot_directional_bias_correction`
    - ``AlongTrackDestriping`` / ``AcrossTrackDestriping`` → :func:`plot_destriping_correction`
    - ``SlopeRampCorrection`` → :func:`plot_slope_correction` (needs ``dem=``)
    - ``TopoCorrection`` / ``TopoRampCorrection`` → :func:`plot_topo_correction` (needs ``dem=``)
    - ``RampCorrection`` → :func:`plot_ramp_correction`
    - All other steps → :func:`plot_median_centering`
    """
    if isinstance(step_ew, DirectionalBiasCorrection):
        return plot_directional_bias_correction(
            step_ew,
            step_ns,
            xDisp_before,
            xDisp_after,
            yDisp_before,
            yDisp_after,
            fig_name=fig_name,
            preview_px=preview_px,
        )
    if isinstance(step_ew, (AlongTrackDestriping, AcrossTrackDestriping)):
        return plot_destriping_correction(
            step_ew,
            step_ns,
            xDisp_before,
            xDisp_after,
            yDisp_before,
            yDisp_after,
            fig_name=fig_name,
            preview_px=preview_px,
        )
    if isinstance(step_ew, SlopeRampCorrection):
        return plot_slope_correction(
            step_ew,
            step_ns,
            xDisp_before,
            xDisp_after,
            yDisp_before,
            yDisp_after,
            dem=dem,
            fig_name=fig_name,
            preview_px=preview_px,
        )
    if isinstance(step_ew, (TopoCorrection, TopoRampCorrection)):
        return plot_topo_correction(
            step_ew,
            step_ns,
            xDisp_before,
            xDisp_after,
            yDisp_before,
            yDisp_after,
            dem=dem,
            fig_name=fig_name,
            preview_px=preview_px,
        )
    if isinstance(step_ew, RampCorrection):
        return plot_ramp_correction(
            xDisp_before,
            xDisp_after,
            yDisp_before,
            yDisp_after,
            fig_name=fig_name,
            preview_px=preview_px,
        )
    return plot_median_centering(
        xDisp_before,
        xDisp_after,
        yDisp_before,
        yDisp_after,
        fig_name=fig_name,
        preview_px=preview_px,
    )


def plot_disp_vs_elev_raw(
    disp_vals: np.ndarray,
    elev_vals: np.ndarray,
    xlabel: str = "Displacement (m)",
    ylabel: str = "Elevation (m)",
    fig_name: str | None = None,
    figsize: tuple[float, float] = (7, 5),
) -> tuple[plt.Figure, plt.Axes]:
    """Scatter plot of displacement vs elevation with a linear regression overlay.

    :param disp_vals: 1-D array of valid (finite) displacement values.
    :param elev_vals: 1-D array of valid (finite) elevation values.
    :param xlabel: x axis label.
    :param ylabel: y axis label.
    :param fig_name: Optional figure title.
    :param figsize: Figure size in inches.
    :returns: ``fig, ax``.
    """
    slope, intercept, r, p, _ = linregress(disp_vals, elev_vals)

    fig, ax = plt.subplots(figsize=figsize)
    if fig_name:
        ax.set_title(fig_name)

    ax.scatter(
        disp_vals, elev_vals, s=0.5, alpha=0.3, color="steelblue", label="pixels"
    )
    x_line = np.linspace(disp_vals.min(), disp_vals.max(), 200)
    ax.plot(
        x_line,
        slope * x_line + intercept,
        color="crimson",
        lw=2,
        label=f"slope={slope:.4f}, R²={r**2:.3f}, p={p:.2e}",
    )
    ax.axhline(np.median(elev_vals), color="gray", lw=0.8, ls=":", alpha=0.7)
    ax.axvline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, ax


def plot_disp_vs_elev_bins(
    disp_vals: np.ndarray,
    elev_vals: np.ndarray,
    n_bins: int = 30,
    min_pixels: int = 10,
    xlabel: str = "Displacement (m)",
    ylabel: str = "Elevation (m)",
    fig_name: str | None = None,
    figsize: tuple[float, float] = (7, 5),
    color: str = "steelblue",
) -> tuple[plt.Figure, plt.Axes]:
    """Median displacement per elevation band with ± NMAD uncertainty envelope.

    Bins *elev_vals* into *n_bins* equal-width bands and computes the median
    and NMAD of *disp_vals* within each band.  Bins with fewer than
    *min_pixels* pixels are silently dropped.

    :param disp_vals: 1-D array of valid (finite) displacement values.
    :param elev_vals: 1-D array of valid (finite) elevation values.
    :param n_bins: Number of equal-width elevation bins.
    :param min_pixels: Minimum pixel count required to include a bin.
    :param xlabel: x axis label.
    :param ylabel: y axis label.
    :param fig_name: Optional figure title.
    :param figsize: Figure size in inches.
    :param color: Line and fill colour.
    :returns: ``fig, ax``.
    """
    edges = np.linspace(elev_vals.min(), elev_vals.max(), n_bins + 1)
    bin_centers, medians, nmads = _bin_disp_by_predictor(
        disp_vals, elev_vals, edges, min_pixels=min_pixels
    )

    fig, ax = plt.subplots(figsize=figsize)
    if fig_name:
        ax.set_title(fig_name)

    ax.plot(medians, bin_centers, marker="o", ms=4, color=color, label="Median per bin")
    ax.fill_betweenx(
        bin_centers,
        medians - nmads,
        medians + nmads,
        alpha=0.25,
        color=color,
        label="± NMAD",
    )
    ax.axvline(0, color="k", lw=0.8, ls="--", alpha=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, ax


def plot_disp_vs_elev_hexbin(
    disp_vals: np.ndarray,
    elev_vals: np.ndarray,
    gridsize: int = 60,
    mincnt: int = 5,
    cmap: str = "YlOrRd",
    log_scale: bool = True,
    xlabel: str = "Displacement (m)",
    ylabel: str = "Elevation (m)",
    fig_name: str | None = None,
    figsize: tuple[float, float] = (7, 5),
) -> tuple[plt.Figure, plt.Axes]:
    """2-D density hexbin plot of displacement vs elevation.

    :param disp_vals: 1-D array of valid (finite) displacement values.
    :param elev_vals: 1-D array of valid (finite) elevation values.
    :param gridsize: Number of hexagons along the x-axis.
    :param mincnt: Minimum count per hexagon to display.
    :param cmap: Matplotlib colormap name.
    :param log_scale: If ``True``, use logarithmic colour scaling
        (``bins='log'``).
    :param xlabel: x axis label.
    :param ylabel: y axis label.
    :param fig_name: Optional figure title.
    :param figsize: Figure size in inches.
    :returns: ``fig, ax``.
    """
    fig, ax = plt.subplots(figsize=figsize)
    if fig_name:
        ax.set_title(fig_name)

    hb = ax.hexbin(
        disp_vals,
        elev_vals,
        gridsize=gridsize,
        cmap=cmap,
        mincnt=mincnt,
        bins="log" if log_scale else None,
    )
    ax.axvline(0, color="k", lw=0.8, ls="--", alpha=0.6)

    cb_label = "log count" if log_scale else "count"
    plt.colorbar(hb, ax=ax, label=cb_label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    return fig, ax


def sample_raster(
    points_fn: gpd.GeoDataFrame | str | pathlib.Path,
    raster_fn: rasterio.io.DatasetReader | str | pathlib.Path,
    with_buffer: int | float = None,
) -> gpd.GeoDataFrame:
    """Tool for sampling raster file.

    :param points_fn: GeoDataFrame of XYZ points.
    :param raster_fn: Raster dataset.
    :param with_buffer: Buffer radius in raster units. Defaults to None.
    :returns: Return the same GeoDataFrame of XYZ points with a new column containing sampled values based on point or buffer strategy.
    """
    # TODO: This function suppose that each GeoDataFrame contain a column named point_id.
    # Check input format
    if isinstance(points_fn, gpd.GeoDataFrame) == False:
        points_df = gpd.open(points_fn)
    else:
        points_df = points_fn
    # END if
    if isinstance(raster_fn, rasterio.io.DatasetReader) == False:
        raster_ds = rasterio.open(raster_fn)
    else:
        raster_ds = raster_fn
    # END if
    # Check if epsg codes are coherent
    if raster_ds.crs.to_epsg() != points_df.crs.to_epsg():
        print(
            f"Different spatial reference found. Projecting {points_fn} into raster_ds.crs.to_epsg()"
        )
        # TODO: project
    else:
        pass
    # END if
    if with_buffer is not None:
        buffer = points_df.buffer(with_buffer)
        gdf_buffer = gpd.GeoDataFrame(
            {"index": buffer.index.tolist(), "geometry": buffer.geometry}
        ).set_index("index")
        # Reading raster
        raster_data = raster_ds.read(1)
        # Get column name from filename and filling with nan
        col_name = raster_fn.name.split(".")[0]
        # Creating new column based on new `col_name`
        points_df[col_name] = np.nan
        # Iterate though each column (i.e. feature)
        ras_stats = rasterstats.zonal_stats(
            gdf_buffer,
            raster_data,
            affine=raster_ds.transform,
            stats=["mean"],
            geojson_out=True,
        )
        for i in range(len(ras_stats)):
            points_df[col_name].loc[int(ras_stats[i]["id"])] = ras_stats[i][
                "properties"
            ]["mean"]
    else:
        # Reading raster
        raster_data = raster_ds.read(1)
        # Get column name from filename and filling with nan
        col_name = raster_fn.name.split(".")[0]
        # Creating new column based on new `col_name`
        points_df[col_name] = np.nan
        # Iterate though each column (i.e. feature)
        for index, row in points_df.iterrows():
            point_name = row["point_id"]
            x = row["geometry"].x
            y = row["geometry"].y
            # getting row and col index to sample value
            rowIndex, colIndex = raster_ds.index(x, y)
            # Filling dataframe with sampled values based on index values
            points_df[col_name].loc[index] = raster_data[rowIndex, colIndex]
        # END for
        # Closing raster to free memory
        raster_ds.close()
        # END for
    # END if
    return points_df


# END def

# ══════════════════════════════════════════════════════════════════════════════ #
#                          Pair-network figures                                  #
# ══════════════════════════════════════════════════════════════════════════════ #
# Both drawers consume a *pairs frame* (see geomulticorr.utils._pairs_frame) and
# compute their coordinates through geomulticorr.utils._pairs_geometry, which the
# interactive plotly views share — so the static and interactive figures draw
# provably identical curves.
#
# Performance note: every repeated element is batched into a SINGLE artist
# (one LineCollection for all links, one pcolormesh for the colour ring).  The
# naive per-element version costs ~1 s per redraw at a few hundred pairs; batched
# it is ~20 ms, which is what makes these usable inside an interactive loop.

#: Colours for the forward/backward split, shared with the plotly views.
_DIRECTION_COLORS: dict[str, str] = {"forward": "#1f77b4", "backward": "#ff7f0e"}


def _pairs_color_groups(frame: pd.DataFrame, color_by: str) -> tuple[dict, dict, str]:
    """Resolve *color_by* into per-pair colours, per-date node colours and a legend.

    Returns ``(groups, node_color, legend_title)`` where ``groups`` maps a label to
    a boolean row mask + colour.  ``"dt"`` returns an empty ``groups`` dict — that
    mode is drawn as one continuous-valued LineCollection instead.
    """
    if color_by == "sensor":
        sensors = sorted(set(frame["sensor_i"]) | set(frame["sensor_j"]))
        palette = matplotlib.colormaps["tab10"].resampled(max(len(sensors), 1))
        colors = {s: palette(i) for i, s in enumerate(sensors)}
        groups = {s: (frame["sensor_i"] == s, colors[s]) for s in sensors}
        node_color = {"__by_sensor__": colors}
        return groups, node_color, "Sensor"

    if color_by == "pzone":
        pzones = sorted(frame["pz"].unique())
        palette = matplotlib.colormaps["Set2"].resampled(max(len(pzones), 1))
        colors = {pz: palette(i) for i, pz in enumerate(pzones)}
        return {pz: (frame["pz"] == pz, colors[pz]) for pz in pzones}, {}, "Pzone"

    if color_by == "direction":
        return (
            {
                d: (frame["direction"] == d, c)
                for d, c in _DIRECTION_COLORS.items()
                if (frame["direction"] == d).any()
            },
            {},
            "Direction",
        )

    if color_by == "dt":
        return {}, {}, "Time delta (years)"

    raise ValueError(
        f"Unknown color_by '{color_by}'. Valid options: 'sensor', 'pzone', 'direction', 'dt'."
    )


def _draw_pairs_network_on_ax(
    ax,
    frame: pd.DataFrame,
    *,
    color_by: str = "sensor",
    cmap_dt: str = "plasma_r",
    linewidth: float = 1.5,
    alpha: float = 0.75,
    n_bezier_points: int = 24,
    node_size: float = 60,
    max_xticks: int = 25,
    mirror_direction: bool = True,
    dedupe: bool = False,
) -> dict:
    """Draw a temporal pair network (timeline + Bézier arcs) into *ax*.

    Each acquisition date is a node on a horizontal timeline; each pair is an arc
    whose height grows with the temporal baseline, so short pairs sit low and
    long pairs arch higher.  With *mirror_direction* the plot is two-sided:
    forward pairs arch above the timeline and backward pairs below it, so each
    pair's direction is readable from geometry alone.

    :param ax: Target matplotlib Axes.
    :param frame: A pairs frame (see :mod:`geomulticorr.utils._pairs_frame`).
    :param color_by: ``"sensor"`` | ``"pzone"`` | ``"direction"`` | ``"dt"``.
    :param cmap_dt: Colormap used when ``color_by="dt"``.
    :param linewidth: Arc line width.
    :param alpha: Arc opacity.
    :param n_bezier_points: Samples per arc; raise for print-quality curves.
    :param node_size: Marker size of the date nodes.
    :param max_xticks: Label at most this many dates on the x axis, thinning at a
        regular stride beyond it (every date still gets a node).  Long archives
        otherwise produce an unreadable smear of overlapping labels.
    :param mirror_direction: Draw backward pairs below the axis.  ``False``
        restores the one-sided layout exactly.
    :param dedupe: Drop duplicate unordered couples (``redundancy`` /
        ``forward-backward`` emit each couple twice).  Defaults to ``False`` so
        the arc density matches the number of pairs actually built.
    :returns: ``{"n_pairs", "n_dates", "mappable", "legend_handles", "legend_title"}``.
    :raises ValueError: The pairs frame is empty.
    """
    if dedupe:
        frame = unique_couples(frame)

    dates = unique_dates(frame)
    if len(frame) == 0 or len(dates) == 0:
        raise ValueError("Cannot draw a pair network from an empty pairs frame.")

    x1 = frame["dec_i"].to_numpy()
    x2 = frame["dec_j"].to_numpy()
    backward = (frame["direction"] == "backward").to_numpy()
    height = arc_heights(
        frame["dt_years"].to_numpy(), backward=backward, mirror=mirror_direction
    )
    curves = timeline_arc_polylines(x1, x2, height, n_points=n_bezier_points)

    mappable = None
    legend_handles: list = []
    groups, node_color, legend_title = _pairs_color_groups(frame, color_by)

    if color_by == "dt":
        # One artist, continuous colour — matplotlib can do here what plotly cannot.
        dt_vals = frame["dt_years"].to_numpy()
        norm = mcolors.Normalize(vmin=dt_vals.min(), vmax=dt_vals.max())
        lc = LineCollection(
            curves, cmap=cmap_dt, norm=norm, linewidths=linewidth, alpha=alpha
        )
        lc.set_array(dt_vals)
        ax.add_collection(lc)
        mappable = lc
    else:
        for label, (mask, color) in groups.items():
            sel = curves[mask.to_numpy()]
            if len(sel) == 0:
                continue
            ax.add_collection(
                LineCollection(sel, colors=[color], linewidths=linewidth, alpha=alpha)
            )
            legend_handles.append(mpl_patches.Patch(color=color, label=label))

    # --- timeline and date nodes -------------------------------------------------
    ax.axhline(0, color="black", lw=0.8, zorder=1)
    node_dec = np.array(
        [
            d.year + (d - pd.Timestamp(d.year, 1, 1)) / pd.Timedelta(days=365.25)
            for d in dates
        ]
    )
    if color_by == "sensor" and node_color:
        summary = date_summary(frame)
        sensor_colors = node_color["__by_sensor__"]
        node_c = [sensor_colors.get(s, "grey") for s in summary["sensor"]]
    else:
        node_c = "black"
    ax.scatter(
        node_dec,
        np.zeros_like(node_dec),
        c=node_c,
        s=node_size,
        zorder=3,
        edgecolors="black",
        linewidths=0.5,
    )

    # --- axes formatting ---------------------------------------------------------
    x_pad = (node_dec.max() - node_dec.min()) * 0.03 if len(node_dec) > 1 else 0.1
    ax.set_xlim(node_dec.min() - x_pad, node_dec.max() + x_pad)
    ax.set_ylim(*arc_ylim(height))
    stride = max(1, int(np.ceil(len(node_dec) / max(max_xticks, 1))))
    ax.set_xticks(node_dec[::stride])
    ax.set_xticklabels(
        dates.strftime("%Y-%m-%d")[::stride], rotation=45, ha="right", fontsize=8
    )
    # No y ticks: arc height is a non-linear proxy for Δt (a cubic with both
    # control points at h peaks at 0.75 h), so a numeric axis would misinform.
    ax.set_yticks([])
    ax.set_ylabel("")
    for spine in ("left", "right", "top", "bottom"):
        ax.spines[spine].set_visible(False)

    if mirror_direction:
        if (~backward).any():
            ax.text(
                0.004,
                0.985,
                "▲ above: forward (i → j)",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                color=_DIRECTION_COLORS["forward"],
            )
        if backward.any():
            ax.text(
                0.004,
                0.015,
                "▼ below: backward (j → i)",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=8,
                color=_DIRECTION_COLORS["backward"],
            )

    return {
        "n_pairs": len(frame),
        "n_dates": len(dates),
        "mappable": mappable,
        "legend_handles": legend_handles,
        "legend_title": legend_title,
        "mirrored": bool(mirror_direction and backward.any()),
    }


def plot_pairs_network(
    frame: pd.DataFrame,
    figsize: tuple[float, float] = (14, 5),
    color_by: str = "sensor",
    fig_name: str | None = None,
    ax=None,
    **style,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot image pairs as a temporal network diagram.

    :param frame: A pairs frame (see :mod:`geomulticorr.utils._pairs_frame`).
    :param figsize: Figure size in inches (ignored when *ax* is given).
    :param color_by: ``"sensor"`` | ``"pzone"`` | ``"direction"`` | ``"dt"``.
    :param fig_name: Optional title; a pair/date count title is used when omitted.
    :param ax: Draw into an existing Axes instead of creating a figure.
    :param **style: Forwarded to :func:`_draw_pairs_network_on_ax` (``linewidth``,
        ``alpha``, ``n_bezier_points``, ``node_size``, ``cmap_dt``, ``dedupe``).
    :returns: ``(fig, ax)``.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    info = _draw_pairs_network_on_ax(ax, frame, color_by=color_by, **style)

    n_pairs, n_dates = info["n_pairs"], info["n_dates"]
    ax.set_title(
        fig_name
        or f"Pair network — {n_pairs} pair{'s' if n_pairs != 1 else ''} "
        f"({n_dates} acquisition dates)",
        fontsize=10,
    )

    if info["mappable"] is not None:
        fig.colorbar(
            info["mappable"],
            ax=ax,
            orientation="vertical",
            label=info["legend_title"],
            fraction=0.03,
            pad=0.02,
        )
    elif info["legend_handles"]:
        ax.legend(
            handles=info["legend_handles"],
            title=info["legend_title"],
            loc="upper right",  # the direction notes sit on the left
            fontsize=8,
            title_fontsize=9,
        )

    fig.tight_layout()
    return fig, ax


def _draw_pairs_chord_on_ax(
    ax: plt.Axes,
    frame: pd.DataFrame,
    *,
    cmap: str = "jet",
    n_color_segments: int = 720,
    outer_radius: float = 1.0,
    ring_width: float = 0.045,
    link_radius: float | None = None,
    label_radius: float = 1.02,
    show_year_ticks: bool = True,
    year_tick_length: float = 0.075,
    year_tick_linewidth: float = 1.4,
    year_tick_color: str = "black",
    show_year_labels: bool = True,
    year_label_fontsize: float = 9,
    year_label_color: str = "black",
    link_color: str = "black",
    link_linewidth: float = 0.6,
    link_alpha: float = 0.35,
    link_curvature: float = 0.85,
    border_color: str = "black",
    border_linewidth: float = 1.0,
    show_arrows: bool = False,
    arrow_position: float = 0.5,
    arrow_size: float = 0.05,
    arrow_width: float = 0.005,
    arrow_color: str | None = None,
    arrow_alpha: float | None = None,
    show_date_nodes: bool = False,
    node_size: float = 18,
    xylim: float = 1.30,
    n_bezier_points: int = 24,
    dedupe: bool = True,
) -> dict:
    """Draw a circular chord diagram of the pair network into *ax*.

    Dates are placed on the circle **proportionally to time** (Jan 1 at the top,
    clockwise), so seasonal clustering and gaps in the archive are visible at a
    glance — unlike an equal-angle layout, which hides irregular sampling.  The
    colour ring encodes position within the covered period.

    :param ax: Target matplotlib Axes (should be ``aspect="equal"``).
    :param frame: A pairs frame (see :mod:`geomulticorr.utils._pairs_frame`).
    :param cmap: Colormap of the time ring.
    :param n_color_segments: Ring resolution — drawn as one ``pcolormesh``, so
        raising it costs almost nothing.
    :param outer_radius: Ring geometry: outer radius.
    :param ring_width: Ring geometry: width.
    :param link_radius: Radius of the chord endpoints; defaults to the ring
        mid-radius.
    :param label_radius: Radius of the year labels.
    :param show_year_ticks: Draw the ``|`` marks at Jan 1 of each year.
    :param year_tick_length: Length of the year marks.
    :param year_tick_linewidth: Line width of the year marks.
    :param year_tick_color: Colour of the year marks.
    :param show_year_labels: Draw the year text around the ring.
    :param year_label_fontsize: Font size of the year text.
    :param year_label_color: Colour of the year text.
    :param link_color: Chord colour.
    :param link_linewidth: Chord line width.
    :param link_alpha: Chord opacity.
    :param link_curvature: 0 → chords hug the rim, 1 → antipodal chords pass
        through the centre.
    :param border_color: Colour of the two ring outlines.
    :param border_linewidth: Line width of the two ring outlines.
    :param show_arrows: Draw an arrowhead per chord pointing from the left image
        to the right image of the pair.  Off by default — past roughly 150 chords
        the heads crowd each other.
    :param arrow_position: Where along each chord the head sits, ``0``–``1``.
        Mid-chord by default: chord *endpoints* coincide with the acquisition
        angles, so end-placed heads from many pairs would pile up on a few points.
    :param arrow_size: Arrow length in data units (the ring has radius 1).
    :param arrow_width: Arrow styling: shaft width.
    :param arrow_color: Arrow styling: colour; the colour and opacity default to
        a stronger version of the chord's own.
    :param arrow_alpha: Arrow styling: opacity; see ``arrow_color``.
    :param show_date_nodes: Draw optional markers at each acquisition date.
    :param node_size: Size of the date markers.
    :param xylim: Axis half-extent, leaving room for the labels.
    :param n_bezier_points: Samples per chord.
    :param dedupe: Drop duplicate unordered couples — ``True`` by default because
        overplotting the same chord twice doubles its effective opacity.
    :returns: ``{"n_pairs", "n_dates", "scale", "mappable", "legend_handles",
        "legend_title"}``.
    :raises ValueError: Fewer than two distinct acquisition dates.
    """
    if dedupe:
        frame = unique_couples(frame)

    dates = unique_dates(frame)
    if len(frame) == 0 or len(dates) < 2:
        raise ValueError(
            "A chord diagram needs at least two distinct acquisition dates."
        )

    scale = CircularTimeScale.from_dates(dates)
    inner_radius = outer_radius - ring_width
    if link_radius is None:
        link_radius = inner_radius + ring_width / 2

    ax.set_aspect("equal")
    ax.axis("off")

    # --- colour ring: ONE artist (vs n_color_segments wedges) --------------------
    ring_x, ring_y, ring_frac = color_ring_mesh(
        n_color_segments, outer_radius=outer_radius, ring_width=ring_width
    )
    mesh = ax.pcolormesh(
        ring_x,
        ring_y,
        ring_frac[None, :],
        cmap=cmap,
        shading="flat",
        zorder=0,
        rasterized=True,
    )

    for radius in (outer_radius, inner_radius):
        ax.add_patch(
            Circle(
                (0, 0),
                radius,
                fill=False,
                edgecolor=border_color,
                linewidth=border_linewidth,
                zorder=4,
            )
        )

    # --- chords: ONE artist ------------------------------------------------------
    theta_i = scale.angle(frame["t_i"])
    theta_j = scale.angle(frame["t_j"])
    curves = chord_polylines(
        theta_i,
        theta_j,
        link_radius=link_radius,
        curvature=link_curvature,
        n_points=n_bezier_points,
    )
    ax.add_collection(
        LineCollection(
            curves,
            colors=[link_color],
            linewidths=link_linewidth,
            alpha=link_alpha,
            zorder=1,
        )
    )

    # --- arrowheads: ONE artist (quiver takes per-point directions natively) ----
    if show_arrows:
        tips, tangents = polyline_point_and_tangent(curves, position=arrow_position)
        ax.quiver(
            tips[:, 0],
            tips[:, 1],
            tangents[:, 0],
            tangents[:, 1],
            angles="xy",
            scale_units="xy",
            scale=1.0 / arrow_size,
            width=arrow_width,
            headwidth=4.0,
            headlength=5.0,
            headaxislength=5.0,
            pivot="mid",
            color=arrow_color or link_color,
            alpha=arrow_alpha if arrow_alpha is not None else min(link_alpha * 2, 1.0),
            zorder=2,
        )

    if show_date_nodes:
        node_x, node_y = polar_to_xy(link_radius, scale.angle(dates))
        ax.scatter(
            node_x,
            node_y,
            s=node_size,
            c=scale.fraction(dates),
            cmap=cmap,
            vmin=0,
            vmax=1,
            edgecolors="black",
            linewidths=0.4,
            zorder=5,
        )

    # --- year ticks: ONE artist --------------------------------------------------
    if show_year_ticks:
        ax.add_collection(
            LineCollection(
                year_tick_segments(
                    scale,
                    outer_radius=outer_radius,
                    ring_width=ring_width,
                    tick_length=year_tick_length,
                ),
                colors=[year_tick_color],
                linewidths=year_tick_linewidth,
                capstyle="butt",
                zorder=5,
            )
        )

    if show_year_labels:
        lx, ly, rot, ha = year_label_placement(scale, label_radius=label_radius)
        for x, y, r, a, year in zip(lx, ly, rot, ha, scale.years):
            ax.text(
                x,
                y,
                str(int(year)),
                rotation=r,
                rotation_mode="anchor",
                ha=a,
                va="center",
                fontsize=year_label_fontsize,
                color=year_label_color,
            )

    ax.set_xlim(-xylim, xylim)
    ax.set_ylim(-xylim, xylim)

    return {
        "n_pairs": len(frame),
        "n_dates": len(dates),
        "scale": scale,
        "mappable": mesh,
        "legend_handles": [],
        "legend_title": "Position in period",
    }


def plot_pairs_chord(
    frame: pd.DataFrame,
    figsize: tuple[float, float] = (10, 10),
    fig_name: str | None = None,
    ax=None,
    **style,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot image pairs as a time-proportional chord diagram.

    :param frame: A pairs frame (see :mod:`geomulticorr.utils._pairs_frame`).
    :param figsize: Figure size in inches (ignored when *ax* is given).
    :param fig_name: Optional title; a pair/date count title is used when omitted.
    :param ax: Draw into an existing Axes instead of creating a figure.
    :param **style: Forwarded to :func:`_draw_pairs_chord_on_ax` — see there for the
        full list of geometry and styling parameters.
    :returns: ``(fig, ax)``.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, subplot_kw={"aspect": "equal"})
    else:
        fig = ax.get_figure()

    info = _draw_pairs_chord_on_ax(ax, frame, **style)

    n_pairs, n_dates = info["n_pairs"], info["n_dates"]
    ax.set_title(
        fig_name
        or f"Pair network (chord diagram) — {n_pairs} pair{'s' if n_pairs != 1 else ''} "
        f"({n_dates} acquisition dates)",
        fontsize=11,
        pad=20,
    )

    fig.tight_layout()
    return fig, ax


def _draw_pairs_baseline_on_ax(
    ax,
    frame: pd.DataFrame,
    *,
    color_by: str = "direction",
    marker_size: float = 45,
    alpha: float = 0.75,
    cmap_dt: str = "plasma_r",
    dedupe: bool = False,
) -> dict:
    """Draw temporal baseline vs pair midpoint date into *ax*.

    The publication twin of
    :func:`geomulticorr.utils._pairs_plotly.figure_baseline` — same split into
    forward circles and backward diamonds, same colours.

    :param ax: Target matplotlib Axes.
    :param frame: A pairs frame (see :mod:`geomulticorr.utils._pairs_frame`).
    :param color_by: ``"direction"`` | ``"sensor"`` | ``"pzone"`` | ``"dt"``.
    :param marker_size: Scatter marker area.
    :param alpha: Marker opacity.
    :param cmap_dt: Colormap used when ``color_by="dt"``.
    :param dedupe: Drop duplicate unordered couples before plotting.
    :returns: ``{"n_pairs", "n_dates", "mappable", "legend_handles", "legend_title"}``.
    :raises ValueError: The pairs frame is empty.
    """
    if dedupe:
        frame = unique_couples(frame)
    if len(frame) == 0:
        raise ValueError("Cannot draw a baseline plot from an empty pairs frame.")

    mappable = None
    legend_handles: list = []
    legend_title = color_by.capitalize()

    if color_by == "dt":
        sc = ax.scatter(
            frame["mid_dec"],
            frame["dt_days"],
            c=frame["dt_years"],
            cmap=cmap_dt,
            s=marker_size,
            alpha=alpha,
            edgecolors="black",
            linewidths=0.3,
        )
        mappable = sc
        legend_title = "Time delta (years)"
    elif color_by == "direction":
        # Backward first and larger: a bidirectional couple puts both markers on
        # exactly the same (midpoint, Δt), so the smaller forward circle must land
        # on top or one direction would be invisible.
        for name, marker, scale in (("backward", "D", 1.6), ("forward", "o", 1.0)):
            sub = frame[frame["direction"] == name]
            if len(sub) == 0:
                continue
            ax.scatter(
                sub["mid_dec"],
                sub["dt_days"],
                marker=marker,
                color=_DIRECTION_COLORS[name],
                s=marker_size * scale,
                alpha=alpha,
                edgecolors="black",
                linewidths=0.3,
                label=name,
            )
            legend_handles.append(
                mpl_patches.Patch(color=_DIRECTION_COLORS[name], label=name)
            )
        legend_handles.reverse()
    else:
        groups, _, legend_title = _pairs_color_groups(frame, color_by)
        for label, (mask, color) in groups.items():
            sub = frame.loc[mask]
            if len(sub) == 0:
                continue
            ax.scatter(
                sub["mid_dec"],
                sub["dt_days"],
                color=color,
                s=marker_size,
                alpha=alpha,
                edgecolors="black",
                linewidths=0.3,
                label=label,
            )
            legend_handles.append(mpl_patches.Patch(color=color, label=label))

    ax.set_xlabel("Pair midpoint date (decimal year)")
    ax.set_ylabel("Temporal baseline Δt (days)")
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.set_axisbelow(True)

    return {
        "n_pairs": len(frame),
        "n_dates": len(unique_dates(frame)),
        "mappable": mappable,
        "legend_handles": legend_handles,
        "legend_title": legend_title,
    }


def plot_pairs_baseline(
    frame: pd.DataFrame,
    figsize: tuple[float, float] = (10, 5),
    color_by: str = "direction",
    fig_name: str | None = None,
    ax=None,
    **style,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot temporal baseline against pair midpoint date.

    :param frame: A pairs frame (see :mod:`geomulticorr.utils._pairs_frame`).
    :param figsize: Figure size in inches (ignored when *ax* is given).
    :param color_by: ``"direction"`` | ``"sensor"`` | ``"pzone"`` | ``"dt"``.
    :param fig_name: Optional title; a pair/date count title is used when omitted.
    :param ax: Draw into an existing Axes instead of creating a figure.
    :param **style: Forwarded to :func:`_draw_pairs_baseline_on_ax`.
    :returns: ``(fig, ax)``.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    info = _draw_pairs_baseline_on_ax(ax, frame, color_by=color_by, **style)

    n_pairs, n_dates = info["n_pairs"], info["n_dates"]
    ax.set_title(
        fig_name
        or f"Temporal baselines — {n_pairs} pair{'s' if n_pairs != 1 else ''} "
        f"({n_dates} acquisition dates)",
        fontsize=10,
    )
    if info["mappable"] is not None:
        fig.colorbar(
            info["mappable"],
            ax=ax,
            orientation="vertical",
            label=info["legend_title"],
            fraction=0.03,
            pad=0.02,
        )
    elif info["legend_handles"]:
        ax.legend(
            handles=info["legend_handles"],
            title=info["legend_title"],
            loc="upper left",
            fontsize=8,
            title_fontsize=9,
        )

    fig.tight_layout()
    return fig, ax


def _draw_pairs_dt_hist_on_ax(
    ax,
    frame: pd.DataFrame,
    *,
    nbins: int = 40,
    split_direction: bool = True,
    show_stats: bool = True,
    alpha: float = 0.7,
    dedupe: bool = False,
) -> dict:
    """Draw the distribution of temporal baselines into *ax*.

    The publication twin of
    :func:`geomulticorr.utils._pairs_plotly.figure_dt_hist`.

    :param ax: Target matplotlib Axes.
    :param frame: A pairs frame (see :mod:`geomulticorr.utils._pairs_frame`).
    :param nbins: Number of histogram bins.
    :param split_direction: Overlay forward and backward separately.
    :param show_stats: Draw dashed median and dotted mean guides.
    :param alpha: Bar opacity.
    :param dedupe: Drop duplicate unordered couples before binning.
    :returns: ``{"n_pairs", "n_dates", "mappable", "legend_handles", "legend_title"}``.
    :raises ValueError: The pairs frame is empty.
    """
    if dedupe:
        frame = unique_couples(frame)
    if len(frame) == 0:
        raise ValueError("Cannot draw a Δt histogram from an empty pairs frame.")

    dt = frame["dt_days"].to_numpy()
    bins = np.histogram_bin_edges(dt, bins=nbins)
    legend_handles: list = []

    present = (
        [name for name in ("forward", "backward") if (frame["direction"] == name).any()]
        if split_direction
        else []
    )

    if len(present) > 1:
        # Grouped, not overlaid: matplotlib draws successive hist() calls opaquely
        # over each other, and for bidirectional strategies the two distributions
        # are identical by construction — so an overlay would hide one entirely.
        ax.hist(
            [dt[(frame["direction"] == name).to_numpy()] for name in present],
            bins=bins,
            color=[_DIRECTION_COLORS[n] for n in present],
            alpha=alpha,
            label=present,
        )
        legend_handles = [
            mpl_patches.Patch(color=_DIRECTION_COLORS[n], label=n) for n in present
        ]
    elif present:
        ax.hist(
            dt,
            bins=bins,
            color=_DIRECTION_COLORS[present[0]],
            alpha=alpha,
            label=present[0],
        )
        legend_handles = [
            mpl_patches.Patch(color=_DIRECTION_COLORS[present[0]], label=present[0])
        ]
    else:
        ax.hist(dt, bins=bins, color="grey", alpha=alpha, label="all pairs")

    if show_stats:
        stats = ((np.median(dt), "median", "--", 0.99), (dt.mean(), "mean", ":", 0.91))
        for value, label, ls, y in stats:
            ax.axvline(value, color="black", lw=1.2, linestyle=ls)
            ax.annotate(
                f"{label} {value:.0f} d",
                xy=(value, y),
                xycoords=("data", "axes fraction"),
                xytext=(3, 0),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=8,
            )

    ax.set_xlabel("Temporal baseline Δt (days)")
    ax.set_ylabel("Number of pairs")
    ax.grid(True, alpha=0.25, linestyle=":", axis="y")
    ax.set_axisbelow(True)

    return {
        "n_pairs": len(frame),
        "n_dates": len(unique_dates(frame)),
        "mappable": None,
        "legend_handles": legend_handles,
        "legend_title": "Direction",
    }


def plot_pairs_dt_hist(
    frame: pd.DataFrame,
    figsize: tuple[float, float] = (8, 5),
    fig_name: str | None = None,
    ax=None,
    **style,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot the distribution of temporal baselines.

    :param frame: A pairs frame (see :mod:`geomulticorr.utils._pairs_frame`).
    :param figsize: Figure size in inches (ignored when *ax* is given).
    :param fig_name: Optional title; a pair/date count title is used when omitted.
    :param ax: Draw into an existing Axes instead of creating a figure.
    :param **style: Forwarded to :func:`_draw_pairs_dt_hist_on_ax` (``nbins``,
        ``split_direction``, ``show_stats``, ``alpha``, ``dedupe``).
    :returns: ``(fig, ax)``.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    info = _draw_pairs_dt_hist_on_ax(ax, frame, **style)

    n_pairs, n_dates = info["n_pairs"], info["n_dates"]
    ax.set_title(
        fig_name
        or f"Temporal baseline distribution — {n_pairs} pair{'s' if n_pairs != 1 else ''} "
        f"({n_dates} acquisition dates)",
        fontsize=10,
    )
    if info["legend_handles"]:
        ax.legend(
            handles=info["legend_handles"],
            title=info["legend_title"],
            loc="upper right",
            fontsize=8,
            title_fontsize=9,
        )

    fig.tight_layout()
    return fig, ax


#: View key → publication-quality matplotlib builder.  Mirrors
#: :data:`geomulticorr.utils._pairs_plotly.VIEW_BUILDERS` key for key, so a
#: caller can render the same view through either backend.
PAIRS_MPL_BUILDERS: dict = {
    "baseline": plot_pairs_baseline,
    "chord": plot_pairs_chord,
    "network": plot_pairs_network,
    "dt_hist": plot_pairs_dt_hist,
}


# ─────────────────────────────────────────────────────────────────────────────
# TIO inversion weights — the matplotlib twin of _weights_plotly.figure_weights
# ─────────────────────────────────────────────────────────────────────────────


def _draw_inversion_weights_on_ax(
    ax,
    frame: pd.DataFrame,
    directions: str | tuple[str, ...] = ("EW", "NS"),
    alpha: float = 0.75,
    markersize: float = 28.0,
    **_ignored,
) -> dict:
    """Scatter weight-vs-Δt for the requested directions.  Returns an info dict.

    Colours and markers come from
    :mod:`geomulticorr.utils._weights_frame`, which the plotly view reads too, so
    a saved PNG cannot style its series differently from the figure it twins.
    """
    from geomulticorr.utils._weights_frame import (
        WEIGHT_DIRECTION_COLORS,
        WEIGHT_DIRECTION_MARKERS,
        sensor_colors,
    )

    if isinstance(directions, str):
        wanted = ("EW", "NS") if directions == "both" else (directions,)
    else:
        wanted = tuple(directions)

    # Same grouping rule as the plotly twin: one artist per direction, or one
    # per (direction, sensor) when the frame mixes sensors — still batched.
    sensors = (
        frame["sensor"].fillna("").astype(str).to_numpy()
        if "sensor" in frame.columns
        else np.array([""] * len(frame))
    )
    groups = sorted(set(sensors.tolist()))
    by_sensor = len(groups) > 1
    palette = sensor_colors(groups) if by_sensor else {}

    dts = frame["dt_days"].to_numpy()
    handles = []
    for direction, column in (("EW", "w_ew"), ("NS", "w_ns")):
        if direction not in wanted:
            continue
        _, marker = WEIGHT_DIRECTION_MARKERS[direction]
        for group in (groups if by_sensor else [None]):
            sel = slice(None) if group is None else (sensors == group)
            handles.append(
                ax.scatter(
                    dts[sel],
                    frame[column].to_numpy()[sel],
                    s=markersize,
                    marker=marker,
                    alpha=alpha,
                    color=(
                        WEIGHT_DIRECTION_COLORS[direction]
                        if group is None
                        else palette[group]
                    ),
                    edgecolors="none",
                    label=(
                        direction if group is None else f"{direction} · {group or '?'}"
                    ),
                )
            )

    ax.set_xlabel("Temporal baseline Δt (days)")
    ax.set_ylabel("weight")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.set_axisbelow(True)

    return {
        "n_pairs": len(frame),
        "directions": wanted,
        "legend_handles": handles,
        "legend_title": "Map direction" + (" · sensor" if by_sensor else ""),
    }


def plot_inversion_weights(
    frame: pd.DataFrame,
    figsize: tuple[float, float] = (9, 5),
    fig_name: str | None = None,
    ax=None,
    **style,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot TIO pair weights against temporal baseline.

    The static twin of
    :func:`geomulticorr.utils._weights_plotly.figure_weights`, so
    :func:`~geomulticorr.utils._weights_export.save_weights_figure` can write a
    ``.png``/``.pdf``/``.svg`` without ``kaleido``.

    Named ``plot_inversion_weights`` rather than ``plot_weights`` because
    :meth:`~geomulticorr.inversion.tio_inversion.TIOInversion.plot_weights`
    already exists and is a different figure (one series per weighting *mode*).

    :param frame: A weights frame (see :mod:`geomulticorr.utils._weights_frame`).
    :param figsize: Figure size in inches (ignored when *ax* is given).
    :param fig_name: Optional title; a pair-count title is used when omitted.
    :param ax: Draw into an existing Axes instead of creating a figure.
    :param **style: Forwarded to :func:`_draw_inversion_weights_on_ax`
        (``directions``, ``alpha``, ``markersize``).
    :returns: ``(fig, ax)``.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    info = _draw_inversion_weights_on_ax(ax, frame, **style)

    n_pairs = info["n_pairs"]
    ax.set_title(
        fig_name or f"TIO pair weights — {n_pairs} pair{'s' if n_pairs != 1 else ''}",
        fontsize=10,
    )
    if info["legend_handles"]:
        ax.legend(
            handles=info["legend_handles"],
            title=info["legend_title"],
            loc="best",
            fontsize=8,
            title_fontsize=9,
        )

    fig.tight_layout()
    return fig, ax


# ─────────────────────────────────────────────────────────────────────────────
# Cumulative displacement time series at points — one line per inversion
# ─────────────────────────────────────────────────────────────────────────────

#: Default series colours, by label position (a label may override via ``colors=``).
_SERIES_PALETTE: tuple[str, ...] = (
    "#000000",
    "#d62728",
    "#1f77b4",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#8c564b",
)

_COMPONENT_LABELS: dict[str, str] = {
    "EW": "EW displacement (m)",
    "NS": "NS displacement (m)",
    "magn": "Magnitude (m)",
}


def _draw_cumulative_series_on_ax(
    ax,
    frames: dict,
    *,
    point_id,
    component: str,
    stat: str = "mean",
    band: str | None = "std",
    colors: dict | None = None,
    markersize: float = 4.0,
    alpha_band: float = 0.2,
) -> dict:
    """One line (+ optional band) per label for *point_id* / *component*. Returns an info dict.

    *frames* maps a label (``"SPOT"``, ``"PlanetScope"``, ``"Fused"``) to a
    **long** ``InversionExtractor.extract()`` frame. Each label draws exactly
    one ``plot`` and at most one ``fill_between``; a frame that lacks the
    component or the point contributes nothing and is listed in ``missing``.
    """
    colors = colors or {}
    handles, missing = [], []
    for i, (label, frame) in enumerate(frames.items()):
        if frame is None or len(frame) == 0 or "component" not in frame.columns:
            missing.append(label)
            continue
        sub = frame[(frame["component"] == component) & (frame["point_id"] == point_id)]
        if sub.empty or stat not in sub.columns:
            missing.append(label)
            continue
        sub = sub.sort_values("date")
        t = pd.to_datetime(sub["date"])
        y = sub[stat].to_numpy(dtype="float64")
        color = colors.get(label, _SERIES_PALETTE[i % len(_SERIES_PALETTE)])
        (line,) = ax.plot(
            t, y, "-o", color=color, markersize=markersize, linewidth=1.5, label=label
        )
        handles.append(line)
        if band and band in sub.columns:
            s = sub[band].to_numpy(dtype="float64")
            if np.isfinite(s).any():
                ax.fill_between(
                    t, y - s, y + s, color=color, alpha=alpha_band, linewidth=0
                )
    ax.axhline(0.0, color="#888", linewidth=0.8, linestyle="--")
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.set_axisbelow(True)
    return {"legend_handles": handles, "missing": missing}


def plot_cumulative_time_series(
    frames: dict,
    *,
    components=("EW", "NS", "magn"),
    point_ids=None,
    stat: str = "mean",
    band: str | None = "std",
    colors: dict | None = None,
    figsize: tuple[float, float] | None = None,
    fig_name: str | None = None,
    ax=None,
    sharex: bool = True,
    markersize: float = 4.0,
    alpha_band: float = 0.2,
):
    """Cumulative displacement through time at sample points, one line per inversion.

    A grid of panels — rows are *components*, columns are *point_ids* — with
    one line per entry of *frames* in every panel, so a SPOT-only run, a
    PlanetScope-only run and their fusion can be read against each other at
    the same points. The band is ``stat ± band`` (by default the mean ± the
    standard deviation within the extraction buffer).

    :param frames: ``{label: frame}`` where each frame is the **long** output of
        :meth:`~geomulticorr.stats.inversion_extractor.InversionExtractor.extract`
        (columns ``point_id, date, component, mean, median, min, max, std,
        count``). Labels become the legend entries.
    :param components: Rows of the grid, in order; a frame lacking one leaves
        that panel annotated rather than raising.
    :param point_ids: Columns of the grid; default the sorted union over frames.
    :param stat: Column drawn as the line (``"mean"`` or ``"median"``).
    :param band: Column drawn as the half-width of the band; ``None`` for none.
    :param colors: ``{label: colour}`` overrides.
    :param figsize: Figure size; default scales with the grid.
    :param fig_name: Optional super-title. Nothing is saved — the caller decides.
    :param ax: A ``(n_components, n_points)`` array of Axes to draw into;
        ``None`` creates the figure.
    :param sharex: Share the time axis down each column.
    :param markersize: Marker size of the line points.
    :param alpha_band: Opacity of the band.
    :returns: The :class:`matplotlib.figure.Figure`.
    :raises ValueError: ``frames`` is empty, no ``point_id`` is found in any
        frame, or ``ax`` does not have the shape ``(n_components, n_points)``.
    """
    if not frames:
        raise ValueError("frames is empty — pass {label: extract() frame}")
    components = list(components)
    if point_ids is None:
        ids = set()
        for frame in frames.values():
            if frame is not None and len(frame) and "point_id" in frame.columns:
                ids.update(frame["point_id"].unique().tolist())
        point_ids = sorted(ids, key=lambda v: (str(type(v)), v))
    point_ids = list(point_ids)
    if not point_ids:
        raise ValueError("no point_id found in any frame")

    n_rows, n_cols = len(components), len(point_ids)
    if ax is None:
        if figsize is None:
            figsize = (max(4.0, 3.2 * n_cols), max(3.0, 2.6 * n_rows))
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=figsize,
            squeeze=False,
            sharex="col" if sharex else False,
            sharey="row",
        )
    else:
        axes = np.asarray(ax)
        if axes.shape != (n_rows, n_cols):
            raise ValueError(
                f"ax must be a ({n_rows}, {n_cols}) array of Axes, got {axes.shape}"
            )
        fig = axes[0, 0].get_figure()

    legend_handles = None
    for r, comp in enumerate(components):
        for c, pid in enumerate(point_ids):
            a = axes[r, c]
            info = _draw_cumulative_series_on_ax(
                a,
                frames,
                point_id=pid,
                component=comp,
                stat=stat,
                band=band,
                colors=colors,
                markersize=markersize,
                alpha_band=alpha_band,
            )
            if info["missing"]:
                a.annotate(
                    "n/a: " + ", ".join(map(str, info["missing"])),
                    xy=(0.02, 0.95),
                    xycoords="axes fraction",
                    fontsize=7,
                    color="#999",
                    va="top",
                )
            if r == 0:
                a.set_title(f"Point {pid}", fontsize=10, fontweight="bold")
            if c == 0:
                a.set_ylabel(_COMPONENT_LABELS.get(comp, comp))
            if r == n_rows - 1:
                a.tick_params(axis="x", labelrotation=45, labelsize=8)
            if legend_handles is None and info["legend_handles"]:
                legend_handles = info["legend_handles"]

    if legend_handles:
        axes[0, 0].legend(handles=legend_handles, loc="best", fontsize=8)
    if fig_name:
        fig.suptitle(fig_name)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Correlation parameters — the matplotlib twins of _corrparams_plotly
# ─────────────────────────────────────────────────────────────────────────────


def _draw_correlation_design_map_on_ax(
    ax,
    frame: pd.DataFrame,
    k: float = 3.0,
    c_px: float = 0.15,
    coreg_px: float = 2.0,
    margin_px: float = 2.0,
    tau_days: float | None = None,
    color_by: str = "group",
    markersize: float = 42.0,
    **_ignored,
) -> dict:
    """Draw the Δt-versus-velocity feasibility band and the pairs on it.

    Colours come from :mod:`geomulticorr.utils._corrparams_plotly`, which the
    interactive view reads too, so a saved PNG cannot style its boundaries
    differently from the figure it twins.
    """
    import numpy as np

    from geomulticorr.correlation.corr_params import feasibility_bounds
    from geomulticorr.utils._corrparams_plotly import (
        DESIGN_COLORS,
        GROUP_PALETTE,
        _dt_grid,
        _explicit_search_px,
    )

    grid = _dt_grid(frame)
    handles = []
    if grid.size:
        resolution = float(
            np.nanmedian(frame["resolution_m"].to_numpy(dtype="float64"))
        )
        # None when every pair is on ASP's automatic range: there is then no
        # search reach, and a line from a fabricated default would describe a
        # constraint that does not exist.
        search = _explicit_search_px(frame)
        bounds = feasibility_bounds(
            grid,
            resolution,
            c_px,
            search if search is not None else 0.0,
            k=k,
            coreg_px=coreg_px,
            margin_px=margin_px,
        )
        if search is not None:
            ax.fill_between(
                grid,
                bounds["v_min"],
                bounds["v_max"],
                color="#27ae60",
                alpha=0.10,
                label="measurable",
            )
        handles.append(
            ax.plot(
                grid,
                bounds["v_min"],
                color=DESIGN_COLORS["floor"],
                lw=2,
                label=f"detection floor (k={k:g})",
            )[0]
        )
        if search is not None:
            handles.append(
                ax.plot(
                    grid,
                    bounds["v_max"],
                    color=DESIGN_COLORS["ceiling"],
                    lw=2,
                    ls="--",
                    label=f"search reach (S={search:.0f} px)",
                )[0]
            )
        else:
            handles.append(
                ax.plot(
                    [],
                    [],
                    color=DESIGN_COLORS["limit"],
                    lw=2,
                    ls="--",
                    label="search reach: ASP auto",
                )[0]
            )

    if tau_days:
        ax.axvline(float(tau_days), color=DESIGN_COLORS["limit"], lw=1.5, ls=":")

    column = {"group": "group", "sensor": "sensor_i"}.get(color_by)
    keys = [""] if column is None else sorted(frame[column].astype(str).unique())
    n_below = 0
    for key in keys:
        sub = frame if column is None else frame[frame[column].astype(str) == key]
        if len(sub) == 0:
            continue
        below = sub["snr"].to_numpy(dtype="float64") < float(k)
        color = (
            GROUP_PALETTE[keys.index(key) % len(GROUP_PALETTE)]
            if column is not None
            else DESIGN_COLORS["pairs"]
        )
        # Two scatters rather than one per pair: the below-floor pairs need a
        # different marker, and that is the only split worth making.  Only the
        # circles carry the group label -- labelling both would list every group
        # twice in the legend.
        for mask, marker, label in (
            (~below, "o", key or "pairs"),
            (below, "X", None),
        ):
            if not mask.any():
                continue
            handles.append(
                ax.scatter(
                    sub["dt_days"].to_numpy()[mask],
                    sub["velocity_m_yr"].to_numpy()[mask],
                    s=markersize,
                    marker=marker,
                    color=color,
                    edgecolors="white",
                    linewidths=0.6,
                    label=label,
                )
            )
        n_below += int(below.sum())

    # One proxy entry explains every X on the plot, whatever its group colour.
    if n_below:
        ax.scatter(
            [],
            [],
            s=markersize,
            marker="X",
            color=DESIGN_COLORS["limit"],
            label=f"below floor ({n_below})",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Temporal baseline Δt (days)")
    ax.set_ylabel("Surface velocity v (m/yr)")
    ax.grid(True, alpha=0.25, linestyle=":", which="both")
    ax.set_axisbelow(True)

    return {
        "n_pairs": len(frame),
        "legend_handles": handles,
        "n_below": n_below,
        "n_groups": len(keys),
        "legend_title": "Design map",
    }


def plot_correlation_design_map(
    frame: pd.DataFrame,
    figsize: tuple[float, float] = (9, 5.5),
    fig_name: str | None = None,
    ax=None,
    **style,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot the correlation design map: Δt versus velocity, with the band.

    The static twin of
    :func:`geomulticorr.utils._corrparams_plotly.figure_design_map`, so
    :func:`~geomulticorr.utils._corrparams_export.save_corrparams_figure` can
    write a ``.png``/``.pdf``/``.svg`` without ``kaleido``.

    :param frame: A correlation-parameters frame.
    :param figsize: Figure size in inches (ignored when *ax* is given).
    :param fig_name: Optional title.
    :param ax: Draw into an existing Axes instead of creating a figure.
    :param **style: Forwarded to :func:`_draw_correlation_design_map_on_ax`.
    :returns: ``(fig, ax)``.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    info = _draw_correlation_design_map_on_ax(ax, frame, **style)
    n = info["n_pairs"]
    ax.set_title(
        fig_name or f"Correlation design map — {n} pair{'s' if n != 1 else ''}",
        fontsize=10,
    )
    handles, _labels = ax.get_legend_handles_labels()
    if handles:
        # A ten-group archive would otherwise bury the plot under its own key.
        many = info.get("n_groups", 0) > 5
        ax.legend(
            loc="best",
            fontsize=7 if many else 8,
            ncol=2 if many else 1,
            framealpha=0.85,
        )
    fig.tight_layout()
    return fig, ax


def _draw_correlation_kernel_search_on_ax(
    ax,
    frame: pd.DataFrame,
    strain_rate_per_yr: float | None = None,
    markersize: float = 38.0,
    **_ignored,
) -> dict:
    """Scatter derived kernel and search against baseline, with both bounds."""
    from geomulticorr.correlation.corr_params import (
        TEXTURE_FLOOR_PX,
        strain_kernel_limit_px,
    )
    from geomulticorr.utils._corrparams_plotly import (
        DESIGN_COLORS,
        GROUP_PALETTE,
        _dt_grid,
    )

    dts = frame["dt_days"].to_numpy()
    ax.scatter(
        dts,
        frame["kernel_px"].to_numpy(),
        s=markersize,
        marker="o",
        color=GROUP_PALETTE[0],
        edgecolors="none",
        label="kernel (px)",
    )
    ax.scatter(
        dts,
        frame["search_px"].to_numpy(),
        s=markersize,
        marker="D",
        color=GROUP_PALETTE[1],
        edgecolors="none",
        label="search half-width (px)",
    )

    ax.axhline(
        TEXTURE_FLOOR_PX,
        color=DESIGN_COLORS["limit"],
        lw=1.5,
        ls=":",
        label=f"texture floor ({TEXTURE_FLOOR_PX} px)",
    )

    if strain_rate_per_yr:
        grid = _dt_grid(frame)
        if grid.size:
            limit = [strain_kernel_limit_px(strain_rate_per_yr, d) for d in grid]
            ax.plot(
                grid,
                limit,
                color=DESIGN_COLORS["floor"],
                lw=2,
                ls="--",
                label="strain ceiling",
            )

    ax.set_xscale("log")
    # Log y, because the strain ceiling reaches hundreds of pixels at short
    # baselines while the derived kernels sit between 7 and ~40 -- on a linear
    # axis the ceiling flattens all the actual data into a sliver at the bottom.
    ax.set_yscale("log")
    ax.set_xlabel("Temporal baseline Δt (days)")
    ax.set_ylabel("pixels")
    ax.grid(True, alpha=0.25, linestyle=":", which="both")
    ax.set_axisbelow(True)
    return {"n_pairs": len(frame)}


def plot_correlation_kernel_search(
    frame: pd.DataFrame,
    figsize: tuple[float, float] = (9, 5),
    fig_name: str | None = None,
    ax=None,
    **style,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot derived kernel and search half-width against temporal baseline.

    :param frame: A correlation-parameters frame.
    :param figsize: Figure size in inches (ignored when *ax* is given).
    :param fig_name: Optional title.
    :param ax: Draw into an existing Axes instead of creating a figure.
    :param **style: Forwarded to :func:`_draw_correlation_kernel_search_on_ax`.
    :returns: ``(fig, ax)``.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    _draw_correlation_kernel_search_on_ax(ax, frame, **style)
    ax.set_title(fig_name or "Kernel and search versus baseline", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig, ax


def _draw_correlation_snr_on_ax(
    ax, frame: pd.DataFrame, k: float = 3.0, markersize: float = 42.0, **_ignored
) -> dict:
    """Scatter SNR against baseline, splitting pairs at the ``k`` threshold."""
    import numpy as np

    from geomulticorr.utils._corrparams_plotly import DESIGN_COLORS

    snr_values = frame["snr"].to_numpy(dtype="float64")
    dts = frame["dt_days"].to_numpy()
    below = snr_values < float(k)

    for mask, marker, color, label in (
        (~below, "o", DESIGN_COLORS["pairs"], "measurable"),
        (below, "X", DESIGN_COLORS["flagged"], "below floor"),
    ):
        if mask.any():
            ax.scatter(
                dts[mask],
                snr_values[mask],
                s=markersize,
                marker=marker,
                color=color,
                edgecolors="none",
                label=label,
            )

    ax.axhline(float(k), color=DESIGN_COLORS["floor"], lw=2, label=f"threshold k={k:g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Temporal baseline Δt (days)")
    ax.set_ylabel("SNR = v·Δt / σ_D")
    ax.grid(True, alpha=0.25, linestyle=":", which="both")
    ax.set_axisbelow(True)
    return {"n_pairs": len(frame), "n_below": int(below.sum())}


def plot_correlation_snr(
    frame: pd.DataFrame,
    figsize: tuple[float, float] = (9, 5),
    fig_name: str | None = None,
    ax=None,
    **style,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot detectability: SNR against baseline, with the ``k`` threshold.

    :param frame: A correlation-parameters frame.
    :param figsize: Figure size in inches (ignored when *ax* is given).
    :param fig_name: Optional title.
    :param ax: Draw into an existing Axes instead of creating a figure.
    :param **style: Forwarded to :func:`_draw_correlation_snr_on_ax`.
    :returns: ``(fig, ax)``.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    info = _draw_correlation_snr_on_ax(ax, frame, **style)
    suffix = f" — {info['n_below']} below the floor" if info["n_below"] else ""
    ax.set_title(fig_name or f"Detectability{suffix}", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig, ax


def _pretty_group(frame: pd.DataFrame, group: str) -> str:
    """``"planetscope|dt30-90d"`` -> ``"planetscope\n30-90 d"`` for an axis label."""
    from geomulticorr.correlation.corr_params import format_dt_span

    sub = frame[frame["group"] == group]
    sensor = str(group).split("|")[0]
    if len(sub) == 0:
        return str(group)
    return f"{sensor}\n{format_dt_span(sub['dt_days'].min(), sub['dt_days'].max())}"


def _draw_correlation_cost_on_ax(ax, frame: pd.DataFrame, **_ignored) -> dict:
    """Bar the summed relative cost per parameter group."""
    from geomulticorr.utils._corrparams_plotly import GROUP_PALETTE

    grouped = frame.groupby("group", sort=True)
    groups = list(grouped.groups.keys())
    totals = grouped["cost_index"].sum().to_numpy()

    ax.bar(
        range(len(groups)),
        totals,
        color=[GROUP_PALETTE[i % len(GROUP_PALETTE)] for i in range(len(groups))],
    )
    ax.set_xticks(range(len(groups)))
    # Readable spans on the axis; the group KEY stays the canonical days form,
    # because it is also a plan-JSON name and a filename fragment.
    ax.set_xticklabels(
        [_pretty_group(frame, g) for g in groups], rotation=30, ha="right", fontsize=8
    )
    ax.set_xlabel("parameter group")
    ax.set_ylabel("relative cost (1.0 = ASP defaults)")
    ax.grid(True, alpha=0.25, linestyle=":", axis="y")
    ax.set_axisbelow(True)
    return {"n_pairs": len(frame), "total": float(totals.sum()) if len(totals) else 0.0}


def plot_correlation_cost(
    frame: pd.DataFrame,
    figsize: tuple[float, float] = (9, 5),
    fig_name: str | None = None,
    ax=None,
    **style,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot summed relative correlation cost per parameter group.

    :param frame: A correlation-parameters frame.
    :param figsize: Figure size in inches (ignored when *ax* is given).
    :param fig_name: Optional title.
    :param ax: Draw into an existing Axes instead of creating a figure.
    :param **style: Forwarded to :func:`_draw_correlation_cost_on_ax`.
    :returns: ``(fig, ax)``.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    info = _draw_correlation_cost_on_ax(ax, frame, **style)
    ax.set_title(
        fig_name or f"Correlation cost — {info['total']:.0f}× total", fontsize=10
    )
    fig.tight_layout()
    return fig, ax


#: Static counterparts of
#: :data:`geomulticorr.utils._corrparams_plotly.VIEW_BUILDERS`, keyed identically
#: so a caller can render the same view through either backend.
CORRPARAMS_MPL_BUILDERS: dict = {
    "design_map": plot_correlation_design_map,
    "kernel_search": plot_correlation_kernel_search,
    "snr": plot_correlation_snr,
    "cost": plot_correlation_cost,
}


# --------------------------------------------------------------------------- #
# Image similarity — dataset overview figures (written by
# Session.compute_thumbs_similarity)
# --------------------------------------------------------------------------- #
#: Indices drawn by :func:`plot_similarity_matrices`, with their colormaps
#: (reversed when lower is better, so "good" is always the bright end).
SIMILARITY_MATRIX_METRICS: dict[str, str] = {
    "score": "viridis",
    "trial_valid_frac": "viridis",
    "trial_sigma_px": "magma_r",
    "coh_mean": "viridis",
}


def _family_colours(sensors) -> dict[str, str]:
    from geomulticorr.similarity.selection import sensor_family

    fams = sorted({sensor_family(s) for s in sensors})
    # The palette's own colours in order: resampling tab10 to n would take
    # evenly spaced ones, and with two families that gives blue and cyan.
    palette = matplotlib.colormaps["tab10"].colors
    return {f: mcolors.to_hex(palette[i % len(palette)]) for i, f in enumerate(fams)}


def _draw_similarity_matrix_on_ax(ax, frame, metric, cmap, colours, selected=None):
    """One thumb × thumb heatmap of *metric*; selected couples get red squares.

    Thumbs are date-sorted and tick labels coloured by sensor family (from
    *colours*). Both triangles of a selected couple are outlined, as in the
    explorer's plotly matrix. Returns ``{"n_thumbs", "n_selected"}``.
    """
    from geomulticorr.similarity.selection import (
        sensor_family,
        similarity_matrix,
        thumb_order,
        thumb_sensors,
    )

    order = thumb_order(frame)
    sensors = thumb_sensors(frame)
    labels = [k.split("_", 1)[1] if "_" in k else k for k in order]
    fs = max(4, min(8, int(220 / max(len(order), 1))))
    m = similarity_matrix(frame, metric, order)
    im = ax.imshow(m.to_numpy(), cmap=cmap, interpolation="nearest")
    ax.set_xticks(range(len(order)), labels, rotation=90, fontsize=fs)
    ax.set_yticks(range(len(order)), labels, fontsize=fs)
    for lab, key in zip(ax.get_xticklabels(), order):
        lab.set_color(colours[sensor_family(sensors[key])])
    for lab, key in zip(ax.get_yticklabels(), order):
        lab.set_color(colours[sensor_family(sensors[key])])
    ax.set_title(metric, fontsize=10)
    ax.get_figure().colorbar(im, ax=ax, shrink=0.75)
    n_selected = 0
    if selected is not None and len(selected):
        pos = {k: i for i, k in enumerate(order)}
        xs, ys = [], []
        for a, b in zip(selected["left_key"], selected["right_key"]):
            if a in pos and b in pos:
                xs += [pos[b], pos[a]]
                ys += [pos[a], pos[b]]
                n_selected += 1
        # one artist for every outline (batching rule of the pair figures)
        ax.scatter(
            xs,
            ys,
            marker="s",
            s=max(12, min(120, 4000 / max(len(order), 1) ** 1.2)),
            facecolors="none",
            edgecolors="red",
            linewidths=1.2,
            label="selected",
        )
    return {"n_thumbs": len(order), "n_selected": n_selected}


def _draw_similarity_image_on_ax(
    ax: plt.Axes,
    image: np.ndarray,
    measured: np.ndarray,
    moving: np.ndarray | None,
    title: str,
) -> dict:
    """One image, stretched over the 2-98 % range of its measured pixels.

    :param ax: Target matplotlib Axes.
    :param image: 2-D array, NaN where there is no data.
    :param measured: Boolean array: the pixels the indices are computed on.
    :param moving: Boolean array to outline (the excluded areas), or None.
    :param title: Panel title.
    :returns: ``{"vlim"}``: the stretch, ``None`` without any measured pixel.
    """
    vlim = None
    if measured.any():
        vlim = tuple(float(v) for v in np.percentile(image[measured], (2, 98)))
    ax.imshow(
        image, cmap="gray", interpolation="nearest",
        vmin=vlim[0] if vlim else None, vmax=vlim[1] if vlim else None,
    )  # fmt: skip
    if moving is not None and moving.any() and not moving.all():
        ax.contour(moving, levels=[0.5], colors="tab:orange", linewidths=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    return {"vlim": vlim}


def _draw_similarity_scatter_on_ax(
    ax: plt.Axes, x: np.ndarray, y: np.ndarray, gridsize: int, cmap: str
) -> dict:
    """Density of the right against the left pixel values, with the 1:1 lines.

    :param ax: Target matplotlib Axes.
    :param x: Left values (1-D).
    :param y: Right values (1-D), aligned with *x*.
    :param gridsize: Hexbin grid size.
    :param cmap: Hexbin colormap.
    :returns: ``{"gain", "offset"}`` of the 1:1 line (NaN when it is undefined).
    """
    out = {"gain": np.nan, "offset": np.nan}
    if x.size == 0:
        ax.text(0.5, 0.5, "no common pixel", ha="center", transform=ax.transAxes)
        return out
    # The view leaves the 0.5 % extremes out (a few snow or shadow pixels would
    # squeeze the cloud); the indices keep them.
    (x0, x1), (y0, y1) = (np.percentile(v, (0.5, 99.5)) for v in (x, y))
    x0, x1 = (x0, x1) if x1 > x0 else (x0 - 0.5, x0 + 0.5)
    y0, y1 = (y0, y1) if y1 > y0 else (y0 - 0.5, y0 + 0.5)
    seen = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    if seen.any():
        hb = ax.hexbin(
            x[seen], y[seen], gridsize=gridsize, extent=(x0, x1, y0, y1),
            cmap=cmap, mincnt=1, bins="log", linewidths=0,
        )  # fmt: skip
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.1)
        ax.figure.colorbar(hb, cax=cax, label="pixel count")
    ends = np.array([x0, x1])
    if x.std() > 0 and y.std() > 0:
        gain = float(y.std() / x.std())
        offset = float(y.mean() - gain * x.mean())
        out = {"gain": gain, "offset": offset}
        ax.plot(ends, gain * ends + offset, color="tab:red", lw=1.3,
                label="1:1 after gain and offset")  # fmt: skip
    if max(x0, y0) < min(x1, y1):  # same units: the raw 1:1 line is in the view
        ax.plot(ends, ends, color="tab:orange", lw=1.3, ls="--", label="1:1 (raw values)")  # fmt: skip
    ax.set(xlim=(x0, x1), ylim=(y0, y1))
    ax.set_box_aspect(1)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc="lower right")
    return out


def plot_similarity_pair(
    left: np.ndarray,
    right: np.ndarray,
    mask: np.ndarray | None = None,
    report: Mapping[str, Any] | None = None,
    labels: tuple[str, str] = ("left image", "right image"),
    fig_name: str | None = None,
    sample: int | None = 200_000,
    gridsize: int = 60,
    cmap: str = "viridis",
    preview_px: int | None = PLOT_PREVIEW_PX,
    figsize: tuple[float, float] = (16, 5.6),
) -> plt.Figure:
    """Control figure of one couple: both images and their pixel values compared.

    Left and centre: the images, each stretched over the 2-98 % range of its
    measured pixels, the areas left out by *mask* outlined in orange. Right: the
    density of the right against the left values, on the measured pixels.

    Both images are drawn as they are measured: raw values, no histogram
    matching. Two sensors rarely share their units, so the solid line is the 1:1
    line once the gain and the offset between the images are removed (Pearson r
    ignores both); the raw 1:1 line is added when it falls inside the view.

    :param left: Left image, 2-D, NaN where there is no data.
    :param right: Right image, on the same grid.
    :param mask: Boolean *keep* mask (stable ground); ``None`` keeps every pixel.
    :param report: Indices already measured (a row of
        ``Session.compute_thumbs_similarity``, or the dict of
        :func:`~geomulticorr.similarity.raster.compare_rasters`), written as they
        are. Without it only Pearson, Spearman and the pixel count are computed.
    :param labels: Titles of the two images.
    :param fig_name: Optional suptitle.
    :param sample: Most pixels drawn in the density (random, fixed seed); ``None``
        draws them all. It has no effect on the indices.
    :param gridsize: Hexbin grid size.
    :param cmap: Hexbin colormap.
    :param preview_px: Longest axis of the displayed images; ``None`` disables
        the decimation. It has no effect on the indices.
    :param figsize: Figure size.
    :returns: The figure; the caller saves and closes it.
    """
    from geomulticorr.similarity.metrics import joint_valid, pearson, spearman

    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    valid = joint_valid(left, right, mask)  # also checks the shapes
    if report is None:
        report = {
            "pearson": pearson(left, right, valid),
            "spearman": spearman(left, right, valid),
            "n_pixels": int(valid.sum()),
        }

    fig, axes = plt.subplots(
        1, 3, figsize=figsize, gridspec_kw={"width_ratios": (1.25, 1.25, 1)}
    )
    small = _preview_mask(valid, preview_px)
    moving = None if mask is None else ~_preview_mask(mask, preview_px).astype(bool)
    for ax, image, label in zip(axes, (left, right), labels):
        _draw_similarity_image_on_ax(
            ax, _preview_mask(image, preview_px), small, moving, label
        )

    x, y = left[valid], right[valid]
    if sample is not None and x.size > sample:
        pick = np.random.default_rng(0).choice(x.size, size=sample, replace=False)
        x, y = x[pick], y[pick]
    ax = axes[2]
    _draw_similarity_scatter_on_ax(ax, x, y, gridsize, cmap)
    ax.set_xlabel(f"{labels[0]} (pixel value)")
    ax.set_ylabel(f"{labels[1]} (pixel value)")
    ax.set_title("all pixels" if mask is None else "stable ground", fontsize=10)

    def _value(key):
        value = report.get(key)
        return np.nan if value is None else float(value)

    r = _value("pearson")
    lines = [
        f"R² = {r**2:.2f} (Pearson r squared)",
        f"Pearson r = {r:.2f}",
        f"Spearman ρ = {_value('spearman'):.2f}",
    ]
    for key in ("trial_peak_median", "coh_mean"):
        if key in report:
            lines.append(f"{key} = {_value(key):.2f}")
    n = report.get("n_pixels")
    lines.append(f"n = {int(valid.sum() if n is None else n):,} pixels")
    ax.text(
        0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )  # fmt: skip
    if fig_name:
        fig.suptitle(fig_name, fontsize=11)
    fig.tight_layout()
    return fig


def plot_similarity_matrices(
    frame: pd.DataFrame,
    metrics: dict[str, str] | None = None,
    fig_name: str | None = None,
    cell_in: float = 0.28,
) -> plt.Figure:
    """Thumb × thumb heatmaps of similarity indices, one panel per index.

    Thumbs are sorted by date; tick labels are coloured by sensor family, so
    cross-sensor blocks stand out.

    :param frame: A similarity frame (``Session.compute_thumbs_similarity``).
    :param metrics: ``{column: colormap}``; default
        :data:`SIMILARITY_MATRIX_METRICS`, restricted to columns present.
    :param fig_name: Optional suptitle.
    :param cell_in: Inches per thumb, so large archives stay legible.
    :returns: The figure.
    """
    from geomulticorr.similarity.selection import thumb_order, thumb_sensors

    metrics = {
        k: v
        for k, v in (metrics or SIMILARITY_MATRIX_METRICS).items()
        if k in frame.columns
    }
    order = thumb_order(frame)
    colours = _family_colours(thumb_sensors(frame).values())
    side = min(max(4.5, cell_in * len(order) + 1.8), 14.0)
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(side * len(metrics), side), squeeze=False
    )
    for ax, (metric, cmap) in zip(axes[0], metrics.items()):
        _draw_similarity_matrix_on_ax(ax, frame, metric, cmap, colours)
    handles = [mpl_patches.Patch(color=c, label=f) for f, c in colours.items()]
    fig.legend(handles=handles, loc="upper right", fontsize=8, title="sensor")
    if fig_name:
        fig.suptitle(fig_name)
    fig.tight_layout()
    return fig


def plot_similarity_selection(
    frame: pd.DataFrame,
    selected: pd.DataFrame | None = None,
    metric: str = "score",
    fig_name: str | None = None,
    cell_in: float = 0.28,
) -> plt.Figure:
    """One similarity heatmap with the selected couples outlined.

    The static twin of the ``matrix`` view of ``Session.explore_similarity_pairs``.

    :param frame: A similarity frame.
    :param selected: Couples to outline (``left_key`` / ``right_key``).
    :param metric: Column to draw; the colormap follows
        :data:`SIMILARITY_MATRIX_METRICS` (reversed for ``trial_sigma_px``).
    :param fig_name: Optional title.
    :param cell_in: Inches per thumb.
    :returns: The figure.
    :raises ValueError: ``metric`` is not a column of the similarity frame.
    """
    from geomulticorr.similarity.selection import thumb_order, thumb_sensors

    if metric not in frame.columns:
        raise ValueError(f"{metric!r} is not a column of the similarity frame")
    cmap = SIMILARITY_MATRIX_METRICS.get(
        metric, "viridis_r" if metric == "trial_sigma_px" else "viridis"
    )
    colours = _family_colours(thumb_sensors(frame).values())
    side = min(max(5.0, cell_in * len(thumb_order(frame)) + 2.2), 14.0)
    fig, ax = plt.subplots(figsize=(side + 1.2, side))
    info = _draw_similarity_matrix_on_ax(ax, frame, metric, cmap, colours, selected)
    handles = [mpl_patches.Patch(color=c, label=f) for f, c in colours.items()]
    if info["n_selected"]:
        handles.append(
            mlines.Line2D(
                [],
                [],
                marker="s",
                linestyle="",
                markerfacecolor="none",
                markeredgecolor="red",
                label=f"selected ({info['n_selected']})",
            )
        )
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.25, 1.0),
        fontsize=8,
        title="sensor",
    )
    if fig_name:
        ax.set_title(fig_name, fontsize=10)  # the explorer title names the metric
    fig.tight_layout()
    return fig


def plot_similarity_by_sensor(
    frame: pd.DataFrame,
    metrics: tuple[str, ...] = (
        "score",
        "trial_valid_frac",
        "trial_peak_median",
        "trial_sigma_px",
        "coh_mean",
    ),
    fig_name: str | None = None,
) -> plt.Figure:
    """Boxplots of similarity indices per sensor-family combination.

    :param frame: A similarity frame.
    :param metrics: Columns to draw (absent ones are skipped).
    :param fig_name: Optional suptitle.
    :returns: The figure.
    """
    from geomulticorr.similarity.selection import sensor_family

    metrics = [m for m in metrics if m in frame.columns]
    combo = [
        " ↔ ".join(sorted((sensor_family(a), sensor_family(b))))
        for a, b in zip(frame["left_sensor"], frame["right_sensor"])
    ]
    groups = sorted(set(combo))
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(3.2 * len(metrics), 3.8), squeeze=False
    )
    for ax, metric in zip(axes[0], metrics):
        values = [
            pd.to_numeric(frame[metric], errors="coerce")[
                [c == g for c in combo]
            ].dropna()
            for g in groups
        ]
        ax.boxplot(
            values,
            tick_labels=[f"{g}\n(n={len(v)})" for g, v in zip(groups, values)],
        )
        ax.set_title(metric, fontsize=10)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    if fig_name:
        fig.suptitle(fig_name)
    fig.tight_layout()
    return fig


#: Indices drawn before vs after correlation by ``Session.similarity_validation``:
#: the best predictors of the correlation quality, and the share of usable tiles.
SIMILARITY_BEFORE_AFTER_METRICS: tuple[str, ...] = (
    "trial_peak_median",
    "coh_mean",
    "trial_valid_frac",
)


def _draw_before_after_on_ax(
    ax: plt.Axes,
    frame: pd.DataFrame,
    x: str,
    ys: Mapping[str, str],
    ylabel: str,
    one_to_one: bool = False,
) -> dict:
    """Scatter columns of *frame* against *x*, one point per pair.

    Same-sensor pairs are grey discs and cross-sensor ones blue diamonds, so the
    bridges between sensors stand out. The box gives the Spearman ρ of each column.

    :param ax: Target matplotlib Axes.
    :param frame: Output of
        :func:`~geomulticorr.similarity.validation.before_after_frame`.
    :param x: Column of the x axis.
    :param ys: ``{column: short label}``, at most two: the second has open markers.
    :param ylabel: Label of the y axis.
    :param one_to_one: Draw the 1:1 line (same quantity on both axes).
    :returns: ``{column: ρ}`` for the columns drawn; empty without any data.
    """
    from geomulticorr.similarity.validation import _rho

    ax.set_xlabel(f"{x} before correlation")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    out, notes, seen = {}, [], []
    for i, (y, short) in enumerate(ys.items()):
        if x not in frame.columns or y not in frame.columns:
            continue
        data = frame[[x, y]].astype(float)
        keep = np.isfinite(data).all(axis=1)
        if not keep.any():
            continue
        cross = frame["cross_sensor"].astype(bool)
        for rows, color, marker, name in (
            (keep & ~cross, "0.55", "o", "same sensor"),
            (keep & cross, "tab:blue", "D", "cross-sensor"),
        ):
            if rows.any():
                ax.scatter(
                    data.loc[rows, x], data.loc[rows, y], s=32, alpha=0.8,
                    marker=marker, edgecolors=color,
                    facecolors=color if i == 0 else "none",
                    label=f"{name}, {short}" if short else name,
                )  # fmt: skip
        out[y] = _rho(data[x], data[y])
        start = f"{short}: " if short else ""
        notes.append(f"{start}ρ = {out[y]:.2f} (n = {int(keep.sum())})")
        seen.append(data[keep].to_numpy())
    if not seen:
        ax.text(0.5, 0.5, "not measured", ha="center", transform=ax.transAxes)
        return out
    if one_to_one:
        values = np.concatenate([v.ravel() for v in seen])
        ends = [values.min(), values.max()]
        ax.plot(ends, ends, color="0.3", lw=0.8, ls="--", zorder=0, label="1:1")
    # Above the panel: a box inside hid points in one corner or another.
    ax.set_title(", ".join(notes), fontsize=9)
    ax.legend(fontsize=7, loc="best")
    return out


def plot_similarity_before_after(
    frame: pd.DataFrame,
    metric: str = "trial_peak_median",
    fig_name: str | None = None,
    figsize: tuple[float, float] = (11, 9),
) -> plt.Figure:
    """Did an index measured before correlation announce what ASP achieved?

    One point per correlated pair, *metric* before correlation on every x axis:

    - top: the same index once the right image is aligned, by the raw disparity
      (left) and by the corrected maps (right). Above the 1:1 line, the images
      look more alike once aligned;
    - bottom left: the median NCC given by ASP;
    - bottom right: the NMAD of the corrected maps, EW and NS.

    All are measured on stable ground. A panel whose data do not exist yet (no
    corrections) says "not measured".

    :param frame: Output of
        :func:`~geomulticorr.similarity.validation.before_after_frame`.
    :param metric: Index to draw. ``score`` has no value after correlation: it is
        a rank within the run.
    :param fig_name: Optional suptitle.
    :param figsize: Figure size.
    :returns: The figure; the caller saves and closes it.
    :raises ValueError: *metric* was not measured before and after correlation.
    """
    if metric not in frame.columns or f"{metric}_raw" not in frame.columns:
        raise ValueError(f"{metric!r} was not measured before and after correlation")
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    for ax, sfx, name in (
        (axes[0, 0], "_raw", "raw"),
        (axes[0, 1], "_corr", "corrected"),
    ):
        _draw_before_after_on_ax(
            ax, frame, metric, {metric + sfx: ""},
            f"{metric} after correlation ({name})", one_to_one=True,
        )  # fmt: skip
    _draw_before_after_on_ax(
        axes[1, 0], frame, metric, {"ncc_median": ""},
        "median NCC (ASP, stable ground)",
        one_to_one=metric == "trial_peak_median",  # the only one that is an NCC
    )  # fmt: skip
    _draw_before_after_on_ax(
        axes[1, 1], frame, metric,
        {"nmad_corr_ew_m": "EW", "nmad_corr_ns_m": "NS"},
        "NMAD after corrections (m, stable ground)",
    )  # fmt: skip
    if fig_name:
        fig.suptitle(fig_name)
    fig.tight_layout()
    return fig


def plot_similarity_validation(
    table: pd.DataFrame,
    n: int | None = None,
    fig_name: str | None = None,
    ax=None,
) -> tuple[plt.Figure, plt.Axes]:
    """Spearman ρ of each similarity index against each realised outcome.

    Read it as: a useful index has a strong ρ — positive against CC, negative
    against NMAD — and beats ``dt_days``, the naive baseline.

    :param table: Output of
        :func:`geomulticorr.similarity.validation.spearman_table`.
    :param n: Number of matched couples, shown in the title.
    :param fig_name: Optional title.
    :param ax: Draw into an existing Axes.
    :returns: ``(fig, ax)``.
    """
    if ax is None:
        fig, ax = plt.subplots(
            figsize=(1.6 * max(len(table.columns), 2) + 3, 0.38 * len(table) + 1.5)
        )
    else:
        fig = ax.get_figure()
    im = ax.imshow(
        table.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto"
    )
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set_yticks(range(len(table.index)), table.index)
    for (y, x), v in np.ndenumerate(table.to_numpy(dtype=float)):
        if np.isfinite(v):
            color = "white" if abs(v) > 0.7 else "black"  # readable on dark cells
            ax.text(
                x, y, f"{v:+.2f}", ha="center", va="center", fontsize=8, color=color
            )
    title = fig_name or "Similarity vs realised correlation (Spearman ρ)"
    if n is not None:
        title += f" — {n} couples"
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig, ax
