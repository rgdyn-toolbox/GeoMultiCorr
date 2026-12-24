#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# tio_inversion.py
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
"""TIO inversion preparation module.

Provides :class:`TIOInversion` — an OOP driver for the full preparation pipeline
of the *invers_pixel* TIO Fortran code: correction of displacement fields,
ENVI binary export, symlink creation, and all required text files.

Typical usage
-------------
>>> filter_pipeline = CCFilter(cc_threshold=0.5) + OutlierFilter(threshold=(-15, 15))
>>> inv = TIOInversion(session, pairs, inversion_name="rock_glacier_2021_2024",
...                    filter_pipeline=filter_pipeline)
>>> inv.prepare_inversion()
>>> inv.launch(mode="local")
"""

from __future__ import annotations

import math
import shutil
import stat
import subprocess
import warnings
from collections import deque
from pathlib import Path
from datetime import datetime

import numpy as np
import rasterio
import geoutils as gu

from geomulticorr.core._batch_report import first_items, log_failures
from geomulticorr.core.console import BatchProgress, print_tio_export_summary
from geomulticorr.corrections.masks import as_pipeline
from geomulticorr.stats import load_pair_stats
from geomulticorr._logging import logger, quiet
from geomulticorr._profiling import profile as gmc_profile
from geomulticorr.inversion.pytio.config import TIOConfig, input_tio_text
from geomulticorr.utils._weights_frame import (
    WEIGHT_MODE_KEYS,
    format_weights_summary,
    relevant_weight_keys,
    weight_summary,
    weights_frame,
    weights_stats,
)
from geomulticorr.utils.hpc_tools import (
    oar_header,
    cluster_base_env,
    oarsub_submit,
    run_local,
    validate_cluster,
)

# ─────────────────────────────────────────────────────────────────────────────
# Module-level helpers
# ─────────────────────────────────────────────────────────────────────────────


def _year_dec(d: datetime) -> float:
    """Convert a :class:`~datetime.datetime` to a day-precision decimal year.

    Computes the fractional year by dividing elapsed days since the start of
    the year by the total number of days in that year (365 or 366), giving
    day-level precision (e.g. 1 January 2021 → 2021.000; 1 Sept 2021 → 2021.671).

    :param d: The date to convert.
    :type d: datetime.datetime
    :returns: Decimal year with day precision (e.g. ``2021.671``).
    :rtype: float

    Example
    -------
    .. code-block:: python

        from datetime import datetime
        from geomulticorr.inversion.tio_inversion import _year_dec

        _year_dec(datetime(2021, 9, 1))   # → 2021.671...
        _year_dec(datetime(2021, 1, 1))   # → 2021.0
    """
    year_start = datetime(d.year, 1, 1)
    year_end = datetime(d.year + 1, 1, 1)
    return d.year + (d - year_start).days / (year_end - year_start).days


def connected_date_components(edges) -> list[list[str]]:
    """Connected components of the pair graph, as sorted lists of date strings.

    Each edge is a ``(date1, date2)`` pair; orientation and duplicates are
    irrelevant (both ``(a, b)`` and ``(b, a)`` link the same two dates). A
    plain breadth-first search over a dict-of-sets — no graph library, the
    archives are a few hundred dates at most.

    Why this exists: the time-series inversion measures only *differences*
    between dates that a pair connects. With two components (say SPOT pairs
    and PlanetScope pairs, no cross-sensor pair) the relative displacement
    between them is a null space of the least squares that the smoothing prior
    decides alone, and the solver's own outputs do not flag it — the ε link
    rows keep every column non-zero, so ``rank_defect`` stays 0 and the closure
    RMS stays small. Only the graph shows it.

    :param edges: Iterable of ``(date1, date2)`` strings.
    :returns: Components ordered by their earliest date, dates sorted inside
        each. Empty input → ``[]``.
    """
    adjacency: dict[str, set[str]] = {}
    for a, b in edges:
        a, b = str(a), str(b)
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)

    seen: set[str] = set()
    components: list[list[str]] = []
    for start in sorted(adjacency):
        if start in seen:
            continue
        queue = deque([start])
        seen.add(start)
        members = []
        while queue:
            node = queue.popleft()
            members.append(node)
            for nxt in adjacency[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        components.append(sorted(members))
    components.sort(key=lambda c: c[0])
    return components


# ─────────────────────────────────────────────────────────────────────────────
# Quality-weight math (pure helpers, no I/O — used by compute_pair_weights)
# ─────────────────────────────────────────────────────────────────────────────


def normalise_invert(values: list[float]) -> list[float]:
    """Min-max normalise then invert, so the SMALLEST value maps to 1.0.

    Used to turn an "error" metric (e.g. NMAD, where lower is better) into a
    sub-weight in ``[0, 1]`` where the best (lowest) pair gets ``1.0`` and the
    worst (highest) gets ``0.0``.

    Non-finite entries (``nan``/``inf``) are treated as **neutral** and map to
    ``1.0`` (they must not drag a pair's weight down on missing data — callers
    log a warning separately). A degenerate span (all finite values equal) maps
    every finite entry to ``1.0``.

    :param values: Sequence of metric values (any may be non-finite).
    :type values: list[float]
    :returns: Sub-weights in ``[0, 1]``, aligned to *values*.
    :rtype: list[float]
    """
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return [1.0] * len(arr)
    vmin = float(finite.min())
    vmax = float(finite.max())
    span = vmax - vmin
    out: list[float] = []
    for v in arr:
        if not np.isfinite(v):
            out.append(1.0)
        elif span <= 0.0:
            out.append(1.0)
        else:
            out.append(1.0 - (float(v) - vmin) / span)
    return out


def normalise_dt(dt_values: list[float], invert: bool = False) -> list[float]:
    """Min-max normalise Δt to a sub-weight in ``[0, 1]``.

    By default the **shortest** baseline maps to ``1.0`` and the longest to
    ``0.0`` (short pairs decorrelate less → higher weight). With *invert* the
    direction is reversed (longer baselines favoured — useful for slow
    phenomena). Non-finite entries map to ``1.0`` (neutral); a degenerate span
    maps every entry to ``1.0``.

    :param dt_values: Temporal baselines (e.g. days), aligned to the pairs.
    :type dt_values: list[float]
    :param invert: Favour longer baselines when ``True``.
    :type invert: bool
    :returns: Sub-weights in ``[0, 1]``.
    :rtype: list[float]
    """
    arr = np.asarray(dt_values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return [1.0] * len(arr)
    vmin = float(finite.min())
    vmax = float(finite.max())
    span = vmax - vmin
    out: list[float] = []
    for v in arr:
        if not np.isfinite(v) or span <= 0.0:
            out.append(1.0)
            continue
        t_norm = (float(v) - vmin) / span  # 0 = shortest, 1 = longest
        out.append(t_norm if invert else 1.0 - t_norm)
    return out


def _validate_sensor_weights(sensor_weights) -> dict[str, float] | None:
    """``None``/``{}`` → ``None``; otherwise a ``{str: finite float ≥ 0}`` mapping.

    One representation for "no sensor weighting" keeps the explorer stash,
    the figure stem and the JSON trace from telling ``None`` and ``{}`` apart.
    """
    if not sensor_weights:
        return None
    if not hasattr(sensor_weights, "items"):
        raise TypeError(
            f"sensor_weights must be a mapping {{sensor: factor}}, got "
            f"{type(sensor_weights).__name__}"
        )
    out: dict[str, float] = {}
    for key, value in sensor_weights.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(
                f"sensor_weights keys must be non-empty strings, got {key!r}"
            )
        try:
            factor = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"sensor_weights[{key!r}] must be a number, got {value!r}"
            ) from None
        if not math.isfinite(factor) or factor < 0.0:
            raise ValueError(
                f"sensor_weights[{key!r}] must be finite and ≥ 0, got {value!r}"
            )
        out[key.strip().lower()] = factor
    return out


def _sensor_factor_one_side(sensor: str, sensor_weights: dict[str, float]) -> float:
    """Longest key that is a substring of *sensor* (case-insensitive) wins; else 1.0."""
    name = (sensor or "").lower()
    best_key = None
    for key in sensor_weights:
        if key in name and (best_key is None or len(key) > len(best_key)):
            best_key = key
    return 1.0 if best_key is None else sensor_weights[best_key]


def sensor_weight_factor(
    sensors: tuple[str, str], sensor_weights: dict[str, float] | None
) -> float:
    """Multiplicative factor a pair receives from ``sensor_weights``.

    ``1.0`` when *sensor_weights* is empty. Each side of the pair is matched
    **case-insensitively by substring** — ``{"spot": 0.5}`` covers ``spot6`` and
    ``spot7`` — and when several keys match, the **longest** wins, so
    ``{"spot": 0.5, "spot7": 0.8}`` gives ``spot7`` its own factor. A sensor no
    key matches keeps ``1.0``. The pair takes the **minimum** of its two sides:
    a cross-sensor pair is only as trusted as its weaker image.

    :param sensors: ``(left_sensor, right_sensor)`` names; empty strings allowed.
    :param sensor_weights: Already validated mapping (see
        :func:`_validate_sensor_weights`) or ``None``.
    """
    if not sensor_weights:
        return 1.0
    left, right = sensors
    return min(
        _sensor_factor_one_side(left, sensor_weights),
        _sensor_factor_one_side(right, sensor_weights),
    )


def _pair_sensors(pair) -> tuple[str, str]:
    """``(left, right)`` sensor names of a pair, ``""`` where the attribute is missing."""
    return (
        str(getattr(getattr(pair, "pa_left", None), "th_sensor", "") or ""),
        str(getattr(getattr(pair, "pa_right", None), "th_sensor", "") or ""),
    )


def _pair_sensor_label(pair) -> str:
    """One lower-case label per pair for the weights frame: the sensor when both
    sides agree, ``"left+right"`` otherwise, ``""`` when unknown."""
    left, right = (s.lower() for s in _pair_sensors(pair))
    if not left and not right:
        return ""
    if left == right or not right:
        return left
    if not left:
        return right
    return f"{left}+{right}"


def combine_weights(
    w_nmad: float,
    w_cc: float,
    w_dt: float,
    method: str = "geomean",
    alpha: float = 1.0 / 3.0,
    beta: float = 1.0 / 3.0,
    gamma: float = 1.0 / 3.0,
) -> float:
    """Combine three ``[0, 1]`` sub-weights into a single weight in ``[0, 1]``.

    A non-finite sub-weight is treated as **neutral** (``1.0``) so a pair with a
    missing component is not silently zeroed.

    :param w_nmad: NMAD sub-weight (higher = lower NMAD = better).
    :param w_cc: CC-quality sub-weight.
    :param w_dt: Temporal sub-weight.
    :param method: ``"geomean"`` (cube root of the product), ``"wmean"``
        (weighted arithmetic mean with *alpha*/*beta*/*gamma*, renormalised to
        sum 1), or ``"product"`` (plain product).
    :type method: str
    :param alpha: Weight of *w_nmad* for ``"wmean"``.
    :param beta: Weight of *w_cc* for ``"wmean"``.
    :param gamma: Weight of *w_dt* for ``"wmean"``.
    :returns: Combined weight clamped to ``[0, 1]``.
    :rtype: float
    :raises ValueError: If *method* is not recognised.
    """
    n = 1.0 if not np.isfinite(w_nmad) else float(w_nmad)
    c = 1.0 if not np.isfinite(w_cc) else float(w_cc)
    d = 1.0 if not np.isfinite(w_dt) else float(w_dt)

    if method == "geomean":
        w = (max(n, 0.0) * max(c, 0.0) * max(d, 0.0)) ** (1.0 / 3.0)
    elif method == "product":
        w = n * c * d
    elif method == "wmean":
        total = alpha + beta + gamma
        if total <= 0.0:
            a = b = g = 1.0 / 3.0
        else:
            a, b, g = alpha / total, beta / total, gamma / total
        w = a * n + b * c + g * d
    else:
        raise ValueError(
            f"Unknown combine method '{method}'. "
            "Valid options: 'geomean', 'wmean', 'product'."
        )
    return max(0.0, min(1.0, w))


def combine_weights_spatial(
    w_nmad: float,
    w_cc: float,
    method: str = "geomean",
    alpha: float = 0.5,
    beta: float = 0.5,
) -> float:
    """Combine NMAD + CC sub-weights only (no temporal term) into ``[0, 1]``.

    Sibling of :func:`combine_weights` for the ``'quality_spatial'`` mode. A
    non-finite sub-weight is treated as **neutral** (``1.0``).

    :param w_nmad: NMAD sub-weight (higher = lower NMAD = better).
    :param w_cc: CC-quality sub-weight.
    :param method: ``"geomean"`` (square root of the product), ``"wmean"``
        (weighted arithmetic mean with *alpha*/*beta*, renormalised to sum 1),
        or ``"product"`` (plain product).
    :type method: str
    :param alpha: Weight of *w_nmad* for ``"wmean"``.
    :param beta: Weight of *w_cc* for ``"wmean"``.
    :returns: Combined weight clamped to ``[0, 1]``.
    :rtype: float
    :raises ValueError: If *method* is not recognised.
    """
    n = 1.0 if not np.isfinite(w_nmad) else float(w_nmad)
    c = 1.0 if not np.isfinite(w_cc) else float(w_cc)

    if method == "geomean":
        w = (max(n, 0.0) * max(c, 0.0)) ** 0.5
    elif method == "product":
        w = n * c
    elif method == "wmean":
        total = alpha + beta
        if total <= 0.0:
            a = b = 0.5
        else:
            a, b = alpha / total, beta / total
        w = a * n + b * c
    else:
        raise ValueError(
            f"Unknown combine method '{method}'. "
            "Valid options: 'geomean', 'wmean', 'product'."
        )
    return max(0.0, min(1.0, w))


def _find_tio_executable(bin_name: str, tio_bin_dir: Path | None = None) -> str:
    """Return the full path to a TIO executable.

    Searches *tio_bin_dir* first (if set), then the system PATH.

    :param bin_name: Name of the TIO binary to locate (e.g. ``'invers_pixel_omp'``).
    :type bin_name: str
    :param tio_bin_dir: Directory containing the compiled TIO binaries.
        When ``None``, the system ``PATH`` is searched instead.
    :type tio_bin_dir: pathlib.Path or None
    :returns: Absolute path to the resolved executable.
    :rtype: str
    :raises FileNotFoundError: If the binary cannot be found in *tio_bin_dir*
        or on the system ``PATH``.
    """
    search_path = str(tio_bin_dir) if tio_bin_dir else None
    exe = shutil.which(bin_name, path=search_path)
    if exe is None:
        raise FileNotFoundError(
            f"Unable to find TIO executable '{bin_name}'. "
            f"Ensure the TIO binaries are compiled and available at {tio_bin_dir or 'system PATH'}. "
            f"Install at /home/cusicand/TIO_install or pass tio_binaries_dir= to TIOInversion()."
        )
    return exe


def _build_input_tio_text(
    liste_image_inv_fn: str = "liste_image_inv",
    liste_couple_fn: str = "liste_couple",
    solver: TIOConfig | None = None,
) -> str:
    """Build the ``invers_pixel`` parameter block written to ``input_tio``.

    A thin wrapper over :func:`geomulticorr.inversion.pytio.config.input_tio_text`,
    kept under its historical name. The block is rendered from a
    :class:`~geomulticorr.inversion.pytio.TIOConfig` — the same object the
    Python backend reads — so the two backends cannot drift apart.

    Until 0.6.3 this text was hard-coded with the *"weighting by interferogram
    variance"* line at ``0``, and the Fortran reads the third column of
    ``liste_couple`` **only** when that line is ``2``: every pair weight GMC
    wrote was silently ignored. ``TIOConfig()`` now renders ``2``;
    ``TIOConfig.legacy()`` reproduces the old block byte-for-byte.

    :param liste_image_inv_fn: Filename of the image-date list, relative to the
        inversion directory (e.g. ``'liste_image_inv'``).
    :type liste_image_inv_fn: str
    :param liste_couple_fn: Filename of the pair/weight list, relative to the
        inversion directory (e.g. ``'liste_couple'``).
    :type liste_couple_fn: str
    :param solver: The solver configuration; ``None`` means the defaults.
    :type solver: TIOConfig or None
    :returns: Multi-line parameter string terminated by a newline, ready to be
        written directly to ``input_tio``.
    :rtype: str
    """
    return input_tio_text(solver, liste_image_inv_fn, liste_couple_fn)


def resolve_inversion_dir(session, pzone_name: str, inversion_name: str) -> Path:
    """Where an inversion named *inversion_name* of *pzone_name* lives.

    Layout-aware, like everything that touches the project tree: the legacy
    layout keeps ``inversion_<name>/`` in the pzone root, the new one uses the
    ``inversion/<name>/`` sub-folder. Used by ``TIOInversion.__init__`` and by
    callers that write a product with no ``TIOInversion`` of its own — a fused
    series lands at ``resolve_inversion_dir(session, pz, "PDL_fused")``. No
    ``PZ_KIND_*`` constant is added for it: the run is a sub-folder of the
    pzone's ``inversion/`` kind, not a kind of its own.
    """
    if getattr(session, "_legacy_layout", False):
        return Path(session.pz_dir(pzone_name)) / f"inversion_{inversion_name}"
    return Path(session.pz_dir(pzone_name, "inversion")) / inversion_name


def _write_geotiff_like(
    data: np.ndarray, path: Path, ref_raster_path: Path, *, nodata=np.nan
) -> Path:
    """Write a 2-D float32 array as a GeoTIFF on *ref_raster_path*'s georeference.

    The profile every inverted product shares — CRS and transform from the
    reference, ``float32``, NaN nodata, LZW — so files written by the Fortran
    conversion (:meth:`TIOInversion._tot_to_geotiff`), the Python backend and
    the fusion writer are indistinguishable to ``InversionExtractor`` and
    ``rasterstats``. *data* may have fewer rows than the reference (the Fortran
    post-processor drops one); the transform is kept, only ``height`` follows
    the array.
    """
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {data.shape}")
    with rasterio.open(str(ref_raster_path)) as ref_ds:
        profile = ref_ds.profile.copy()
    profile.update(
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=np.float32,
        nodata=nodata,
        compress="lzw",
    )
    if not profile.get("tiled", False):
        # a striped reference carries its strip size as blockxsize/blockysize,
        # which GDAL rejects (with a warning) unless the output is tiled
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(str(path), "w", **profile) as dst:
        dst.write(data, 1)
    return path


def _coerce_solver(solver) -> TIOConfig:
    """Validate a ``solver=`` argument: ``None`` → defaults, else a ``TIOConfig``.

    Raised *before* anything is written so a typo cannot leave a half-prepared
    inversion behind.
    """
    if solver is None:
        return TIOConfig()
    if not isinstance(solver, TIOConfig):
        raise TypeError(
            "solver must be a geomulticorr.inversion.TIOConfig "
            f"(got {type(solver).__name__}); e.g. TIOConfig(gamma=0.01, reweight_iterations=2)."
        )
    return solver


def _build_launch_script(
    inv_dir: Path,
    width: int,
    height: int,
    n_images: int,
    invers_pixel_bin: str,
    lect_depl_bin: str,
    nodes: int = 1,
    cores: int = 8,
    walltime: str = "12:00:00",
    cluster: str | None = None,
) -> str:
    """Generate the bash launch script for ``invers_pixel_omp``.

    When *cluster* is ``None``, returns a plain bash script with no scheduler
    headers, using the caller-supplied binary paths directly.  When *cluster*
    is ``'isterre'`` or ``'gricad'``, prepends OAR scheduler headers and
    cluster environment setup via
    :func:`~geomulticorr.utils.hpc_tools.oar_header` and
    :func:`~geomulticorr.utils.hpc_tools.cluster_base_env`.

    :param inv_dir: Absolute path to the inversion direction directory
        (e.g. ``inversion_name/inverse_EW``).  Used as the working directory
        in the script and as the ``<`` redirect target for ``input_tio``.
    :type inv_dir: pathlib.Path
    :param width: Raster width in pixels (number of columns).
    :type width: int
    :param height: Raster height in pixels (number of rows).  The
        ``lect_depl_cumule_lin`` call uses ``height - 1``.
    :type height: int
    :param n_images: Number of unique acquisition dates (lines in
        ``liste_image``).
    :type n_images: int
    :param invers_pixel_bin: Full path (local mode) or bare name (HPC mode)
        of the ``invers_pixel_omp`` executable.
    :type invers_pixel_bin: str
    :param lect_depl_bin: Full path (local mode) or bare name (HPC mode) of
        the ``lect_depl_cumule_lin`` executable.
    :type lect_depl_bin: str
    :param nodes: Number of compute nodes to request (OAR, HPC mode only).
    :type nodes: int
    :param cores: Number of CPU cores to request per node (OAR, HPC mode).
    :type cores: int
    :param walltime: Maximum job duration in ``HH:MM:SS`` format (OAR).
    :type walltime: str
    :param cluster: Cluster target — ``None`` for local execution,
        ``'isterre'`` or ``'gricad'`` for OAR-managed HPC clusters.
    :type cluster: str or None
    :returns: Complete bash script content as a single string.
    :rtype: str
    """
    job_name = f"TIO_inv_{inv_dir.name}"
    lines = ["#!/bin/bash\n"]

    if cluster is not None:
        lines += [
            f"{l}"
            for l in oar_header(
                job_name, nodes, cores, walltime, cluster, output_dir=inv_dir
            )
        ]
        if lines[-1] != "\n":
            lines.append("\n")
        lines += cluster_base_env(cluster)
        lines += [
            "module purge\n",
            "module load intel-devel/18.0.1\n",
        ]

    lines += [
        "\n",
        f"{invers_pixel_bin} <{inv_dir}/input_tio\n",
        "nbd=$(wc -l liste_image)\n",
        "nbdat=${nbd:0:3}\n",
        'echo "$nbd"\n',
        'echo "$nbdat"\n',
        "\n",
        f"{lect_depl_bin} {width} {height - 1} {n_images} 1 1\n",
    ]
    return "".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# GDAL helpers
# ─────────────────────────────────────────────────────────────────────────────


def tiff2bin(image_path: str | Path, outbin_path: str | Path) -> None:
    """Convert a GeoTIFF to a headerless ENVI Float32 binary file.

    Wraps ``gdal_translate -of envi -ot Float32 --config GDAL_PAM_ENABLED NO``
    to produce the raw binary format required by ``invers_pixel_omp`` as input.
    The ``.hdr`` sidecar written by GDAL is ignored; TIO reads geometry from
    ``File_info.rsc`` instead.

    :param image_path: Path to the source GeoTIFF raster.
    :type image_path: str or pathlib.Path
    :param outbin_path: Destination path for the ENVI binary output (no
        extension — TIO convention).
    :type outbin_path: str or pathlib.Path
    :raises subprocess.CalledProcessError: If ``gdal_translate`` exits with a
        non-zero return code.

    Example
    -------
    .. code-block:: python

        from geomulticorr.inversion.tio_inversion import tiff2bin
        from pathlib import Path

        tiff2bin(Path("pair_EW.tif"), Path("binary/20210815_20220301_EW"))
    """
    cmd = (
        f"gdal_translate -of envi -ot Float32 --config GDAL_PAM_ENABLED NO"
        f" {image_path} {outbin_path}"
    )
    subprocess.run(
        cmd,
        shell=True,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# TIOInversion
# ─────────────────────────────────────────────────────────────────────────────


class TIOInversion:
    """Prepare and launch a TIO time-series inversion from a set of Pair objects.

    Parameters
    ----------
    session:
        An open GMC Session.
    pairs:
        List of Pair objects whose EW/NS displacements will be inverted.
        All pairs must share the same raster grid (resolution, extent, pzone).
    inversion_name:
        Name for the inversion run (e.g., "rock_glacier_2021_2024").
        Outputs are stored in ``{pzone_path}/inversion_{inversion_name}``.
        Defaults to ``"inversion"`` if not provided.
    filter_pipeline:
        Optional FilterPipeline (or a single mask) applied to each pair's
        pre-corrected displacements before binary export. Only its ``quality``
        masks (CCFilter, OutlierFilter, SnowMask, …) remove pixels: ``fit``
        masks (StableAreaMask, SlopeMask) restrict where corrections are
        fitted, so they never delete the moving ground the inversion exists to
        measure. When None, all pixels are kept.
    tio_binaries_dir:
        Path to compiled TIO inversion binaries (invers_pixel_omp, lect_depl_cumule_lin).
        Defaults to ``/home/cusicand/TIO_install``.
        Raises ``FileNotFoundError`` if binaries are not found in the directory.
    """

    _DIRECTIONS = ("EW", "NS")

    #: Exactly the keys :attr:`_last_weights_params` carries.
    #:
    #: These are the thirteen weighting parameters shared by
    #: :meth:`compute_pair_weights`, :meth:`write_liste_couple` and
    #: :meth:`prepare_inversion`, so both of these are legal::
    #:
    #:     inv.write_liste_couple(**inv._last_weights_params)
    #:     inv.prepare_inversion(**inv._last_weights_params)
    #:
    #: ``direction`` is **excluded, and that is forced rather than a
    #: preference**: neither writer has that parameter, so including it would
    #: make both splats raise ``TypeError``.  It is view-only in the explorer
    #: anyway — it toggles which series is visible, nothing more.
    #:
    #: The key set is fixed, never pruned per mode: a variable set would break
    #: the splat guarantee, and the receiving method would quietly substitute its
    #: own default for whatever was dropped.
    #:
    #: ``sensor_weights`` is the one non-scalar: ``{"spot": 1.0, "planetscope":
    #: 0.5}`` or ``None``, a multiplicative factor applied after every mode's
    #: own weight (see :func:`sensor_weight_factor`).
    _WEIGHT_PARAM_KEYS: tuple[str, ...] = (
        "weight_mode",
        "slope",
        "min_weight",
        "dt_range",
        "sharpness",
        "w_min",
        "invert",
        "combine",
        "alpha",
        "beta",
        "gamma",
        "cc_gamma",
        "sensor_weights",
    )

    #: Initial values :meth:`explore_weights` accepts through ``**defaults``.
    #: Anything else raises ``TypeError`` rather than being silently ignored —
    #: a typo like ``sharpnes=8`` used to be a no-op.
    _WEIGHTS_EXPLORER_DEFAULTS: tuple[str, ...] = (
        "direction",
        "combine",
        "alpha",
        "beta",
        "gamma",
        "cc_gamma",
        "sharpness",
        "slope",
        "min_weight",
        "w_min",
        "invert",
        "dt_range",
        "sensor_weights",
    )

    def __init__(
        self,
        session,
        pairs: list,
        inversion_name: str = "inversion",
        filter_pipeline=None,
        tio_binaries_dir: str | Path | None = "/home/cusicand/TIO_install",
    ) -> None:
        if not pairs:
            raise ValueError("At least one pair is required")

        self.session = session
        self.pairs = list(pairs)
        self.inversion_name = inversion_name
        self.filter_pipeline = filter_pipeline
        self.tio_binaries_dir = (
            None if tio_binaries_dir is None else Path(tio_binaries_dir)
        )
        #: The solver settings both backends read; replaced by
        #: ``prepare_inversion(solver=...)``.
        self.solver: TIOConfig = TIOConfig()

        # Derive pzone from first pair (all pairs must be from same pzone)
        first_pair = self.pairs[0]
        # Pair key format: {pzone}_{date1}_{sensor1}[_{res}m]__{date2}_{sensor2}[_{res}m]
        pzone_name = first_pair.pa_pz_name

        self.inversion_dir = resolve_inversion_dir(session, pzone_name, inversion_name)

        logger.info(
            f"TIO inversion '{inversion_name}' will be stored in: {self.inversion_dir}"
        )

        # The Fortran binaries are optional: without them only the in-process
        # backend, launch(mode="python"), is available. Never raise here — the
        # Fortran launch paths check for themselves and name the argument.
        self.invers_pixel_omp_bin: str | None = None
        self.lect_depl_cumule_lin_bin: str | None = None
        try:
            self.invers_pixel_omp_bin = _find_tio_executable(
                "invers_pixel_omp", self.tio_binaries_dir
            )
            self.lect_depl_cumule_lin_bin = _find_tio_executable(
                "lect_depl_cumule_lin", self.tio_binaries_dir
            )
        except FileNotFoundError:
            self.invers_pixel_omp_bin = self.lect_depl_cumule_lin_bin = None
            logger.info(
                "TIO Fortran binaries not found"
                + (
                    ""
                    if self.tio_binaries_dir is None
                    else f" in {self.tio_binaries_dir}"
                )
                + " — only launch(mode='python') is available."
            )
        else:
            logger.info("TIO binaries found: invers_pixel_omp, lect_depl_cumule_lin")

        self.pzone_name = pzone_name

        self._image_dates: list[str] | None = None
        self._raster_width: int | None = None
        self._raster_height: int | None = None
        self.cluster: str | None = None

        # Explorer / provenance state.  Every reader still goes through
        # getattr(..., None): the tests build instances via TIOInversion.__new__,
        # which never runs this method.
        self._last_weights_params: dict | None = None
        self._last_weights: dict | None = None
        self._quality_metrics: tuple | None = None
        self._last_nmad_filter: dict | None = None
        self._last_launch: dict | None = None
        self._last_network: dict | None = None

    # ── repr ──────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"TIOInversion(inversion_name='{self.inversion_name}', "
            f"pairs={len(self.pairs)}, "
            f"images={len(self.image_dates)}, "
            f"filter={'yes' if self.filter_pipeline else 'none'})"
        )

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def image_dates(self) -> list[str]:
        """Sorted unique image dates (``YYYYmmdd``) across all pairs.

        Derived lazily from ``pa_left.th_date`` and ``pa_right.th_date`` of
        every pair in ``self.pairs``. The result is cached after the first
        access; it is invalidated when :meth:`filter_pairs_by_nmad` removes
        pairs from the list.

        :rtype: list[str]
        """
        if self._image_dates is None:
            dates: set[str] = set()
            for p in self.pairs:
                dates.add(p.pa_left.th_date.replace("-", ""))
                dates.add(p.pa_right.th_date.replace("-", ""))
            self._image_dates = sorted(dates)
        return self._image_dates

    def network_components(self) -> list[dict]:
        """Connected components of the pair network, with their dates and sensors.

        The inversion only measures displacement *between dates a pair links*.
        More than one component means the relative offset between the
        components is not measured at all — the smoothing prior decides it —
        which is exactly what happens when SPOT pairs and PlanetScope pairs are
        inverted together with no cross-sensor pair. Nothing in the solver's
        own diagnostics flags it (see :func:`connected_date_components`), so
        :meth:`prepare_inversion` calls this and warns.

        Not cached: :meth:`filter_pairs_by_nmad` mutates ``self.pairs`` and the
        computation is a few hundred set operations.

        :returns: One dict per component, ordered by earliest date::

            {"dates": [YYYYMMDD, …], "start": …, "end": …, "n_dates": int,
             "n_pairs": int, "sensors": [lower-case, sorted, unique]}

            ``sensors`` is empty when the pairs carry no sensor attribute (the
            thumbs are reached as ``pair.pa_left.th_sensor``).
        """

        def _d(thumb) -> str:
            return str(getattr(thumb, "th_date", "")).replace("-", "")

        def _s(thumb) -> str:
            return str(getattr(thumb, "th_sensor", "") or "").lower()

        edges = []
        for p in self.pairs:
            left = getattr(p, "pa_left", None)
            right = getattr(p, "pa_right", None)
            edges.append((_d(left), _d(right)))

        components = []
        for dates in connected_date_components(edges):
            members = set(dates)
            n_pairs = 0
            sensors: set[str] = set()
            for p, (a, b) in zip(self.pairs, edges):
                if a in members or b in members:
                    n_pairs += 1
                    for side in ("pa_left", "pa_right"):
                        s = _s(getattr(p, side, None))
                        if s:
                            sensors.add(s)
            components.append(
                {
                    "dates": list(dates),
                    "start": dates[0],
                    "end": dates[-1],
                    "n_dates": len(dates),
                    "n_pairs": n_pairs,
                    "sensors": sorted(sensors),
                }
            )
        return components

    @staticmethod
    def _describe_components(components: list[dict]) -> str:
        return "; ".join(
            f"{c['start']}–{c['end']} ({c['n_dates']} dates, {c['n_pairs']} pairs)"
            f"[{','.join(c['sensors']) or '?'}]"
            for c in components
        )

    @property
    def raster_shape(self) -> tuple[int, int]:
        """Raster dimensions ``(width_cols, height_rows)`` in pixels.

        Read once from the EW displacement raster of the first pair
        (``pairs[0].pa_ew_path``) and cached. All pairs must share the same
        grid; only the first is inspected.

        :rtype: tuple[int, int]
        """
        if self._raster_width is None:
            r = gu.Raster(str(self.pairs[0].pa_ew_path))
            self._raster_width = r.width
            self._raster_height = r.height
        return self._raster_width, self._raster_height

    @property
    def _last_weight_mode(self) -> str | None:
        """Deprecated view onto ``_last_weights_params["weight_mode"]``.

        .. deprecated:: 0.6.0
           :meth:`explore_weights` now stashes one parameters dict, the way
           ``Session.explore_pairs_strategy`` does.  Read
           ``inv._last_weights_params["weight_mode"]``.  Removal in 0.7.0.

        Read-only on purpose.  A setter would have to fabricate the other twelve
        parameters out of defaults, re-creating exactly the second source of
        truth this replaced.
        """
        warnings.warn(
            "TIOInversion._last_weight_mode is deprecated and will be removed in "
            "0.7.0 — use _last_weights_params['weight_mode'].",
            DeprecationWarning,
            stacklevel=2,
        )
        params = getattr(self, "_last_weights_params", None) or {}
        return params.get("weight_mode")

    @property
    def _last_combine(self) -> str | None:
        """Deprecated view onto ``_last_weights_params["combine"]``.

        .. deprecated:: 0.6.0
           See :attr:`_last_weight_mode`.  Removal in 0.7.0.
        """
        warnings.warn(
            "TIOInversion._last_combine is deprecated and will be removed in "
            "0.7.0 — use _last_weights_params['combine'].",
            DeprecationWarning,
            stacklevel=2,
        )
        params = getattr(self, "_last_weights_params", None) or {}
        return params.get("combine")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _pair_bin_stem(self, pair) -> str:
        """Build the binary file stem ``'{yyyymmdd1}_{yyyymmdd2}'`` for a pair.

        Strips hyphens from both acquisition dates and joins them with an
        underscore, matching the naming convention used in ``binary/`` and
        ``LN_DATA/``.

        :param pair: A GMC Pair object with ``pa_left.th_date`` and
            ``pa_right.th_date`` attributes in ``YYYY-MM-DD`` format.
        :type pair: geomulticorr.core.pair.Pair
        :returns: Date stem of the form ``'20210101_20220301'``.
        :rtype: str
        """
        d1 = pair.pa_left.th_date.replace("-", "")
        d2 = pair.pa_right.th_date.replace("-", "")
        return f"{d1}_{d2}"

    def _load_and_filter(self, pair) -> tuple:
        """Load displacement rasters for *pair* and apply the filter pipeline.

        Prefers corrected rasters (``pa_ew_corr_path``, ``pa_ns_corr_path``)
        when they exist; falls back to raw ASP outputs (``pa_ew_path``,
        ``pa_ns_path``) otherwise. When ``self.filter_pipeline`` is set,
        the pipeline is applied with the correlation-coefficient map if
        available (``pa_cc_path``). Only the pipeline's ``quality`` masks are
        applied (:meth:`FilterPipeline.apply_quality`); ``fit`` masks such as
        ``StableAreaMask`` do not remove pixels here.

        :param pair: A GMC Pair object providing raster paths and optional
            correlation-coefficient map.
        :type pair: geomulticorr.core.pair.Pair
        :returns: Tuple ``(xDisp, yDisp)`` — filtered EW and NS displacement
            rasters as :class:`geoutils.Raster` objects.
        :rtype: tuple[geoutils.Raster, geoutils.Raster]
        """

        ew_src = (
            pair.pa_ew_corr_path if pair.pa_ew_corr_path.exists() else pair.pa_ew_path
        )
        ns_src = (
            pair.pa_ns_corr_path if pair.pa_ns_corr_path.exists() else pair.pa_ns_path
        )
        xDisp = gu.Raster(str(ew_src))
        yDisp = gu.Raster(str(ns_src))

        filter_pipeline = as_pipeline(self.filter_pipeline)
        if filter_pipeline is None:
            return xDisp, yDisp

        fp_kwargs = {}
        if pair.pa_cc_path.exists():
            fp_kwargs["cc"] = gu.Raster(str(pair.pa_cc_path))
        return filter_pipeline.apply_quality(xDisp, yDisp, **fp_kwargs)

    def _save_corrected(self, pair, xDisp, yDisp) -> tuple[Path, Path]:
        """Save filtered displacement rasters to the ``corrected/`` subfolder.

        Files are named ``{yyyymmdd1}_{yyyymmdd2}_EW.tif`` and
        ``{yyyymmdd1}_{yyyymmdd2}_NS.tif``, mirroring the binary stem
        convention used by :meth:`_pair_bin_stem`.

        :param pair: The source GMC Pair (used to derive the output filename).
        :type pair: geomulticorr.core.pair.Pair
        :param xDisp: Filtered EW displacement raster.
        :type xDisp: geoutils.Raster
        :param yDisp: Filtered NS displacement raster.
        :type yDisp: geoutils.Raster
        :returns: Paths to the saved ``(EW, NS)`` GeoTIFFs.
        :rtype: tuple[pathlib.Path, pathlib.Path]
        """
        stem = self._pair_bin_stem(pair)
        ew_path = self.inversion_dir / "corrected" / f"{stem}_EW.tif"
        ns_path = self.inversion_dir / "corrected" / f"{stem}_NS.tif"
        xDisp.to_file(str(ew_path))
        yDisp.to_file(str(ns_path))
        return ew_path, ns_path

    def _make_executable(self, path: Path) -> None:
        """Set the executable bit on *path* for owner, group, and others.

        :param path: File to mark as executable.
        :type path: pathlib.Path
        """
        path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

    # ── Directory setup ───────────────────────────────────────────────────────

    def setup_directories(self) -> None:
        """Create the full inversion directory tree if it does not exist.

        Directories created (relative to ``self.inversion_dir``):

        * ``corrected/`` — filtered GeoTIFF outputs before binary conversion.
        * ``binary/`` — ENVI Float32 binaries and ``File_info.rsc``.
        * ``inverse_EW/LN_DATA/`` — EW inversion working directory with pair symlinks.
        * ``inverse_NS/LN_DATA/`` — NS inversion working directory with pair symlinks.
        * ``inverse_magn/`` — post-inversion magnitude GeoTIFFs.

        Existing directories are left untouched (``exist_ok=True``).
        """
        for d in [
            self.inversion_dir / "corrected",
            self.inversion_dir / "binary",
            self.inversion_dir / "inverse_EW" / "LN_DATA",
            self.inversion_dir / "inverse_NS" / "LN_DATA",
            self.inversion_dir / "inverse_magn",
        ]:
            d.mkdir(parents=True, exist_ok=True)

    # ── Per-pair data export ──────────────────────────────────────────────────

    @gmc_profile("gmc.tio.export_pair_to_binary")
    def export_pair_to_binary(self, pair, overwrite: bool = False) -> tuple[Path, Path]:
        """Load, filter, and export one pair's displacements to ENVI Float32 binary.

        Full chain: load pre-corrected (or raw) rasters → apply
        ``self.filter_pipeline`` → save GeoTIFFs to ``corrected/`` → convert
        to headerless ENVI binary in ``binary/`` via :func:`tiff2bin` → set
        executable bit.  Both output binaries are named
        ``{yyyymmdd1}_{yyyymmdd2}_{EW|NS}``.

        :param pair: GMC Pair object to process.
        :type pair: geomulticorr.core.pair.Pair
        :param overwrite: When ``False`` (default), skip conversion if both
            binary files already exist.  Set to ``True`` to force reprocessing.
        :type overwrite: bool
        :returns: Paths to the EW and NS ENVI binary files.
        :rtype: tuple[pathlib.Path, pathlib.Path]

        Example
        -------
        .. code-block:: python

            ew_bin, ns_bin = inv.export_pair_to_binary(pair, overwrite=True)
        """
        stem = self._pair_bin_stem(pair)
        ew_bin = self.inversion_dir / "binary" / f"{stem}_EW"
        ns_bin = self.inversion_dir / "binary" / f"{stem}_NS"

        # Check if outputs already exist
        if not overwrite and ew_bin.exists() and ns_bin.exists():
            logger.file(
                f"Pair {pair.pa_key}: binary files already exist, skipping (use overwrite=True to redo)"
            )
            return ew_bin, ns_bin

        xDisp, yDisp = self._load_and_filter(pair)
        ew_tiff, ns_tiff = self._save_corrected(pair, xDisp, yDisp)
        tiff2bin(ew_tiff, ew_bin)
        tiff2bin(ns_tiff, ns_bin)
        self._make_executable(ew_bin)
        self._make_executable(ns_bin)
        logger.file(
            f"Exported {pair.pa_key} to ENVI binary: {ew_bin.name}, {ns_bin.name}"
        )
        return ew_bin, ns_bin

    def _create_symlinks(self, pair) -> None:
        """Create ``.r4`` and ``.r4.rsc`` symlinks in each ``LN_DATA/`` directory.

        ``invers_pixel_omp`` discovers pairs through symlinks in
        ``inverse_{EW|NS}/LN_DATA/``.  The naming convention is::

            binary/{d1}_{d2}_EW      →  inverse_EW/LN_DATA/{d1}-{d2}.r4
            binary/File_info.rsc     →  inverse_EW/LN_DATA/{d1}-{d2}.r4.rsc

        (identically for ``NS``).  Existing symlinks are left untouched.

        :param pair: GMC Pair object providing the two acquisition dates.
        :type pair: geomulticorr.core.pair.Pair
        """
        d1 = pair.pa_left.th_date.replace("-", "")
        d2 = pair.pa_right.th_date.replace("-", "")
        stem = f"{d1}_{d2}"
        r4 = f"{d1}-{d2}.r4"
        file_info = (self.inversion_dir / "binary" / "File_info.rsc").resolve()

        for direction in self._DIRECTIONS:
            bin_src = (self.inversion_dir / "binary" / f"{stem}_{direction}").resolve()
            ln_dir = self.inversion_dir / f"inverse_{direction}" / "LN_DATA"
            r4_link = ln_dir / r4
            rsc_link = ln_dir / f"{r4}.rsc"
            if not r4_link.exists() and not r4_link.is_symlink():
                r4_link.symlink_to(bin_src)
            if not rsc_link.exists() and not rsc_link.is_symlink():
                rsc_link.symlink_to(file_info)

    @staticmethod
    def _tot_tif_name(directory: Path, date: str, component: str) -> Path:
        """``<directory>/TOT_<date>_<component>.tif``.

        The single place ``TOT_*`` GeoTIFF names are built, for all three
        components (``EW``, ``NS``, ``magn``) — used by :meth:`_tot_to_geotiff`
        (the writer), :meth:`post_process` (the pre-write skip-check, and the
        magnitude output), so the naming can never drift between them.

        :param directory: Destination directory (``inverse_EW``, ``inverse_NS``
            or ``inverse_magn``).
        :type directory: pathlib.Path
        :param date: ``YYYYMMDD`` date string.
        :type date: str
        :param component: ``"EW"``, ``"NS"`` or ``"magn"``.
        :type component: str
        :rtype: pathlib.Path
        """
        from geomulticorr.inversion._stack import tot_tif_name  # the one spelling

        return tot_tif_name(directory, date, component)

    def to_xarray(self, components=("EW", "NS"), *, chunks="auto"):
        """This inversion's cumulative series as one ``(time, y, x)`` dataset.

        A thin wrapper over
        :func:`geomulticorr.inversion._stack.load_cumulative_stack`, reading the
        ``TOT_<date>_<comp>.tif`` rasters that :meth:`post_process` or
        ``launch(mode="python")`` wrote. Lazy through dask when installed.

        :param components: Data variables to load (``"EW"``, ``"NS"``; magnitude
            is derived, not loaded).
        :param chunks: See :func:`~geomulticorr.inversion._stack.load_cumulative_stack`.
        :returns: ``xarray.Dataset`` with attrs ``inversion_name`` and ``pzone``.
        """
        from geomulticorr.inversion._stack import load_cumulative_stack

        ds = load_cumulative_stack(self, components, chunks=chunks)
        ds.attrs["inversion_name"] = self.inversion_name
        ds.attrs["pzone"] = getattr(self, "pzone_name", "") or ""
        return ds

    def _tot_to_geotiff(
        self, tot_file: Path, ref_raster_path: Path, direction: str
    ) -> Path:
        """Convert a raw ENVI Float32 TOT binary to a georeferenced GeoTIFF.

        ``lect_depl_cumule_lin`` is called with ``height - 1`` rows, so TOT
        files contain ``(height - 1) × width`` float32 values.  CRS and
        geotransform (top-left anchor + pixel size) are copied from
        *ref_raster_path* via a ``rasterio`` profile, with ``height`` updated
        to ``height - 1``.  Pixels that are zero or non-finite are set to NaN.

        :param tot_file: Path to the raw TOT binary (no extension, e.g.
            ``inverse_EW/TOT_20210901``).
        :type tot_file: pathlib.Path
        :param ref_raster_path: Path to any same-grid GeoTIFF whose CRS and
            geotransform will be copied (typically ``pairs[0].pa_ew_path``).
        :type ref_raster_path: pathlib.Path
        :param direction: ``"EW"`` or ``"NS"`` — appended to the output name
            via :meth:`_tot_tif_name` so the two directions never collide if
            ever written to the same directory.
        :type direction: str
        :returns: Path to the newly written GeoTIFF (``TOT_<date>_<direction>.tif``,
            LZW-compressed).
        :rtype: pathlib.Path
        """

        width, height = self.raster_shape
        tot_height = height - 1  # lect_depl_cumule_lin uses height-1

        data = np.fromfile(str(tot_file), dtype=np.float32).reshape(tot_height, width)
        mask = ~np.isfinite(data) | (data == 0)
        data[mask] = np.nan

        date = tot_file.name.removeprefix("TOT_")
        out = self._tot_tif_name(tot_file.parent, date, direction)
        with rasterio.open(str(ref_raster_path)) as ref_ds:
            profile = ref_ds.profile.copy()
        profile.update(
            height=tot_height,
            width=width,
            count=1,
            dtype=np.float32,
            nodata=np.nan,
            compress="lzw",
        )
        with rasterio.open(str(out), "w", **profile) as dst:
            dst.write(data, 1)
        return out

    def _compute_magnitude(self, ew_tif: Path, ns_tif: Path, out_tif: Path) -> Path:
        """Compute displacement magnitude ``sqrt(EW² + NS²)`` and write to *out_tif*.

        Uses :class:`geoutils.Raster` arithmetic, which preserves the CRS,
        geotransform, and NoData mask from the input rasters.  Mirrors the
        pattern used in ``pair.py`` for single-pair magnitude maps.

        :param ew_tif: Path to the East–West displacement GeoTIFF.
        :type ew_tif: pathlib.Path
        :param ns_tif: Path to the North–South displacement GeoTIFF.
        :type ns_tif: pathlib.Path
        :param out_tif: Destination path for the magnitude GeoTIFF.
        :type out_tif: pathlib.Path
        :returns: *out_tif* (the path passed in), for convenience.
        :rtype: pathlib.Path
        """

        ew = gu.Raster(str(ew_tif))
        ns = gu.Raster(str(ns_tif))
        magn = (ew**2 + ns**2) ** 0.5
        magn.to_file(str(out_tif))
        return out_tif

    # ── TIO text files ────────────────────────────────────────────────────────

    def write_file_info_rsc(self) -> Path:
        """Write ``binary/File_info.rsc`` with the raster pixel geometry.

        Pixel dimensions are read from ``pairs[0].pa_ew_path`` via
        :attr:`raster_shape`.  The file follows the *ocslide* convention:
        ``WIDTH`` = columns, ``FILE_LENGTH`` = rows, with zero-based
        ``XMIN``/``XMAX``/``YMIN``/``YMAX`` bounds.

        The file is also marked executable (TIO convention).

        :returns: Path to the written ``File_info.rsc``.
        :rtype: pathlib.Path

        Example
        -------
        .. code-block:: python

            rsc_path = inv.write_file_info_rsc()
            print(rsc_path.read_text())
        """
        width, height = self.raster_shape
        text = (
            f"FILE_LENGTH                              {height}\n"
            f"WIDTH                                    {width}\n"
            f"XMIN                                     0\n"
            f"XMAX                                     {width - 1}\n"
            f"YMIN                                     0\n"
            f"YMAX                                     {height - 1}\n"
        )
        out = self.inversion_dir / "binary" / "File_info.rsc"
        out.write_text(text)
        self._make_executable(out)
        return out

    def write_liste_image(self) -> None:
        """Write ``liste_image`` (one ``YYYYmmdd`` per line) to both inversion directories.

        The file lists every unique acquisition date derived from
        :attr:`image_dates`.  It is written to both ``inverse_EW/liste_image``
        and ``inverse_NS/liste_image`` and marked executable.
        """
        content = "\n".join(self.image_dates) + "\n"
        for direction in self._DIRECTIONS:
            p = self.inversion_dir / f"inverse_{direction}" / "liste_image"
            p.write_text(content)
            self._make_executable(p)

    def write_liste_image_inv(self) -> None:
        """Write ``liste_image_inv`` with four columns per date line.

        Each row contains: ``YYYYmmdd``, decimal year, Δ decimal year from
        the first acquisition, and a trailing ``0``.  Written to both
        ``inverse_EW/`` and ``inverse_NS/`` and marked executable.
        """
        dates_dt = [datetime.strptime(d, "%Y%m%d") for d in self.image_dates]
        dec_years = [_year_dec(d) for d in dates_dt]
        d0 = dec_years[0]
        lines = [
            f"{d} {y:.6f} {abs(y - d0):.6f} 0\n"
            for d, y in zip(self.image_dates, dec_years)
        ]
        content = "".join(lines)
        for direction in self._DIRECTIONS:
            p = self.inversion_dir / f"inverse_{direction}" / "liste_image_inv"
            p.write_text(content)
            self._make_executable(p)

    def _pair_quality_metrics(
        self,
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        """Collect ``(ew_nmad, ns_nmad, cc, dt_days)`` per pair for ``'quality'`` mode.

        EW/NS NMAD come from ``final_corrected_stats`` (falling back to
        ``raw_corr_stats``); CC is ``raw_corr_stats.cc.cc_quality_gte_050``; Δt is
        ``pair.pa_dt_days``. Missing values are recorded as ``nan`` (treated as
        neutral downstream) with a warning — a pair is never dropped here.

        **Memoised**, because this opens one stats JSON per pair and
        :meth:`explore_weights` calls it twice per redraw — 920 file opens per
        slider tick at 460 pairs, on the default ``quality`` mode.  The cache is
        cleared by :meth:`filter_pairs_by_nmad`, which changes ``self.pairs``.

        :returns: Four lists (ew_nmad, ns_nmad, cc, dt_days), each aligned to
            ``self.pairs``.
        :rtype: tuple[list[float], list[float], list[float], list[float]]
        """
        cached = getattr(self, "_quality_metrics", None)
        if cached is not None:
            return cached

        def _num(v):
            return (
                float(v)
                if isinstance(v, (int, float)) and math.isfinite(v)
                else float("nan")
            )

        ew_nmads: list[float] = []
        ns_nmads: list[float] = []
        ccs: list[float] = []
        dts: list[float] = []
        no_stats: list[str] = []
        for pair in self.pairs:
            try:
                js = load_pair_stats(pair)
            except FileNotFoundError:
                no_stats.append(pair.pa_key)
                js = {}
            block = js.get("final_corrected_stats") or js.get("raw_corr_stats", {})
            ew_nmads.append(_num(block.get("ew", {}).get("nmad", float("nan"))))
            ns_nmads.append(_num(block.get("ns", {}).get("nmad", float("nan"))))
            cc = (
                js.get("raw_corr_stats", {})
                .get("cc", {})
                .get("cc_quality_gte_050", float("nan"))
            )
            ccs.append(_num(cc))
            dts.append(float(pair.pa_dt_days))
        if no_stats:
            logger.warning(
                f"[quality weight] no stats for {len(no_stats)} pair(s), NMAD/CC "
                f"treated as neutral: {first_items(no_stats)}"
            )

        self._quality_metrics = (ew_nmads, ns_nmads, ccs, dts)
        return self._quality_metrics

    def compute_pair_weights(
        self,
        weight_mode: str = "uniform",
        *,
        slope: float = 2.0,
        min_weight: float = 0.1,
        dt_range: tuple[float, float] | None = None,
        sharpness: float = 5.0,
        w_min: float = 0.0,
        invert: bool = False,
        combine: str = "geomean",
        alpha: float = 1.0 / 3.0,
        beta: float = 1.0 / 3.0,
        gamma: float = 1.0 / 3.0,
        cc_gamma: float = 1.0,
        sensor_weights: dict[str, float] | None = None,
        direction: str = "max",
    ) -> list[float]:
        """Compute one weight per pair (aligned to ``self.pairs``), in ``[0, 1]``.

        This is the single source of pair weights consumed by
        :meth:`write_liste_couple`, :meth:`plot_weights`, and
        :meth:`explore_weights`. All modes return weights in ``[0, 1]``.

        Modes (date-based): ``'uniform'``, ``'temporal'``, ``'relative_temporal'``,
        ``'sigmoid'``, ``'parametric'`` — see :meth:`write_liste_couple` for the
        formulae; behaviour is unchanged.

        Quality modes ``'quality'`` and ``'quality_spatial'`` combine corrected
        **NMAD** and **CC-quality** (``cc_quality_gte_050``). The ``'quality'``
        mode also includes a **Δt** temporal term:

        * ``w_nmad`` = :func:`normalise_invert` of the NMAD selected by
          *direction* — ``ew_nmad`` (``"EW"``), ``ns_nmad`` (``"NS"``), or the
          per-pair ``max`` (``"max"``) — normalised within that direction
          (lowest NMAD → 1.0),
        * ``w_cc``   = ``cc_quality_gte_050 ** cc_gamma``,
        * ``w_dt``   = :func:`normalise_dt` of ``pa_dt_days`` (short Δt → 1.0,
          reversed by *invert*) — **only for** ``'quality'``; ``'quality_spatial'``
          ignores temporal baseline entirely.

        For ``'quality'``: combined by :func:`combine_weights` using *combine*
        (``'geomean'``, ``'wmean'`` with *alpha*/*beta*/*gamma*, or ``'product'``).
        For ``'quality_spatial'``: combined by :func:`combine_weights_spatial`
        using *combine* (``'geomean'``, ``'wmean'`` with *alpha*/*beta*, or
        ``'product'``). Pairs missing a component contribute it as neutral (1.0).

        :param weight_mode: Weighting strategy (see above).
        :param slope: ``'parametric'`` power exponent.
        :param min_weight: ``'parametric'`` floor.
        :param dt_range: ``(min_days, max_days)`` bounds for ``'relative_temporal'``
            / ``'sigmoid'`` (derived from the pairs when ``None``).
        :param sharpness: ``'sigmoid'`` steepness.
        :param w_min: Floor rescaling ``w → w_min + (1 − w_min)·w`` for all modes
            except ``'uniform'`` and ``'parametric'``.
        :param invert: Reverse the temporal direction (``'relative_temporal'``,
            ``'sigmoid'``, and the Δt term of ``'quality'``).
        :param combine: Combination method for ``'quality'``.
        :param alpha: ``'quality'``/``'wmean'`` weight of the NMAD term.
        :param beta: ``'quality'``/``'wmean'`` weight of the CC term.
        :param gamma: ``'quality'``/``'wmean'`` weight of the Δt term.
        :param cc_gamma: Exponent applied to the CC sub-weight in ``'quality'``.
        :param sensor_weights: Optional ``{sensor: factor}`` multiplied into the
            weight of every pair of that sensor, **after** the mode weight and
            after the *w_min* floor — so the floor stays per mode and the sensor
            factor is a deliberate exception to it. Keys are matched
            case-insensitively as substrings of ``pair.pa_left.th_sensor`` /
            ``pa_right.th_sensor`` (``"spot"`` covers ``spot6`` and ``spot7``);
            the longest matching key wins; a pair whose two sides fall in
            different groups takes the smaller factor; unmatched sensors keep
            ``1.0``. See :func:`sensor_weight_factor`. The solver renormalises
            weights to mean 1 per pixel, so ``{"planetscope": 0.5}`` halves
            PlanetScope's row weight relative to the rest — roughly a quarter of
            the least-squares influence. Works with every mode, including
            ``'uniform'``.
        :param direction: NMAD source for ``'quality'`` — ``"EW"``, ``"NS"``, or
            ``"max"`` (per-pair maximum). Ignored by date-based modes.
        :returns: Weights aligned to ``self.pairs``.
        :rtype: list[float]
        """
        n = len(self.pairs)
        sensor_weights = _validate_sensor_weights(sensor_weights)

        weights = self._mode_weights(
            weight_mode,
            n,
            slope=slope,
            min_weight=min_weight,
            dt_range=dt_range,
            sharpness=sharpness,
            w_min=w_min,
            invert=invert,
            combine=combine,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            cc_gamma=cc_gamma,
            direction=direction,
        )
        if sensor_weights:
            # Read the sensor names only when asked to: test fixtures and
            # geodatabases predating th_sensor build pairs without it.
            weights = [
                w * sensor_weight_factor(_pair_sensors(pair), sensor_weights)
                for w, pair in zip(weights, self.pairs)
            ]
        return weights

    def _mode_weights(
        self,
        weight_mode: str,
        n: int,
        *,
        slope,
        min_weight,
        dt_range,
        sharpness,
        w_min,
        invert,
        combine,
        alpha,
        beta,
        gamma,
        cc_gamma,
        direction,
    ) -> list[float]:
        """The per-mode weight, before any sensor factor (see :meth:`compute_pair_weights`)."""
        if weight_mode in ("quality", "quality_spatial"):
            ew_nmads, ns_nmads, ccs, dts = self._pair_quality_metrics()
            if direction == "EW":
                nmads = ew_nmads
            elif direction == "NS":
                nmads = ns_nmads
            else:  # "max" — worse of the two directions per pair
                nmads = [
                    (
                        max(e, s)
                        if (math.isfinite(e) and math.isfinite(s))
                        else (e if math.isfinite(e) else s)
                    )
                    for e, s in zip(ew_nmads, ns_nmads)
                ]
            w_nmad = normalise_invert(nmads)
            w_cc = [(c**cc_gamma) if math.isfinite(c) else float("nan") for c in ccs]

            if weight_mode == "quality_spatial":
                return [
                    combine_weights_spatial(w_nmad[i], w_cc[i], combine, alpha, beta)
                    for i in range(n)
                ]

            w_dt = normalise_dt(dts, invert=invert)
            return [
                combine_weights(
                    w_nmad[i], w_cc[i], w_dt[i], combine, alpha, beta, gamma
                )
                for i in range(n)
            ]

        # ── date-based modes ──────────────────────────────────────────────────
        if weight_mode == "parametric":
            midpoints = []
            for pair in self.pairs:
                d1 = pair.pa_left.th_date.replace("-", "")
                d2 = pair.pa_right.th_date.replace("-", "")
                y1 = _year_dec(datetime.strptime(d1, "%Y%m%d"))
                y2 = _year_dec(datetime.strptime(d2, "%Y%m%d"))
                midpoints.append((y1 + y2) / 2.0)
            t_min = min(midpoints)
            t_max = max(midpoints)
            t_range = (t_max - t_min) or 1.0

        if weight_mode in ("relative_temporal", "sigmoid"):
            if dt_range is not None:
                _dt_min = dt_range[0] / 365.25
                _dt_max = dt_range[1] / 365.25
            else:
                dt_yrs = []
                for pair in self.pairs:
                    d1 = pair.pa_left.th_date.replace("-", "")
                    d2 = pair.pa_right.th_date.replace("-", "")
                    y1 = _year_dec(datetime.strptime(d1, "%Y%m%d"))
                    y2 = _year_dec(datetime.strptime(d2, "%Y%m%d"))
                    dt_yrs.append(abs(y2 - y1))
                _dt_min = min(dt_yrs)
                _dt_max = max(dt_yrs)
            _dt_span = (_dt_max - _dt_min) or 1.0

        weights: list[float] = []
        for i, pair in enumerate(self.pairs):
            if weight_mode == "temporal":
                d1 = pair.pa_left.th_date.replace("-", "")
                d2 = pair.pa_right.th_date.replace("-", "")
                y1 = _year_dec(datetime.strptime(d1, "%Y%m%d"))
                y2 = _year_dec(datetime.strptime(d2, "%Y%m%d"))
                w = 1.0 / math.pow(1.0 + math.pow(y2 - y1, 2), 2)
            elif weight_mode == "relative_temporal":
                d1 = pair.pa_left.th_date.replace("-", "")
                d2 = pair.pa_right.th_date.replace("-", "")
                y1 = _year_dec(datetime.strptime(d1, "%Y%m%d"))
                y2 = _year_dec(datetime.strptime(d2, "%Y%m%d"))
                t_norm = max(0.0, min(1.0, (abs(y2 - y1) - _dt_min) / _dt_span))
                if invert:
                    t_norm = 1.0 - t_norm
                w = 1.0 / math.pow(1.0 + math.pow(t_norm, 2), 2)
            elif weight_mode == "sigmoid":
                d1 = pair.pa_left.th_date.replace("-", "")
                d2 = pair.pa_right.th_date.replace("-", "")
                y1 = _year_dec(datetime.strptime(d1, "%Y%m%d"))
                y2 = _year_dec(datetime.strptime(d2, "%Y%m%d"))
                t_norm = max(0.0, min(1.0, (abs(y2 - y1) - _dt_min) / _dt_span))
                if invert:
                    t_norm = 1.0 - t_norm
                w = 1.0 / (1.0 + math.exp(sharpness * (t_norm - 0.5)))
            elif weight_mode == "parametric":
                t_norm = (midpoints[i] - t_min) / t_range
                w = min_weight + (1.0 - min_weight) * math.pow(t_norm, slope)
            else:
                w = 1.0
            # Apply w_min floor (skipped for uniform=1.0 and parametric which has its own floor)
            if w_min > 0.0 and weight_mode not in ("uniform", "parametric"):
                w = w_min + (1.0 - w_min) * w
            weights.append(w)
        return weights

    def write_liste_couple(
        self,
        weight_mode: str | None = None,
        slope: float = 2.0,
        min_weight: float = 0.1,
        dt_range: tuple[float, float] | None = None,
        sharpness: float = 5.0,
        w_min: float = 0.0,
        invert: bool = False,
        combine: str = "geomean",
        alpha: float = 1.0 / 3.0,
        beta: float = 1.0 / 3.0,
        gamma: float = 1.0 / 3.0,
        cc_gamma: float = 1.0,
        sensor_weights: dict[str, float] | None = None,
        weights: list[float] | dict | None = None,
        sync_geodb: bool = True,
    ) -> dict[str, list[float]]:
        """Write ``liste_couple`` (date1, date2, weight) for each pair in ``self.pairs``.

        Only pairs present in ``self.pairs`` are listed — not all permutations
        of image dates.  Weights are computed **per direction** by
        :meth:`compute_pair_weights` (EW-NMAD → ``inverse_EW/liste_couple``,
        NS-NMAD → ``inverse_NS/liste_couple``) unless a precomputed *weights*
        vector/mapping is supplied.  For date-based modes both directions are
        identical.  Each file is marked executable.

        :param weight_mode: Weighting strategy. ``None`` (default) means
            ``'uniform'`` when computing, but when explicit *weights* are supplied
            the recorded ``pa_weight_mode`` is taken from
            :meth:`explore_weights` (if these are its weights) or labelled
            ``'explicit'`` — so the DB always reflects what produced the weights.
            One of:

            * ``'uniform'`` — weight = 1.0 for all pairs.
            * ``'temporal'`` — ``1 / (1 + Δt²)²`` where Δt is in absolute
              decimal years.  Works best when pairs span a wide Δt range.
            * ``'relative_temporal'`` — same Lorentzian decay, but Δt is
              normalised to ``[0, 1]`` within *dt_range* (days).  If
              *dt_range* is ``None``, bounds are derived from the actual pair
              set.  Shortest pair → w = 1.0; longest → minimum weight.
            * ``'sigmoid'`` — ``1 / (1 + exp(sharpness × (t_norm − 0.5)))``.
              Produces a steep S-shaped step: short pairs get w ≈ 1.0, long
              pairs get w ≈ 0.0, with a sharp transition in the middle.
              *sharpness* controls the steepness.  Uses *dt_range* for
              normalisation (same as ``'relative_temporal'``).
            * ``'parametric'`` — ``min_weight + (1 − min_weight) × t_norm^slope``,
              where *t_norm* is the pair's temporal midpoint normalised to
              ``[0, 1]`` over the full survey period.  Older pairs receive
              lower weight.
            * ``'quality'`` — combines corrected NMAD, CC-quality and Δt (see
              :meth:`compute_pair_weights`); tuned by *combine*, *alpha*,
              *beta*, *gamma*, *cc_gamma*.
            * ``'quality_spatial'`` — combines corrected NMAD and CC-quality only,
              ignoring temporal baseline — useful when long-Δt pairs have genuinely
              good data quality; tuned by *combine*, *alpha*, *beta*, *cc_gamma*.

        :type weight_mode: str
        :param slope: Power exponent for ``'parametric'`` mode.
        :type slope: float
        :param min_weight: Minimum weight floor for ``'parametric'`` mode.
            Pairs at the earliest temporal midpoint receive this weight.
        :type min_weight: float
        :param dt_range: ``(min_days, max_days)`` normalisation bounds for
            ``'relative_temporal'`` and ``'sigmoid'``.  Pairs shorter than
            *min_days* are clamped to w = 1.0; pairs longer than *max_days*
            are clamped to the minimum weight.  When ``None`` (default),
            bounds are derived from the actual pair set
            (e.g. ``dt_range=(300, 400)``).
        :type dt_range: tuple[float, float] or None
        :param sharpness: Steepness of the sigmoid transition.  Higher values
            produce a harder step (10 → near-binary; 2 → gentle S-curve).
        :type sharpness: float
        :param w_min: Minimum weight floor for all modes except ``'uniform'``
            and ``'parametric'``.  Raw weights are rescaled as
            ``w = w_min + (1 − w_min) × w_raw``, so the output range becomes
            ``[w_min, 1.0]`` instead of ``[0.0, 1.0]``.  Default ``0.0``
            means no floor (e.g. ``w_min=0.25``).
        :type w_min: float
        :param invert: When ``True``, reverses the weighting direction for
            ``'relative_temporal'``, ``'sigmoid'`` and the Δt term of
            ``'quality'`` — longer pairs get higher weight.  No effect on
            ``'uniform'``, ``'temporal'`` or ``'parametric'``.
        :type invert: bool
        :param combine: Combination method for ``'quality'`` (``'geomean'``,
            ``'wmean'``, ``'product'``).
        :param alpha: ``'quality'`` weight of the NMAD term (``'wmean'``).
        :param beta: ``'quality'`` weight of the CC term (``'wmean'``).
        :param gamma: ``'quality'`` weight of the Δt term (``'wmean'``).
        :param cc_gamma: Exponent on the CC sub-weight in ``'quality'``.
        :param sensor_weights: Optional ``{sensor: factor}`` multiplied into every
            mode's weight per sensor (substring match, longest key wins, min of
            the two sides) — see :meth:`compute_pair_weights`. Ignored, with a
            warning, when explicit *weights* are supplied: those bypass the mode
            math entirely.
        :type sensor_weights: dict[str, float] | None
        :param weights: Optional precomputed weights bypassing the mode math.
            Either a single list (length ``len(self.pairs)``, written to **both**
            directions) or a mapping ``{"EW": [...], "NS": [...]}`` for
            per-direction weights (e.g. ``inv._last_weights`` from
            :meth:`explore_weights`).
        :type weights: list[float] | dict | None
        :param sync_geodb: When ``True`` (default), persist each pair's EW/NS
            weight to its stats JSON and sync ``pa_ew_weight``/``pa_ns_weight``/
            ``pa_weight``/``pa_weight_mode`` to the Pairs layer via
            :meth:`~geomulticorr.core.session.Session.sync_pairs_weights`.
        :type sync_geodb: bool
        :returns: The weights written, as ``{"EW": [...], "NS": [...]}``.
        :rtype: dict[str, list[float]]
        """

        def _check(vec, label):
            if len(vec) != len(self.pairs):
                raise ValueError(
                    f"weights[{label}] has length {len(vec)} but there are "
                    f"{len(self.pairs)} pairs."
                )
            return [float(w) for w in vec]

        self._warn_if_weights_are_ignored(
            explicit=weights is not None,
            weight_mode=weight_mode,
            sensor_weights=sensor_weights,
        )

        if weights is not None:
            if sensor_weights:
                logger.warning(
                    "sensor_weights ignored — explicit weight vectors bypass the "
                    "mode math (apply the factor before passing weights=)."
                )
            if isinstance(weights, dict):
                w_ew = _check(weights["EW"], "EW")
                w_ns = _check(weights["NS"], "NS")
            else:  # single vector → both directions
                w_ew = w_ns = _check(weights, "EW/NS")
            res_mode, res_combine, _src = self._resolve_weight_label(
                weight_mode, combine, weights
            )
        else:
            res_mode = weight_mode or "uniform"
            res_combine = combine
            common = dict(
                slope=slope,
                min_weight=min_weight,
                dt_range=dt_range,
                sharpness=sharpness,
                w_min=w_min,
                invert=invert,
                combine=combine,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                cc_gamma=cc_gamma,
                sensor_weights=sensor_weights,
            )
            w_ew = self.compute_pair_weights(res_mode, direction="EW", **common)
            w_ns = self.compute_pair_weights(res_mode, direction="NS", **common)

        for direction, wvec in (("EW", w_ew), ("NS", w_ns)):
            lines = []
            for pair, w in zip(self.pairs, wvec):
                d1 = pair.pa_left.th_date.replace("-", "")
                d2 = pair.pa_right.th_date.replace("-", "")
                lines.append(f"{d1} {d2} {w:.6f}\n")
            p = self.inversion_dir / f"inverse_{direction}" / "liste_couple"
            p.write_text("".join(lines))
            self._make_executable(p)

        if sync_geodb:
            self._sync_pair_weights(w_ew, w_ns, res_mode, res_combine)

        return {"EW": w_ew, "NS": w_ns}

    @staticmethod
    def _same_weights(a, b) -> bool:
        """Whether two weight mappings hold the same numbers.

        Identity (``a is b``) was too strict: ``dict(inv._last_weights)`` is the
        same weights but a different object, and it fell through to the
        ``"explicit"`` label.

        A bare ``==`` is not the fix either — the docs and notebooks do
        ``np.array(inv._last_weights["EW"])``, and comparing a dict holding an
        ndarray returns an *array*, so ``if a == b`` raises "truth value of an
        array is ambiguous".  Both sides are therefore coerced to plain float
        lists inside a ``try``: a provenance **label** must never be able to
        abort a write that would otherwise succeed.
        """

        def _as_lists(value):
            if not isinstance(value, dict):
                return None
            return {k: [float(x) for x in v] for k, v in value.items()}

        try:
            left, right = _as_lists(a), _as_lists(b)
        except (TypeError, ValueError):
            return False
        if left is None or right is None:
            return False
        return left == right

    def _resolve_weight_label(
        self,
        weight_mode: str | None,
        combine: str | None,
        weights,
    ) -> tuple[str, str | None, str]:
        """Decide what mode label to record for an explicit *weights* vector.

        An explicit *weight_mode* wins; otherwise reuse what
        :meth:`explore_weights` tuned, when these are its weights; else be
        honest and call it ``"explicit"`` rather than silently recording
        ``"uniform"``.

        :returns: ``(mode, combine, source)`` where *source* is one of
            ``"argument"``, ``"explorer"``, ``"explicit"`` or ``"computed"`` —
            the JSON trace records it, so a reader can tell a tuned run from a
            hand-supplied vector.
        """
        if weights is None:
            return (weight_mode or "uniform"), combine, "computed"

        if weight_mode is not None:
            return weight_mode, combine, "argument"

        stashed = getattr(self, "_last_weights", None)
        params = getattr(self, "_last_weights_params", None) or {}
        if params.get("weight_mode") and self._same_weights(weights, stashed):
            return params["weight_mode"], params.get("combine", combine), "explorer"

        return "explicit", None, "explicit"

    def _sync_pair_weights(
        self,
        w_ew: list[float],
        w_ns: list[float],
        weight_mode: str,
        combine: str | None = None,
    ) -> None:
        """Persist per-direction weights to each stats JSON and sync them to the DB.

        Writes a ``weight`` section (``ew``/``ns``/``mode``/``combine``) into every
        pair's stats JSON, then promotes ``pa_ew_weight``/``pa_ns_weight``/
        ``pa_weight``/``pa_weight_mode`` into the Pairs layer via
        :meth:`~geomulticorr.core.session.Session.sync_pairs_weights`.
        """
        import geomulticorr.stats.stats as gmc_stats

        mode_label = (
            f"{weight_mode}:{combine}"
            if weight_mode in ("quality", "quality_spatial")
            else weight_mode
        )
        failures: list[tuple[str, str]] = []
        for pair, ew, ns in zip(self.pairs, w_ew, w_ns):
            try:
                gmc_stats.save_pair_weight(
                    pair,
                    float(ew),
                    float(ns),
                    mode=mode_label,
                    combine=combine,
                    params={"weight_mode": weight_mode},
                )
            except Exception as exc:  # never let a bad JSON abort the write
                failures.append((pair.pa_key, str(exc)))
        log_failures("[weight sync] saving the pair weights", failures)
        try:
            self.session.sync_pairs_weights(self.pairs)
        except Exception as exc:
            logger.warning(f"[weight sync] geodatabase sync skipped: {exc}")

    # ── Weight visualisation / exploration ──────────────────────────────────────

    #: Controls that actually affect each weighting mode (drives the explorer's
    #: show/hide logic). ``direction`` and ``mode`` are always shown.
    #:
    #: An **alias**, not a copy: the figure-stem builder and the run-parameters
    #: JSON prune by the same table, and two tables would eventually disagree
    #: about which slider matters. It carries one name with no widget —
    #: ``dt_range``, needed so two runs differing only in ``dt_range`` do not
    #: collide on one file stem — which ``_apply_visibility`` ignores, since it
    #: looks names up by membership.
    _MODE_CONTROLS: dict[str, set[str]] = WEIGHT_MODE_KEYS

    def plot_weights(
        self, modes: list[str] | None = None, direction: str = "max", **params
    ):
        """Static Plotly figure comparing weight-vs-Δt across weighting modes.

        Overlays one marker series per mode so the modes can be compared
        side-by-side before committing. Requires plotly.

        :param modes: Modes to overlay. Defaults to
            ``["uniform", "relative_temporal", "sigmoid", "quality"]``.
        :param direction: NMAD direction for ``'quality'`` (``"EW"``/``"NS"``/``"max"``).
        :param params: Extra keyword arguments forwarded to
            :meth:`compute_pair_weights` (e.g. ``combine``, ``sharpness``).
        :returns: A :class:`plotly.graph_objects.Figure`.
        """
        import plotly.graph_objects as go

        modes = modes or ["uniform", "relative_temporal", "sigmoid", "quality"]
        dts = [float(p.pa_dt_days) for p in self.pairs]
        keys = [p.pa_key for p in self.pairs]

        fig = go.Figure()
        for mode in modes:
            w = self.compute_pair_weights(mode, direction=direction, **params)
            fig.add_trace(
                go.Scatter(
                    x=dts,
                    y=w,
                    mode="markers",
                    name=mode,
                    text=keys,
                    hovertemplate="mode="
                    + mode
                    + "<br>pair=%{text}<br>Δt=%{x:.0f} d<br>weight=%{y:.3f}<extra></extra>",
                )
            )
        fig.update_layout(
            title=f"TIO pair weights — '{self.inversion_name}'",
            xaxis_title="Temporal baseline Δt (days)",
            yaxis_title="weight",
            yaxis_range=[-0.02, 1.02],
            template="plotly_white",
        )
        return fig

    def _weights_frame(self, w_ew: list[float], w_ns: list[float]):
        """Assemble the weights frame both plotting backends consume.

        The hover metrics come from the memoised :meth:`_pair_quality_metrics`,
        so building a frame costs no file reads after the first call.
        """
        ew_nmads, ns_nmads, ccs, dts = self._pair_quality_metrics()
        return weights_frame(
            [p.pa_key for p in self.pairs],
            dts,
            w_ew,
            w_ns,
            nmad_ew=ew_nmads,
            nmad_ns=ns_nmads,
            cc=ccs,
            corr_direction=[
                str(getattr(p, "pa_direction", "")).capitalize() for p in self.pairs
            ],
            sensor=[_pair_sensor_label(p) for p in self.pairs],
        )

    def _stash_weight_params(self, weight_mode: str, **params) -> dict:
        """Write :attr:`_last_weights_params` — the single stash for the explorer.

        Exactly :attr:`_WEIGHT_PARAM_KEYS`, no more and no less, so
        ``write_liste_couple(**params)`` and ``prepare_inversion(**params)`` are
        both legal splats.  Values are coerced to plain Python scalars here so
        the dict is JSON-safe by construction, rather than needing a custom
        encoder at the point it is written to the run-parameters file.

        :returns: The stashed dict (also assigned to ``self``).
        """

        def _scalar(value):
            if isinstance(value, bool) or value is None or isinstance(value, str):
                return value
            if isinstance(value, dict):
                # sensor_weights: sorted so the stash (and the JSON trace and
                # the figure stem) has one spelling; {} collapses to None so
                # "no sensor weighting" has one representation too.
                return {str(k): float(v) for k, v in sorted(value.items())} or None
            if isinstance(value, (list, tuple)):
                return tuple(float(v) for v in value)
            return float(value)

        stash = {"weight_mode": str(weight_mode)}
        for key in self._WEIGHT_PARAM_KEYS:
            if key == "weight_mode":
                continue
            stash[key] = _scalar(params.get(key))
        self._last_weights_params = stash
        return stash

    def _compute_stashed_weights(self) -> dict[str, list[float]]:
        """Compute both directions' weights **from the stash**, not the widgets.

        Reading the stash rather than the controls is what makes
        ``inv._last_weights_params`` and ``inv._last_weights`` unable to
        disagree: the vectors become a pure function of the dict that was just
        written.  It also means

        .. code-block:: python

            inv.prepare_inversion(**inv._last_weights_params)

        recomputes byte-identical weights *and* takes the explicit-``weight_mode``
        branch, so the provenance question never arises.
        """
        params = dict(self._last_weights_params or {})
        mode = params.pop("weight_mode", "uniform")
        w_ew = self.compute_pair_weights(mode, direction="EW", **params)
        w_ns = self.compute_pair_weights(mode, direction="NS", **params)
        self._last_weights = {"EW": w_ew, "NS": w_ns}
        return self._last_weights

    def save_weights_figure(
        self,
        *,
        frame=None,
        formats: str | list[str] | tuple[str, ...] = ("html", "png"),
        stem: str | None = None,
        subdir: str = "inversion",
        title: str = "",
        dpi: int = 300,
        figsize: tuple[float, float] | None = None,
        plotlyjs: bool | str = True,
        overwrite: bool = True,
        **view_kwargs,
    ) -> dict:
        """Save the weight-vs-Δt figure for this inversion.

        Routes to ``<project>/<pzone>/figures/<subdir>/`` on a new-layout
        project.  On a **legacy-layout** project it falls back to the
        project-wide ``figures_<project>/<subdir>/`` with a warning, because
        ``pz_dir(pz, PZ_KIND_FIGURES)`` discards the pzone name entirely there.

        The ``inversion/`` folder need not exist — it is created at write time.
        No ``PZ_KIND_*`` constant is added for it: those name the seven
        *pzone* subdirectories, and this is a subdirectory of ``figures/``.

        Writes the figure twice: a self-contained interactive ``.html`` (plotly,
        opens with no network access) and a publication-quality
        ``.png``/``.jpg``/``.pdf``/``.svg`` (matplotlib).  No ``kaleido`` needed.

        :param frame: Weights frame to draw.  ``None`` rebuilds it from
            :attr:`_last_weights`, or from freshly computed uniform weights when
            the explorer has never run.
        :param formats: Any of ``"html"``, ``"png"``, ``"jpg"``, ``"pdf"``, ``"svg"``.
        :param stem: File stem; when omitted a deterministic one is built from
            the pzone, inversion name and weighting parameters — so re-running
            refreshes the same files instead of piling up copies.
        :param subdir: Subdirectory under the figures folder.
        :param title: Figure title, applied to both backends.
        :param dpi: Raster resolution for the matplotlib output.
        :param figsize: Matplotlib figure size.
        :param plotlyjs: ``True`` inlines plotly.js (offline-capable, ~3 MB);
            ``"cdn"`` gives a small file needing a network connection.
        :param overwrite: Replace a file of the same name (default).  ``False``
            appends ``_01``, ``_02``… instead.
        :param view_kwargs: Figure options (``directions``, ``height``,
            ``alpha``, ``markersize``), filtered per backend.
        :returns: ``{format: Path}`` for every file written.
        """
        from geomulticorr.core.session import PZ_KIND_FIGURES
        from geomulticorr.utils._weights_export import (
            save_weights_figure,
            weights_figure_stem,
        )

        params = dict(getattr(self, "_last_weights_params", None) or {})
        if frame is None:
            weights = getattr(self, "_last_weights", None)
            if weights is None:
                self._stash_weight_params(
                    params.pop("weight_mode", "uniform"), **params
                )
                weights = self._compute_stashed_weights()
                params = dict(self._last_weights_params)
            frame = self._weights_frame(weights["EW"], weights["NS"])

        pz = getattr(self, "pzone_name", "") or ""
        if self.session._legacy_layout:
            logger.warning(
                f"pz_name={pz!r} ignored for legacy-layout session; "
                "using project-wide figures folder"
            )
            out_dir = self.session.path_figures / subdir
        else:
            out_dir = self.session.pz_dir(pz, PZ_KIND_FIGURES) / subdir

        if stem is None:
            stem = weights_figure_stem(
                inversion_name=self.inversion_name,
                pz_name=pz,
                **{k: v for k, v in params.items() if k != "weight_mode"},
                weight_mode=params.get("weight_mode", ""),
            )

        paths = save_weights_figure(
            frame,
            out_dir,
            formats=formats,
            stem=stem,
            title=title,
            dpi=dpi,
            figsize=figsize,
            plotlyjs=plotlyjs,
            view_kwargs=view_kwargs,
            overwrite=overwrite,
        )
        logger.success(f"Saved weights figure to {out_dir} ({', '.join(paths)}).")
        return paths

    def explore_weights(
        self,
        weight_mode: str = "quality",
        *,
        interactive: bool = True,
        savefig: bool = True,
        formats: str | tuple[str, ...] = ("html", "png"),
        **defaults,
    ):
        """Interactive Plotly + ipywidgets tool to tune and preview pair weights.

        Renders a live scatter of **weight vs Δt** with one point per pair **per
        direction** (EW circles + NS diamonds). Sliders/dropdowns recompute the
        weights on every change, and only the controls that affect the selected
        mode are shown.

        Every control change writes one parameters dict, mirroring
        ``Session.explore_pairs_strategy``'s ``_last_pairs_params``::

            inv.explore_weights()                             # tune interactively
            inv.prepare_inversion(**inv._last_weights_params) # commit

        Two pieces of state, deliberately kept apart: ``_last_weights_params``
        holds the **parameters** you replay, ``_last_weights`` holds the
        **computed** ``{"EW": [...], "NS": [...]}`` vectors you consume. The
        vectors are computed *from* the dict, so the two cannot disagree.
        Writing the vectors directly still works::

            inv.write_liste_couple(weights=inv._last_weights)

        Requires plotly and ipywidgets when *interactive*; the headless path
        imports neither.

        :param weight_mode: Initial mode selected in the dropdown.
        :param interactive: ``False`` returns ``(frame, fig)`` — the weights
            frame and a built-but-never-displayed plotly figure — importing no
            ipywidgets and needing no display, so it works from scripts and
            batch jobs.
        :param savefig: Headless mode only: write the figure to
            ``<pzone>/figures/inversion/``. Ignored when *interactive* (which has
            a **Save figure** button instead).
        :param formats: Formats for that headless save.
        :param defaults: Initial values for any control — see
            :attr:`_WEIGHTS_EXPLORER_DEFAULTS`. An unknown key raises
            ``TypeError`` rather than being silently ignored.
        :returns: An ``ipywidgets.VBox``, or ``(frame, fig)`` when not
            *interactive*.
        :raises TypeError: On an unrecognised *defaults* key.
        """
        unknown = sorted(set(defaults) - set(self._WEIGHTS_EXPLORER_DEFAULTS))
        if unknown:
            raise TypeError(
                f"explore_weights() got unexpected keyword argument(s) {unknown}. "
                f"Accepted: {list(self._WEIGHTS_EXPLORER_DEFAULTS)}."
            )

        from geomulticorr.utils._weights_plotly import figure_weights

        initial = {
            "combine": defaults.get("combine", "geomean"),
            "alpha": defaults.get("alpha", 1 / 3),
            "beta": defaults.get("beta", 1 / 3),
            "gamma": defaults.get("gamma", 1 / 3),
            "cc_gamma": defaults.get("cc_gamma", 1.0),
            "sharpness": defaults.get("sharpness", 5.0),
            "slope": defaults.get("slope", 2.0),
            "min_weight": defaults.get("min_weight", 0.1),
            "w_min": defaults.get("w_min", 0.0),
            "invert": defaults.get("invert", False),
            "dt_range": defaults.get("dt_range", None),
            "sensor_weights": _validate_sensor_weights(defaults.get("sensor_weights")),
        }

        def _title_for(mode: str, combine: str) -> str:
            label = (
                f"{mode}:{combine}" if mode in ("quality", "quality_spatial") else mode
            )
            return f"TIO pair weights — '{self.inversion_name}' [{label}]"

        # ── headless path: results only, no widgets, no display ──
        if not interactive:
            self._stash_weight_params(weight_mode, **initial)
            weights = self._compute_stashed_weights()
            frame = self._weights_frame(weights["EW"], weights["NS"])
            direction = defaults.get("direction", "both")
            title = _title_for(weight_mode, initial["combine"])
            fig = figure_weights(frame, title=title, directions=direction)

            if savefig and len(frame):
                self.save_weights_figure(
                    frame=frame,
                    formats=formats,
                    title=title,
                    directions=direction,
                )
            elif savefig:
                logger.warning("No pairs to plot — nothing saved.")
            return frame, fig

        import ipywidgets as widgets
        from IPython.display import display as _ipy_display

        from geomulticorr.utils._pairs_export import FIGURE_FORMATS
        from geomulticorr.utils._weights_frame import (
            format_sensor_weights,
            parse_sensor_weights,
        )

        # ── controls ──
        c_mode = widgets.Dropdown(
            options=[
                "uniform",
                "temporal",
                "relative_temporal",
                "sigmoid",
                "parametric",
                "quality",
                "quality_spatial",
            ],
            value=weight_mode,
            description="mode",
        )
        c_dir = widgets.Dropdown(
            options=["both", "EW", "NS"],
            value=defaults.get("direction", "both"),
            description="direction",
        )
        c_combine = widgets.Dropdown(
            options=["geomean", "wmean", "product"],
            value=initial["combine"],
            description="combine",
        )
        c_alpha = widgets.FloatSlider(
            value=initial["alpha"], min=0, max=1, step=0.05, description="α nmad"
        )
        c_beta = widgets.FloatSlider(
            value=initial["beta"], min=0, max=1, step=0.05, description="β cc"
        )
        c_gamma = widgets.FloatSlider(
            value=initial["gamma"], min=0, max=1, step=0.05, description="γ dt"
        )
        c_ccg = widgets.FloatSlider(
            value=initial["cc_gamma"],
            min=0.1,
            max=3.0,
            step=0.1,
            description="cc_gamma",
        )
        c_sharp = widgets.FloatSlider(
            value=initial["sharpness"], min=1, max=12, step=0.5, description="sharpness"
        )
        c_slope = widgets.FloatSlider(
            value=initial["slope"], min=0.5, max=5, step=0.1, description="slope"
        )
        c_minw = widgets.FloatSlider(
            value=initial["min_weight"],
            min=0,
            max=1,
            step=0.05,
            description="min_weight",
        )
        c_wmin = widgets.FloatSlider(
            value=initial["w_min"], min=0, max=0.9, step=0.05, description="w_min"
        )
        c_invert = widgets.Checkbox(value=initial["invert"], description="invert")
        # sensor factors as text ("spot=0.5, planetscope=1"): the semantics are
        # substring *groups*, which one slider per raw sensor name could not
        # express, and a fixed control set keeps the layout stable. Parsed in a
        # try below — a bad token writes a red status line and keeps the last
        # good value, like the Δt fields of the pairing explorer.
        c_sensors = widgets.Text(
            value=format_sensor_weights(initial["sensor_weights"]),
            description="sensor w",
            placeholder="spot=0.5, planetscope=1",
            continuous_update=False,
            style={"description_width": "initial"},
        )
        # save row — the file name is derived from the weighting parameters, so
        # the only choice left is which formats to write.
        c_formats = widgets.SelectMultiple(
            options=list(FIGURE_FORMATS),
            value=("html", "png"),
            rows=len(FIGURE_FORMATS),
            description="formats",
        )
        b_save = widgets.Button(description="Save figure", icon="save")

        # map control name -> widget, for show/hide
        tunables = {
            "combine": c_combine,
            "alpha": c_alpha,
            "beta": c_beta,
            "gamma": c_gamma,
            "cc_gamma": c_ccg,
            "sharpness": c_sharp,
            "slope": c_slope,
            "min_weight": c_minw,
            "w_min": c_wmin,
            "invert": c_invert,
        }

        plot_out = widgets.Output()
        summary = widgets.HTML()
        status = widgets.HTML()
        state: dict = {"syncing": False, "sensor_weights": initial["sensor_weights"]}

        def _apply_visibility():
            """Show only the controls the current mode actually uses."""
            relevant = relevant_weight_keys(c_mode.value, c_combine.value)
            for name, w in tunables.items():
                w.layout.display = None if name in relevant else "none"

        def _read_sensor_weights():
            """The Text field, parsed; on a bad token keep the last good value."""
            try:
                parsed = parse_sensor_weights(c_sensors.value)
            except ValueError as exc:
                status.value = f"<span style='color:#c33'>✘ sensor w: {exc}</span>"
                return state.get("sensor_weights")
            state["sensor_weights"] = parsed
            return parsed

        def _stash():
            self._stash_weight_params(
                c_mode.value,
                combine=c_combine.value,
                alpha=c_alpha.value,
                beta=c_beta.value,
                gamma=c_gamma.value,
                cc_gamma=c_ccg.value,
                sharpness=c_sharp.value,
                slope=c_slope.value,
                min_weight=c_minw.value,
                w_min=c_wmin.value,
                invert=c_invert.value,
                dt_range=initial["dt_range"],
                sensor_weights=_read_sensor_weights(),
            )

        def _fig_title() -> str:
            return _title_for(c_mode.value, c_combine.value)

        # A plain ``go.Figure`` redrawn inside an ``Output`` is used instead of a
        # ``go.FigureWidget``: since plotly 6 the latter is an *anywidget*, whose
        # front-end JS is not bundled with the VSCode Jupyter extension and often
        # fails to load ("No version of module anywidget is registered"). Core
        # ipywidgets + the built-in plotly renderer work everywhere, offline.
        def _draw():
            fig = figure_weights(
                state["frame"], title=_fig_title(), directions=c_dir.value
            )
            with plot_out:
                plot_out.clear_output(wait=True)
                _ipy_display(fig)

        def _render_summary():
            summary.value = format_weights_summary(
                weights_stats(
                    state["frame"], weight_mode=c_mode.value, combine=c_combine.value
                )
            )

        def _update(_change=None):
            """Weighting change — re-stash, recompute, then redraw."""
            if state.get("syncing"):
                return
            _apply_visibility()
            _stash()
            weights = self._compute_stashed_weights()
            state["frame"] = self._weights_frame(weights["EW"], weights["NS"])
            _draw()
            _render_summary()

        def _redraw(_change=None):
            """View-only change — reuse the cached weights, never recompute."""
            if state.get("syncing"):
                return
            _draw()

        def _on_save(_button):
            # Never let this raise: an uncaught exception in a widget callback
            # only reaches the kernel log, which VSCode usually hides.
            b_save.disabled = True
            status.value = "<i>saving…</i>"
            try:
                paths = self.save_weights_figure(
                    frame=state["frame"],
                    formats=tuple(c_formats.value) or ("html",),
                    title=_fig_title(),
                    directions=c_dir.value,
                )
                names = " ".join(f"<code>{p.name}</code>" for p in paths.values())
                folder = next(iter(paths.values())).parent
                status.value = (
                    f"<span style='color:#2a7'>✔ saved to</span> "
                    f"<code>{folder}</code><br>{names}"
                )
            except Exception as exc:
                logger.error(f"save_weights_figure failed: {exc!r}")
                status.value = (
                    f"<span style='color:#c33'>✘ save failed — "
                    f"{type(exc).__name__}: {exc}</span>"
                )
            finally:
                b_save.disabled = False

        for c in (c_mode, *tunables.values(), c_sensors):
            c.observe(_update, names="value")
        c_dir.observe(_redraw, names="value")
        b_save.on_click(_on_save)

        _update()

        row1 = widgets.HBox([c_mode, c_dir, c_combine, c_invert, c_sensors])
        row2 = widgets.HBox([c_alpha, c_beta, c_gamma, c_ccg])
        row3 = widgets.HBox([c_sharp, c_slope, c_minw, c_wmin])
        row4 = widgets.HBox([c_formats, b_save])
        return widgets.VBox([row1, row2, row3, plot_out, summary, status, row4])

    def write_input_tio(self, solver: TIOConfig | None = None) -> None:
        """Write the ``input_tio`` parameter file to both inversion directories.

        Content is rendered from *solver* (a
        :class:`~geomulticorr.inversion.pytio.TIOConfig`; ``None`` means the
        configuration already on ``self.solver``) by :func:`_build_input_tio_text`.
        The resolved configuration is stored back on ``self.solver`` so the
        run-parameters trace records what was actually written. The file is
        written to ``inverse_EW/input_tio`` and ``inverse_NS/input_tio`` and
        marked executable.

        :param solver: Solver settings to render; ``None`` keeps ``self.solver``.
        :type solver: TIOConfig or None
        """
        if solver is not None:
            self.solver = _coerce_solver(solver)
        cfg = getattr(self, "solver", None) or TIOConfig()
        self.solver = cfg
        content = _build_input_tio_text(solver=cfg)
        for direction in self._DIRECTIONS:
            p = self.inversion_dir / f"inverse_{direction}" / "input_tio"
            p.write_text(content)
            self._make_executable(p)

    def _warn_if_weights_are_ignored(
        self, *, explicit: bool, weight_mode: str | None, sensor_weights=None
    ) -> None:
        """Say so when non-trivial weights are written but the solver will not read them.

        The Fortran reads ``liste_couple``'s third column only under
        ``iponder=2`` (``TIOConfig(weight_mode="file")``); the Python backend
        mirrors that. Silently writing weights that go nowhere is exactly the
        defect this replaced, so the mismatch is announced rather than allowed.
        """
        cfg = getattr(self, "solver", None) or TIOConfig()
        if cfg.weights_applied_by_solver:
            return
        if explicit or sensor_weights or (weight_mode not in (None, "uniform")):
            logger.warning(
                f"Pair weights are written to liste_couple but the solver will NOT "
                f"read them (TIOConfig.weight_mode={cfg.weight_mode!r} → input_tio "
                f"iponder={cfg.iponder}). Pass solver=TIOConfig(weight_mode='file') "
                "to prepare_inversion() to apply them."
            )

    def write_launch_script(
        self,
        cluster: str | None = None,
        nodes: int = 1,
        cores: int = 8,
        walltime: str = "12:00:00",
    ) -> None:
        """Write bash launch scripts to ``inverse_EW/`` and ``inverse_NS/``.

        When *cluster* is ``None``, produces a plain bash script with the
        locally resolved binary paths and no scheduler headers.  When
        *cluster* is ``'isterre'`` or ``'gricad'``, prepends OAR headers
        via :func:`~geomulticorr.utils.hpc_tools.oar_header` and uses bare
        binary names (resolved via the cluster ``PATH`` after module load).

        Scripts are named ``launch_TIO_inv_{EW|NS}.sh`` and marked executable.

        :param cluster: Execution target — ``None`` for local execution,
            ``'isterre'`` or ``'gricad'`` for OAR-managed HPC clusters.
        :type cluster: str or None
        :param nodes: Number of compute nodes to request (OAR only).
        :type nodes: int
        :param cores: Number of CPU cores per node (OAR only).
        :type cores: int
        :param walltime: Maximum wall-clock time in ``HH:MM:SS`` (OAR only).
        :type walltime: str

        Example
        -------
        .. code-block:: python

            inv.write_launch_script()                    # local
            inv.write_launch_script(cluster="gricad",
                                    cores=16,
                                    walltime="06:00:00") # HPC
        """
        validate_cluster(cluster)

        invers_pixel_bin = self.invers_pixel_omp_bin
        lect_depl_bin = self.lect_depl_cumule_lin_bin
        if invers_pixel_bin is None or lect_depl_bin is None:
            if cluster is not None:
                raise RuntimeError(
                    f"write_launch_script(cluster={cluster!r}) needs the Fortran binaries, "
                    "but none were found — pass tio_binaries_dir= to TIOInversion(), or "
                    "run the inversion in-process with launch(mode='python')."
                )
            # Local Fortran launch scripts are a convenience; the in-process
            # backend does not need them, so skip rather than fail the prepare.
            logger.info(
                "Fortran binaries not configured — no launch script written; "
                "use launch(mode='python')."
            )
            self.cluster = "local"
            self._last_launch = {
                "cluster": "local",
                "nodes": int(nodes),
                "cores": int(cores),
                "walltime": walltime,
                "script": None,
            }
            return

        width, height = self.raster_shape
        n_images = len(self.image_dates)
        for direction in self._DIRECTIONS:
            inv_dir = self.inversion_dir / f"inverse_{direction}"
            content = _build_launch_script(
                inv_dir,
                width,
                height,
                n_images,
                invers_pixel_bin=invers_pixel_bin,
                lect_depl_bin=lect_depl_bin,
                nodes=nodes,
                cores=cores,
                walltime=walltime,
                cluster=cluster,
            )
            p = inv_dir / f"launch_TIO_inv_{direction}.sh"
            p.write_text(content)
            self._make_executable(p)
            mode = "local" if cluster is None else cluster
            logger.info(f"Launch script written [{mode}]: {p.name}")

        # Remember which cluster profile the scripts on disk were written
        # for, so launch() can catch a mode mismatch instead of failing at
        # `oarsub` time with a script that has the wrong (or no) header.
        self.cluster = "local" if cluster is None else cluster
        self._last_launch = {
            "cluster": self.cluster,
            "nodes": int(nodes),
            "cores": int(cores),
            "walltime": walltime,
        }

    # ── Orchestration ─────────────────────────────────────────────────────────

    def filter_pairs_by_nmad(
        self,
        threshold: float = 0.7,
        correction_name: str | None = None,
    ) -> tuple[list, list]:
        """Remove pairs whose NMAD exceeds *threshold* from ``self.pairs``.

        Reads each pair's stats JSON at ``pair.pa_stats_path``.  When
        *correction_name* is given, that named section of ``correction_stats``
        is used; when *correction_name* is ``None`` the canonical
        ``final_corrected_stats`` section (the fully-corrected field) is used.
        Falls back to ``raw_corr_stats`` when no corrected stats are available.
        Pairs whose stats file is missing are retained with a warning so the
        inversion is not silently broken.

        ``self.pairs`` is updated in-place and the :attr:`image_dates` cache
        is cleared so the date list reflects the filtered pair set.

        :param threshold: Maximum NMAD in metres.  ``max(nmad_EW, nmad_NS)``
            is compared against this value.
        :type threshold: float
        :param correction_name: Key inside ``correction_stats`` to read.
            When ``None``, the ``final_corrected_stats`` section is used.
        :type correction_name: str or None
        :returns: Two lists — ``(good, bad)`` — pairs retained and pairs removed.
        :rtype: tuple[list, list]

        Example
        -------
        .. code-block:: python

            good, bad = inv.filter_pairs_by_nmad(threshold=0.5)
            print(f"Kept {len(good)}, removed {len(bad)} pairs")
        """

        good: list = []
        bad: list = []
        no_stats: list[str] = []

        for pair in self.pairs:
            try:
                stats = load_pair_stats(pair)
            except FileNotFoundError:
                no_stats.append(pair.pa_key)
                good.append(pair)
                continue

            nmad_ew = nmad_ns = float("nan")

            if correction_name:
                section = stats.get("correction_stats", {}).get(correction_name, {})
            else:
                section = stats.get("final_corrected_stats", {})
            if section:
                nmad_ew = section.get("ew", {}).get("nmad", float("nan"))
                nmad_ns = section.get("ns", {}).get("nmad", float("nan"))

            if math.isnan(nmad_ew) and math.isnan(nmad_ns):
                raw = stats.get("raw_corr_stats", {})
                nmad_ew = raw.get("ew", {}).get("nmad", float("nan"))
                nmad_ns = raw.get("ns", {}).get("nmad", float("nan"))

            nmad_max = max(
                nmad_ew if not math.isnan(nmad_ew) else 0.0,
                nmad_ns if not math.isnan(nmad_ns) else 0.0,
            )
            if nmad_max <= threshold:
                good.append(pair)
            else:
                bad.append(pair)

        if no_stats:
            logger.warning(
                f"[NMAD filter] no stats for {len(no_stats)} pair(s), kept: "
                f"{first_items(no_stats)}"
            )
        self.pairs = good
        self._image_dates = None
        # per-pair metrics are indexed positionally against self.pairs
        self._quality_metrics = None
        self._last_nmad_filter = {
            "threshold": float(threshold),
            "correction_name": correction_name,
            "kept": len(good),
            "removed": len(bad),
        }

        if bad:
            logger.info(
                f"@GMC TIO ── NMAD filter (≤{threshold} m): "
                f"kept {len(good)}, removed {len(bad)} pair(s)"
            )
        else:
            logger.info(
                f"@GMC TIO ── NMAD filter: all {len(good)} pairs within threshold"
            )
        return good, bad

    def write_run_parameters(
        self,
        weight_mode: str,
        combine: str | None,
        weight_source: str,
        weight_params: dict,
        weights: dict[str, list[float]],
    ) -> dict[str, Path]:
        """Write one self-contained run-parameters JSON per direction.

        Lands beside that direction's TIO inputs, as
        ``inverse_EW/inverse_EW_parameters.json`` and the NS twin.
        ``setup_directories`` already created both folders.

        The files record the *recipe*, not the results: the weighting parameters
        in full (so ``write_liste_couple(**params)`` reproduces the run), the
        solver configuration (``TIOConfig.to_dict()``, with whether the solver
        will read the weights at all), the pair-network components, the filter
        pipeline, the NMAD threshold and the launch profile. The per-pair
        weights and the acquisition dates are deliberately left out — each
        already sits in the same folder, and a second copy would only be
        somewhere for the two to disagree.

        What makes the two files genuinely differ is ``direction`` and the
        weight ``summary``, computed from *that* direction's vector. For
        date-based modes the two summaries coincide, which is itself informative.

        :returns: ``{direction: Path}`` for the files written.
        """
        from geomulticorr.inversion._run_parameters import (
            build_run_parameters,
            write_run_parameters,
        )

        try:
            raster_shape = self.raster_shape
        except Exception as exc:  # a missing raster must not abort the trace
            logger.warning(f"[run parameters] raster shape unavailable: {exc}")
            raster_shape = None

        cfg = getattr(self, "solver", None) or TIOConfig()
        solver_doc = {
            **cfg.to_dict(),
            "iponder": cfg.iponder,
            "weights_applied_by_solver": cfg.weights_applied_by_solver,
        }

        written: dict[str, Path] = {}
        for direction in self._DIRECTIONS:
            document = build_run_parameters(
                direction=direction,
                inversion_name=self.inversion_name,
                pzone=getattr(self, "pzone_name", "") or "",
                inversion_dir=self.inversion_dir,
                raster_shape=raster_shape,
                pair_keys=[p.pa_key for p in self.pairs],
                n_images=len(self.image_dates),
                weight_mode=weight_mode,
                combine=combine,
                weight_source=weight_source,
                weight_params=weight_params,
                relevant_params=sorted(
                    relevant_weight_keys(
                        weight_mode,
                        combine,
                        sensor_weights=(weight_params or {}).get("sensor_weights"),
                    )
                ),
                weight_summary=weight_summary(
                    weights.get(direction, []) if weights else []
                ),
                filter_pipeline=self.filter_pipeline,
                nmad_filter=getattr(self, "_last_nmad_filter", None),
                launch=getattr(self, "_last_launch", None),
                solver=solver_doc,
                network=getattr(self, "_last_network", None),
            )
            path = (
                self.inversion_dir
                / f"inverse_{direction}"
                / f"inverse_{direction}_parameters.json"
            )
            written[direction] = write_run_parameters(path, document)
        return written

    @gmc_profile("gmc.tio.prepare_inversion", memprof=True)
    def prepare_inversion(
        self,
        weight_mode: str | None = None,
        slope: float = 2.0,
        min_weight: float = 0.1,
        dt_range: tuple[float, float] | None = None,
        sharpness: float = 5.0,
        w_min: float = 0.0,
        invert: bool = False,
        combine: str = "geomean",
        alpha: float = 1.0 / 3.0,
        beta: float = 1.0 / 3.0,
        gamma: float = 1.0 / 3.0,
        cc_gamma: float = 1.0,
        sensor_weights: dict[str, float] | None = None,
        weights: list[float] | dict | None = None,
        sync_geodb: bool = True,
        cluster: str | None = None,
        nodes: int = 1,
        cores: int = 8,
        walltime: str = "12:00:00",
        overwrite: bool = False,
        print_summary: bool = True,
        verbose: bool = False,
        solver: TIOConfig | None = None,
    ) -> None:
        """Run the full TIO preparation pipeline.

        Executes these steps in order:

        1. Create the directory tree via :meth:`setup_directories`.
        2. Write ``binary/File_info.rsc`` via :meth:`write_file_info_rsc`.
        3. For each pair: filter → save corrected TIFFs → convert to ENVI
           binary → create symlinks in ``LN_DATA/``.
        4. Write ``liste_image``, ``liste_image_inv``, ``liste_couple``,
           ``input_tio`` (rendered from *solver*), and bash launch scripts.
        5. Write ``inverse_{EW,NS}/inverse_{EW,NS}_parameters.json`` — the
           run-parameters trace (see :meth:`write_run_parameters`). A failure
           here is logged, never raised: it must not cost an otherwise fully
           prepared inversion.

        After :meth:`prepare_inversion` completes, call :meth:`launch` to start
        the inversion — ``launch(mode="python")`` runs it in-process with the
        same *solver* settings and needs no Fortran binaries.

        The pair weights only reach the least squares when
        ``solver.weight_mode == "file"`` (the default): that is the
        ``input_tio`` line the Fortran consults before reading ``liste_couple``'s
        third column, and the Python backend follows it. Any other mode logs a
        warning if non-uniform weights were requested.

        :param weight_mode: Pair weighting strategy passed to
            :meth:`write_liste_couple`.  One of ``'uniform'``, ``'temporal'``,
            ``'relative_temporal'``, ``'sigmoid'``, ``'parametric'`` or
            ``'quality'``.  ``None`` (default) computes ``'uniform'``; when
            *weights* are supplied the recorded mode comes from
            :meth:`explore_weights` (or ``'explicit'``).
        :type weight_mode: str | None
        :param slope: Power exponent for ``'parametric'`` weighting.
        :type slope: float
        :param min_weight: Minimum weight floor for ``'parametric'`` mode.
        :type min_weight: float
        :param dt_range: ``(min_days, max_days)`` normalisation bounds for
            ``'relative_temporal'`` and ``'sigmoid'``.  Derived from the
            actual pairs when ``None``.
        :type dt_range: tuple[float, float] or None
        :param sharpness: Sigmoid steepness for ``'sigmoid'`` mode.
        :type sharpness: float
        :param w_min: Global minimum weight floor (all modes except
            ``'uniform'`` and ``'parametric'``).  See
            :meth:`write_liste_couple` for details.
        :type w_min: float
        :param invert: Reverse weighting direction for ``'relative_temporal'``,
            ``'sigmoid'`` and the Δt term of ``'quality'`` so longer Δt pairs
            receive higher weight.
        :type invert: bool
        :param combine: Combination method for ``'quality'`` mode
            (``'geomean'``, ``'wmean'``, ``'product'``).
        :param alpha: ``'quality'`` NMAD-term weight (``'wmean'``).
        :param beta: ``'quality'`` CC-term weight (``'wmean'``).
        :param gamma: ``'quality'`` Δt-term weight (``'wmean'``).
        :param cc_gamma: Exponent on the CC sub-weight in ``'quality'``.
        :param sensor_weights: Optional ``{sensor: factor}`` multiplied into the
            mode weights per sensor, e.g. ``{"spot": 1.0, "planetscope": 0.5}``
            (see :meth:`compute_pair_weights`). Note that in a **disconnected**
            network (no cross-sensor pair) this cannot fix the offset between
            the sensors' sub-series — it only chooses which one bends.
        :param weights: Optional precomputed weight vector (e.g. from
            :meth:`explore_weights`); bypasses mode math when given.
        :param sync_geodb: Persist per-pair weights to the stats JSON and sync
            ``pa_weight``/``pa_weight_mode`` to the Pairs layer (default ``True``).
        :param cluster: Cluster target for the launch script — ``None``
            (local), ``'isterre'``, or ``'gricad'``.
        :type cluster: str or None
        :param nodes: Number of compute nodes (OAR, cluster mode only).
        :type nodes: int
        :param cores: CPU cores per node (OAR, cluster mode only).
        :type cores: int
        :param walltime: Maximum job duration ``HH:MM:SS`` (OAR only).
        :type walltime: str
        :param overwrite: When ``True``, re-process pairs even if their
            binary files already exist.
        :type overwrite: bool
        :param print_summary: Print a rich summary table of per-pair export
            status once the loop completes (default ``True``).
        :type print_summary: bool
        :param verbose: If ``True``, keep the per-pair export messages
            :meth:`export_pair_to_binary` emits. The default ``False`` prints one
            header describing the whole run instead, so the progress bar stays
            readable across hundreds of pairs. Warnings and errors are unaffected.
        :type verbose: bool
        :param solver: The solver settings, a
            :class:`~geomulticorr.inversion.pytio.TIOConfig` (smoothing
            ``gamma``, robust ``reweight_iterations``, ``weight_mode``…).
            ``None`` means the defaults; ``TIOConfig.legacy()`` reproduces the
            block earlier releases hard-coded. Stored on ``self.solver`` and
            recorded in the run-parameters trace.
        :type solver: TIOConfig or None

        Example
        -------
        .. code-block:: python

            inv.prepare_inversion(
                weight_mode="sigmoid",
                dt_range=(300, 400),
                sharpness=8,
                w_min=0.2,
                invert=True,
                solver=TIOConfig(gamma=0.01, reweight_iterations=2),
            )
            inv.launch(mode="local")
        """
        validate_cluster(cluster)
        if solver is not None:
            self.solver = _coerce_solver(solver)
        elif getattr(self, "solver", None) is None:
            self.solver = TIOConfig()

        mode = "local" if cluster is None else cluster

        # One header for the whole run, announced *before* the work rather than
        # after it, in place of one export message per pair.
        logger.info(
            f"TIO ── preparing '{self.inversion_name}' — "
            f"{len(self.pairs)} pair(s), {len(self.image_dates)} image(s)"
        )
        logger.settings(
            "Pair weighting: "
            f"{weight_mode or ('explicit' if weights is not None else 'uniform')}"
            f" | Solver: weight_mode={self.solver.weight_mode!r} (input_tio iponder="
            f"{self.solver.iponder}), gamma={self.solver.gamma:g}, scheme={self.solver.scheme}, "
            f"reweight_iterations={self.solver.reweight_iterations}"
            f" | Launch: {mode}"
            + (
                ""
                if cluster is None
                else f" ({nodes} node(s), {cores} core(s), walltime {walltime})"
            )
        )

        # The inversion measures only what a pair links. Say so *before* the
        # export loop when the network is in pieces — the solver will not.
        components = self.network_components()
        self._last_network = {"n_components": len(components), "components": components}
        if len(components) > 1:
            logger.warning(
                f"TIO ── the pair network has {len(components)} disconnected components: "
                f"{self._describe_components(components)}. No pair links them, so the "
                f"relative displacement between the components is not measured: the "
                f"solver decides the {len(components) - 1} offset(s) from the smoothing "
                "prior alone, and any rate disagreement between them is absorbed at the "
                "bridge intervals (a spike-and-return at the minority dates). Invert each "
                "component separately and fuse (geomulticorr.inversion.fusion), or add "
                "pairs that cross the gap."
            )
        else:
            logger.settings(
                f"Pair network: 1 connected component "
                f"[{','.join(components[0]['sensors']) or '?'}]"
                if components
                else "Pair network: no pairs"
            )

        self.setup_directories()
        self.write_file_info_rsc()

        summary_rows: list[tuple[str, str]] = []
        with BatchProgress(
            len(self.pairs),
            description="prepare_inversion",
            verbose=verbose,
        ) as bar:
            for pair in bar.track(self.pairs, key=lambda p: p.pa_key):
                stem = self._pair_bin_stem(pair)
                ew_bin = self.inversion_dir / "binary" / f"{stem}_EW"
                ns_bin = self.inversion_dir / "binary" / f"{stem}_NS"
                skipped = (not overwrite) and ew_bin.exists() and ns_bin.exists()

                self.export_pair_to_binary(pair, overwrite=overwrite)
                self._create_symlinks(pair)

                summary_rows.append(
                    (pair.pa_key, "skipped" if skipped else "[green]exported[/green]")
                )

        print_tio_export_summary(summary_rows, print_summary=print_summary)

        self.write_liste_image()
        self.write_liste_image_inv()
        weight_params = dict(
            weight_mode=weight_mode,
            slope=slope,
            min_weight=min_weight,
            dt_range=dt_range,
            sharpness=sharpness,
            w_min=w_min,
            invert=invert,
            combine=combine,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            cc_gamma=cc_gamma,
            sensor_weights=sensor_weights,
        )
        # Each writer announces its file when called on its own; here the closing
        # line covers them all.
        with quiet(enabled=not verbose):
            written_weights = self.write_liste_couple(
                **weight_params,
                weights=weights,
                sync_geodb=sync_geodb,
            )
            self.write_input_tio()
            self.write_launch_script(
                cluster=cluster, nodes=nodes, cores=cores, walltime=walltime
            )

        # After write_launch_script, so self.cluster and the launch profile are
        # set. Wrapped: this is a trace, and losing it must never cost an
        # otherwise fully prepared inversion (the _sync_pair_weights precedent).
        res_mode, res_combine, source = self._resolve_weight_label(
            weight_mode, combine, weights
        )
        if weights is not None and source == "explorer":
            # the explorer's own parameters describe these vectors, not the
            # defaults that were never used to produce them
            weight_params = dict(
                getattr(self, "_last_weights_params", None) or weight_params
            )
        try:
            with quiet(enabled=not verbose):
                self.write_run_parameters(
                    res_mode, res_combine, source, weight_params, written_weights
                )
        except Exception as exc:
            logger.warning(f"[run parameters] could not write the trace: {exc}")

        logger.info(
            f"TIO ── ready: inputs, launch scripts and run parameters written to "
            f"inverse_EW/ and inverse_NS/. Call inv.launch(mode='{mode}')."
        )

    def prepare(self, *args, **kwargs) -> None:
        """Deprecated alias for :meth:`prepare_inversion`.

        .. deprecated:: 0.5.1
           Renamed so the verb says *what* is being prepared
           (``Session.prepare_pairs_correlation`` is the correlation-side
           counterpart). Scheduled for removal in 0.7.0.
        """
        warnings.warn(
            "TIOInversion.prepare() is deprecated and will be removed in 0.7.0 — "
            "use TIOInversion.prepare_inversion().",
            DeprecationWarning,
            stacklevel=2,
        )
        # Notebooks routinely have DeprecationWarning filtered out, so also warn
        # on the channel the user is actually reading.
        logger.warning(
            "TIOInversion.prepare() is deprecated — use prepare_inversion()."
        )
        return self.prepare_inversion(*args, **kwargs)

    @gmc_profile("gmc.tio.launch", memprof=True)
    def launch(
        self,
        direction: str = "both",
        mode: str | None = "local",
        *,
        chunks: dict | None = None,
        write_residuals: bool = False,
    ):
        """Run or submit the TIO inversion jobs.

        *mode* mirrors the ``cluster`` values used by :meth:`prepare_inversion` /
        :meth:`write_launch_script` — ``None``/``'local'`` runs
        ``invers_pixel_omp`` and ``lect_depl_cumule_lin`` directly on the
        current machine via :func:`~geomulticorr.utils.hpc_tools.run_local`;
        ``'gricad'`` or ``'isterre'`` submits the launch script written for
        that cluster via :func:`~geomulticorr.utils.hpc_tools.oarsub_submit`;
        ``'python'`` runs the vendored solver
        (:mod:`geomulticorr.inversion.pytio`) in-process — no Fortran
        binaries, no launch script, and the ``TOT_<date>_<dir>.tif`` GeoTIFFs
        are written directly (full raster height, where the Fortran
        post-processor drops the last row), so :meth:`post_process` has nothing
        left to convert — calling it is harmless and still derives the
        magnitude maps.

        The launch script's OAR header is baked in at
        :meth:`write_launch_script` time, not at launch time, so a cluster
        *mode* must match the cluster the scripts were last written for —
        otherwise a ``ValueError`` is raised instead of silently submitting a
        script with a missing/mismatched header.

        Call :meth:`post_process` after a Fortran inversion completes to
        convert TOT binary outputs to GeoTIFF.

        :param direction: Which inversion direction to run — ``'EW'``,
            ``'NS'``, or ``'both'`` (default).
        :type direction: str
        :param mode: Execution target — ``None``/``'local'`` runs binaries
            directly; ``'gricad'``/``'isterre'`` submits via OAR; ``'python'``
            solves in-process.
        :type mode: str or None
        :param chunks: ``'python'`` only — dask chunking of the pair stack,
            e.g. ``{"y": 128, "x": -1}`` (the default). Chunk in space only;
            the kernel needs the whole pair axis per pixel.
        :type chunks: dict or None
        :param write_residuals: ``'python'`` only — also write one
            ``diagnostics/residual_<d1>_<d2>.tif`` per pair (modelled −
            observed). Off by default: hundreds of pairs on a multi-megapixel
            grid is gigabytes. The residuals are always available in memory on
            the returned datasets.
        :type write_residuals: bool
        :returns: ``None`` for the Fortran/cluster modes; for ``'python'`` a
            ``{direction: xarray.Dataset}`` with ``cum_disp``, ``residual``
            (per pair), ``rms``, ``rank_defect``, ``n_pairs`` … — the solver's
            own diagnostics, which is the cheapest way to see which pairs a
            joint solution misfits.

        Example
        -------
        .. code-block:: python

            inv.launch(mode="local")           # run locally
            inv.launch(mode="isterre")         # submit to the ISTerre cluster
            inv.launch(mode="gricad")          # submit to the GRICAD cluster
            inv.launch(direction="EW")         # only EW direction
            out = inv.launch(mode="python")    # in-process; out["EW"].residual
        """
        if mode == "python":
            targets = self._DIRECTIONS if direction == "both" else (direction.upper(),)
            return self._launch_python(
                targets, chunks=chunks, write_residuals=write_residuals
            )

        validate_cluster(mode)
        mode = "local" if mode is None else mode

        targets = self._DIRECTIONS if direction == "both" else (direction.upper(),)

        if self.invers_pixel_omp_bin is None or self.lect_depl_cumule_lin_bin is None:
            raise RuntimeError(
                f"launch(mode={mode!r}) needs the Fortran binaries, but none were found — "
                "pass tio_binaries_dir= to TIOInversion(), or use launch(mode='python')."
            )

        if mode == "local":
            width, height = self.raster_shape
            for d in targets:
                inv_dir = self.inversion_dir / f"inverse_{d}"
                n_images = len((inv_dir / "liste_image").read_text().splitlines())
                logger.info(f"TIO ── running locally: inverse_{d} ({n_images} images)")
                run_local(
                    f"{self.invers_pixel_omp_bin} < {inv_dir}/input_tio",
                    cwd=inv_dir,
                )
                run_local(
                    f"{self.lect_depl_cumule_lin_bin}"
                    f" {width} {height - 1} {n_images} 1 1",
                    cwd=inv_dir,
                )
        else:
            if self.cluster != mode:
                raise ValueError(
                    f"launch(mode={mode!r}) requested, but the launch scripts on "
                    f"disk were written for cluster={self.cluster!r}. Call "
                    f"prepare_inversion(cluster={mode!r}) or write_launch_script(cluster={mode!r}) "
                    f"first so the OAR header matches the target cluster."
                )
            for d in targets:
                inv_dir = self.inversion_dir / f"inverse_{d}"
                script = inv_dir / f"launch_TIO_inv_{d}.sh"
                logger.info(f"TIO ── submitting {script.name} [{mode}]")
                oarsub_submit(script, cwd=inv_dir)

    #: Per-pixel diagnostics of a Python run, written as GeoTIFFs under
    #: ``inverse_<dir>/diagnostics/``: (dataset variable, file stem).
    _PYTHON_DIAGNOSTICS: tuple[tuple[str, str], ...] = (
        ("rms", "rms"),
        ("rank_defect", "rank_defect"),
        ("n_pairs", "n_pairs"),
        ("n_images", "n_images"),
    )

    @gmc_profile("gmc.tio._launch_python", memprof=True)
    def _launch_python(
        self,
        targets: tuple[str, ...],
        *,
        chunks: dict | None = None,
        write_residuals: bool = False,
    ) -> dict:
        """Run the vendored solver in-process for each direction in *targets*.

        Reads the files :meth:`prepare_inversion` wrote (``liste_image_inv``,
        ``liste_couple``, the ``binary/`` pair maps — no ``LN_DATA`` symlinks
        needed), inverts with ``self.solver``, fits the velocity line exactly
        as ``lect_depl_cumule_lin … 1 1`` does (one epoch-reweighting pass,
        referenced at the first date) and writes ``TOT_<date>_<dir>.tif`` plus
        the diagnostics. Magnitude maps are derived when both directions ran.

        :returns: ``{direction: xarray.Dataset}`` — the solver output with the
            velocity-fit variables merged in (``TOT``, ``velocity``, …).
        """
        import time as _time
        from geomulticorr.inversion.pytio import fit_velocity, invert_stack
        from geomulticorr.inversion.pytio import io as tio_io

        cfg = getattr(self, "solver", None) or TIOConfig()
        self.solver = cfg
        width, height = self.raster_shape
        ref_path = self.pairs[0].pa_ew_path
        chunks = chunks or {"y": 128, "x": -1}

        results: dict = {}
        t_start = _time.time()
        for d in targets:
            inv_dir = self.inversion_dir / f"inverse_{d}"
            imgs = tio_io.read_image_list(inv_dir / "liste_image_inv")
            d1, d2, w = tio_io.read_pair_list(inv_dir / "liste_couple")
            logger.info(
                f"TIO ── python backend: inverse_{d} ({len(d1)} pairs, "
                f"{len(imgs['dates'])} images, {width}×{height} px, "
                f"weight_mode={cfg.weight_mode!r}, gamma={cfg.gamma:g})"
            )
            stack = tio_io.load_pair_stack(
                str(self.inversion_dir / "binary"),
                d1,
                d2,
                template=f"{{d1}}_{{d2}}_{d}",
                shape=(height, width),
                chunks=chunks,
            )
            ds = invert_stack(
                stack,
                imgs["dates"],
                imgs["t"],
                cfg,
                pair_weights=(w if cfg.weight_mode == "file" else None),
            ).compute()
            vel = fit_velocity(
                ds.cum_disp,
                t=imgs["elapsed"],
                n_iter=1,
                ref_index=0,
                cum_smooth=ds.cum_disp_smooth,
            )

            dates = [str(x) for x in ds["date"].values]
            for k, date in enumerate(dates):
                _write_geotiff_like(
                    vel.TOT.values[k], self._tot_tif_name(inv_dir, date, d), ref_path
                )
            diag_dir = inv_dir / "diagnostics"
            for var, stem in self._PYTHON_DIAGNOSTICS:
                _write_geotiff_like(ds[var].values, diag_dir / f"{stem}.tif", ref_path)
            for var in ("velocity", "velocity_error", "rho"):
                _write_geotiff_like(vel[var].values, diag_dir / f"{var}.tif", ref_path)
            if write_residuals:
                for k, key in enumerate(ds["pair_out"].values):
                    stem = str(key).replace("-", "_")
                    _write_geotiff_like(
                        ds.residual.values[k],
                        diag_dir / f"residual_{stem}.tif",
                        ref_path,
                    )
            logger.file(f"  inverse_{d}: {len(dates)} TOT_*_{d}.tif + diagnostics/")

            # `vel` carries elapsed years as `time`; `ds` carries decimal years
            # under the same name — keep the solver's and drop the fit's.
            results[d] = ds.merge(
                vel[
                    [
                        "TOT",
                        "velocity",
                        "velocity_error",
                        "rho",
                        "intercept",
                        "epoch_weight",
                    ]
                ].drop_vars("time", errors="ignore")
            )

        if set(targets) >= set(self._DIRECTIONS):
            magn_dir = self.inversion_dir / "inverse_magn"
            magn_dir.mkdir(parents=True, exist_ok=True)
            ew = results["EW"]
            ns = results["NS"]
            common = [
                x
                for x in map(str, ew["date"].values)
                if x in set(map(str, ns["date"].values))
            ]
            for date in common:
                self._compute_magnitude(
                    self._tot_tif_name(self.inversion_dir / "inverse_EW", date, "EW"),
                    self._tot_tif_name(self.inversion_dir / "inverse_NS", date, "NS"),
                    self._tot_tif_name(magn_dir, date, "magn"),
                )
            logger.file(f"  inverse_magn: {len(common)} TOT_*_magn.tif")

        elapsed = _time.time() - t_start
        self._last_launch = {
            **(getattr(self, "_last_launch", None) or {}),
            "backend": "python",
            "mode": "python",
            "directions": list(targets),
            "seconds": round(elapsed, 1),
        }
        logger.info(f"TIO ── python backend done in {elapsed:.1f} s.")
        return results

    @gmc_profile("gmc.tio.post_process", memprof=True)
    def post_process(self, direction: str = "both", overwrite: bool = False) -> None:
        """Convert TOT binary inversion outputs to GeoTIFF and compute magnitude maps.

        Must be called after :meth:`launch` has completed.  Processes
        ``TOT_YYYYMMDD`` raw ENVI Float32 binary files produced by
        ``lect_depl_cumule_lin`` in ``inverse_EW/`` and ``inverse_NS/``.

        Steps:

        1. For each direction: convert ``TOT_*`` binaries to georeferenced
           GeoTIFF via :meth:`_tot_to_geotiff` (CRS and geotransform inherited
           from ``pairs[0].pa_ew_path``), named ``TOT_<date>_EW.tif`` /
           ``TOT_<date>_NS.tif`` (see :meth:`_tot_tif_name`).
        2. When *direction* is ``'both'``: for every date where both EW and NS
           GeoTIFFs exist, compute ``sqrt(EW² + NS²)`` via
           :meth:`_compute_magnitude` and save to ``inverse_magn/`` as
           ``TOT_<date>_magn.tif``.

        :param direction: Which directions to process — ``'EW'``, ``'NS'``,
            or ``'both'`` (default).
        :type direction: str
        :param overwrite: When ``False`` (default), skip conversion if the
            ``TOT_<date>_<component>.tif`` already exists.  Set to ``True``
            to force re-conversion.
        :type overwrite: bool

        Example
        -------
        .. code-block:: python

            inv.launch(mode="local")
            inv.post_process()                   # EW + NS + magnitude
            inv.post_process(direction="EW")     # EW only
            inv.post_process(overwrite=True)     # force re-conversion
        """
        targets = self._DIRECTIONS if direction == "both" else (direction.upper(),)
        ref_path = self.pairs[0].pa_ew_path
        tifs: dict[str, dict[str, Path]] = {d: {} for d in self._DIRECTIONS}

        for d in targets:
            inv_dir = self.inversion_dir / f"inverse_{d}"
            tot_files = sorted(f for f in inv_dir.glob("TOT_*") if f.suffix == "")
            if not tot_files:
                # A Python-backend run writes the GeoTIFFs directly: nothing to
                # convert, but they still feed the magnitude step below.
                existing = sorted(inv_dir.glob(f"TOT_*_{d}.tif"))
                if existing:
                    logger.info(
                        f"post_process: {len(existing)} TOT_*_{d}.tif already present "
                        f"in {inv_dir.name}/ (python backend) — nothing to convert"
                    )
                    for tif in existing:
                        tifs[d][
                            tif.stem.removeprefix("TOT_").removesuffix(f"_{d}")
                        ] = tif
                else:
                    logger.warning(
                        f"post_process: no TOT_* files found in {inv_dir.name}/"
                    )
                continue

            n_existing = 0
            for tot in tot_files:
                date = tot.stem.replace("TOT_", "")
                out = self._tot_tif_name(inv_dir, date, d)
                if not overwrite and out.exists():
                    n_existing += 1
                    tifs[d][date] = out
                    continue
                self._tot_to_geotiff(tot, ref_path, direction=d)
                tifs[d][date] = out
                logger.debug(f"Converted {out.name}")
            logger.info(
                f"post_process ── {d}: {len(tot_files) - n_existing} TOT file(s) "
                f"converted, {n_existing} already there"
            )

        # Magnitude only when both directions are available
        if direction == "both":
            magn_dir = self.inversion_dir / "inverse_magn"
            magn_dir.mkdir(parents=True, exist_ok=True)
            common_dates = sorted(set(tifs["EW"]) & set(tifs["NS"]))
            n_existing = 0
            for date in common_dates:
                out = self._tot_tif_name(magn_dir, date, "magn")
                if not overwrite and out.exists():
                    n_existing += 1
                    continue
                self._compute_magnitude(tifs["EW"][date], tifs["NS"][date], out)
                logger.debug(f"Magnitude written: {out.name}")
            logger.info(
                f"post_process ── magnitude: {len(common_dates) - n_existing} date(s) "
                f"computed, {n_existing} already there"
            )

        logger.info("post_process ── done.")
