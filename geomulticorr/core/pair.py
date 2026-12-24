#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# pair.py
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
import shutil
from pathlib import Path
from rasterio.features import shapes
import geopandas as gpd
import rasterio

# import cv2 as cv
import numpy as np
import pandas as pd
import geopandas as gpd

import geoutils as gu
import matplotlib.pyplot as plt

import geomulticorr.core.thumb as gmc_thumb
import geomulticorr.stats.stats as gmc_stats
from geomulticorr.utils._grid import write_binary_raster
from geomulticorr.utils import _derived
from geomulticorr.utils._image_types import (
    IMAGE_TYPE_OPTICAL,
    IMAGE_TYPES,
    pair_subdir,
    pzone_root_of_thumb_path,
)
from geomulticorr.utils.gmc_functions import plot_show_raw_results
from geomulticorr.correlation.correlation import ASP
from geomulticorr._logging import logger
from geomulticorr._profiling import profile as gmc_profile

# ASP cannot write his outputs everywhere
# In the temp (for temporary) directory, we know it will be ok
# Then, we move the data (def save_corr_data)
ROOT_OUTPUTS = Path(__file__).parent.parent / "temp"
if not ROOT_OUTPUTS.exists():
    ROOT_OUTPUTS.mkdir()
# END if

# Columns of the geodatabase ``Pairs`` layer (geometry aside), in order, with
# the pandas dtype each one holds.  ``Pair.to_pdserie`` emits exactly these
# keys; see ``THUMB_LAYER_COLUMNS`` in ``thumb.py`` for who else reads it.
PAIR_LAYER_COLUMNS: dict[str, str] = {
    "pa_pz_name": "str",
    "pa_key": "str",
    "pa_left_key": "str",
    "pa_right_key": "str",
    "pa_path": "str",
    "pa_left_date": "str",
    "pa_left_datetime": "datetime64[ns]",
    "pa_left_sensor": "str",
    "pa_right_date": "str",
    "pa_right_datetime": "datetime64[ns]",
    "pa_right_sensor": "str",
    "pa_dt_days": "int64",
    "pa_dt_months": "float64",
    "pa_dt_years": "float64",
    "pa_direction": "str",
    "pa_disparity_f_path": "str",
    "pa_status": "str",
    "pa_type": "str",
    "pa_signed_angle": "float64",
    "pa_strategy": "str",
}


def split_pa_key(pa_key: str) -> tuple[str, str] | None:
    """The two thumb keys a pair key is made of, or ``None`` if it is not one.

    ``pa_key`` is ``<pz>_<rest_L>__<rest_R>``: the two ``th_key``s with the
    pzone written once. ``"__"`` never occurs inside a ``th_key`` (``Thumb``
    rejects empty fields), so splitting on it gives the thumb names back
    exactly. This is the only parser of the key; everything else treats it as
    opaque.

    Keys from before this format (a ``-`` between date and sensor, no ``__``)
    return ``None``: those pairs must be recreated with ``update_pairs``.

    :param pa_key: A pair key, i.e. a pair folder name.
    :returns: ``(left_th_key, right_th_key)``, e.g.
        ``("Pz_2020-01-01_planetscope", "Pz_2020-02-01_planetscope")``.
    """
    pz_name, _, rest = str(pa_key).partition("_")
    parts = rest.split("__")
    if not (pz_name and len(parts) == 2 and all(parts)):
        return None
    return f"{pz_name}_{parts[0]}", f"{pz_name}_{parts[1]}"


class Pair:
    """
    Represents an image pair for optical correlation analysis.

    A Pair is created from two Thumb objects (optical images) from the same processing zone.
    It manages correlation workflows, displacement computation, and result storage.

    Pairs can be constructed in two ways:

    1. From two Thumb objects: ``pair = thumb_a + thumb_b``
    2. From a session and pair directory path (for loading existing pairs)

    The pair orchestrates the full workflow: clipping, ASP correlation,
    displacement extraction, magnitude computation, and vectorization.
    """

    def __init__(self, session=None, target_path=None, left=None, right=None):
        """
        Initialize a Pair object from either two Thumbs or a pair directory path.

        **Construction mode 1: From two Thumbs**

        Provide ``left`` and ``right`` Thumb objects. They must belong to the same
        processing zone. This is the typical mode when creating a new pair.

        **Construction mode 2: From existing pair directory**

        Provide ``session`` and ``target_path``. The path must point to a directory
        under ``image_correlation/`` with the naming pattern:
        ``<pzone>_<date1>-<sensor1>_<date2>-<sensor2>``

        Thumbs are reconstructed from the session's raster archive.

        :param session: GMC session object (required if loading from path).
        :type session: Session or None

        :param target_path: Path to an existing pair directory.
        :type target_path: str, Path, or None

        :param left: First Thumb (required if creating from thumbs).
        :type left: Thumb or None

        :param right: Second Thumb (required if creating from thumbs).
        :type right: Thumb or None

        :raises AssertionError: If left and right are from different pzones, or if they are the same thumb.

        :ivar pa_pz_name: Processing zone name.
        :ivar pa_key: Pair identifier, the two thumb keys joined by ``__`` with the
            pzone written once: ``<pz>_<date>_<sensor>[_<res>m]__<date>_<sensor>[_<res>m]``.
            Unique within one image type; also the pair folder name.
        :ivar pa_left: Left (earlier) Thumb.
        :ivar pa_right: Right (later) Thumb.
        :ivar pa_dt_days: Temporal baseline in days.
        :ivar pa_dt_months: Temporal baseline in months.
        :ivar pa_dt_years: Temporal baseline in years (decimal).
        :ivar pa_direction: "forward" or "backward" based on date order.
        :ivar pa_path: Directory path for pair outputs.
        :ivar pa_status: Correlation status ("empty", "clipped", "complete", "corrupt").
        """
        self.session = session
        # Construction from a pair path
        # isinstance, not type(...) in (str, Path): a PosixPath is not Path.
        if isinstance(target_path, (str, os.PathLike)):
            target_path = Path(target_path)
            # Optical pairs sit directly in image_correlation/; every other
            # image type in image_correlation/<type>/.
            parent = target_path.parent
            if parent.name.lower() == "image_correlation":
                pa_type = IMAGE_TYPE_OPTICAL
            elif (
                parent.name.lower() in IMAGE_TYPES
                and parent.parent.name.lower() == "image_correlation"
            ):
                pa_type = parent.name.lower()
            else:
                pa_type = None
            assert (
                pa_type is not None and parent.exists()
            ), "this path is not leading to a well-formed pair"

            # The key is {pz}_{th_key_L minus pz}__{th_key_R minus pz}; see
            # split_pa_key, the only parser.
            th_keys = split_pa_key(target_path.name)
            assert th_keys is not None, (
                f"{target_path.name!r}: this path is not leading to a well-formed pair "
                f"(expected <pzone>_<date>_<sensor>[_<res>m]__<date>_<sensor>[_<res>m]; "
                f"pairs made with an older GeoMultiCorr must be recreated with update_pairs)"
            )
            pz_name = target_path.name.partition("_")[0]
            thumbs_pzone_path = session.thumb_dir(pz_name, pa_type)
            left_path, right_path = (
                Path(thumbs_pzone_path, f"{key}.tif") for key in th_keys
            )

            # Make Thumbs from them
            left = gmc_thumb.Thumb(left_path)
            right = gmc_thumb.Thumb(right_path)

        # Construction from two thumbs
        assert (
            left.th_pz_name == right.th_pz_name
        ), "left and right have not the same pzone"
        assert left.th_path != right.th_path, "left thumb is right thumb"
        left_type = getattr(left, "th_type", IMAGE_TYPE_OPTICAL)
        right_type = getattr(right, "th_type", IMAGE_TYPE_OPTICAL)
        assert left_type == right_type, (
            f"left and right have different image types ({left_type!r} vs "
            f"{right_type!r}); pairs never cross image types"
        )
        self.pa_type = left_type

        # Metadata
        self.pa_pz_name = left.th_pz_name
        # The two th_keys minus the (shared) pzone, joined by "__": the key reads
        # exactly like the thumbs it is made of, tag included, and a
        # date+sensor at two resolutions gives two distinct keys.
        _rest = [t.th_key.split("_", 1)[1] for t in (left, right)]
        self.pa_key = f"{self.pa_pz_name}_{_rest[0]}__{_rest[1]}"
        self.pa_left = left
        self.pa_right = right
        # Signed view-angle of the pair (degrees). Placeholder, not computed
        # yet: a real float nan, never None (dtype stays float in the layer).
        self.pa_signed_angle = float("nan")
        # "<seq>:<strategy>" of the update_pairs call that created the pair
        # (see utils/_pairing_recipe.py); set by Session.update_pairs.
        self.pa_strategy = ""

        # Temporal metadata
        _dt = right.th_date_datetime - left.th_date_datetime
        self.pa_dt_days = abs(_dt.days)
        self.pa_dt_months = round(self.pa_dt_days / 30.4375, 2)
        self.pa_dt_years = round(self.pa_dt_days / 365.25, 4)
        self.pa_direction = (
            "forward" if left.th_date_datetime <= right.th_date_datetime else "backward"
        )

        # Base path
        # Optical: <pz>/image_correlation/<pa_key>, unchanged.  Other types get
        # their own subfolder, so an optical and a hillshade pair of the same
        # dates never share a directory.
        self.pa_path = Path(
            pzone_root_of_thumb_path(left.th_path),
            "image_correlation",
            pair_subdir(self.pa_type),
            f"{self.pa_key}",
        ).absolute()

        # Symlink paths — point to the sieved thumb images (no clipping, no copy)
        self.pa_left_link_path = Path(self.pa_path, f"{self.pa_left.th_key}.tif")
        self.pa_right_link_path = Path(self.pa_path, f"{self.pa_right.th_key}.tif")

        # ASP correlation outputs (written directly into pa_path)
        self.pa_raw_left_path = Path(self.pa_path, f"{self.pa_key}-L.tif")
        self.pa_raw_right_path = Path(self.pa_path, f"{self.pa_key}-R.tif")
        self.pa_disparity_rd_path = Path(self.pa_path, f"{self.pa_key}-RD.tif")
        self.pa_disparity_f_path = Path(self.pa_path, f"{self.pa_key}-F.tif")
        self.pa_cc_raw_path = Path(self.pa_path, f"{self.pa_key}-F-ncc.tif")

        # Derived outputs
        self.pa_ew_path = Path(self.pa_path, f"{self.pa_key}-F_EW.tif")
        self.pa_ns_path = Path(self.pa_path, f"{self.pa_key}-F_NS.tif")
        self.pa_cc_path = Path(self.pa_path, f"{self.pa_key}-F_CC.tif")
        self.pa_ew_corr_path = Path(self.pa_path, f"{self.pa_key}-F_EW_corr.tif")
        self.pa_ns_corr_path = Path(self.pa_path, f"{self.pa_key}-F_NS_corr.tif")
        # Stable-ground fit masks the corrections were fitted on (1-bit GeoTIFFs).
        # Attribute names kept (``*_mask_path``); only the file names changed from
        # ``-F_EWmask.tif`` / ``-F_NSmask.tif``.
        self.pa_ew_mask_path = Path(self.pa_path, f"{self.pa_key}-F_EW_stable.tif")
        self.pa_ns_mask_path = Path(self.pa_path, f"{self.pa_key}-F_NS_stable.tif")
        self.pa_plot_raw_path = Path(self.pa_path, f"{self.pa_key}_raw_disp.jpg")
        self.pa_magn_path = Path(self.pa_path, f"{self.pa_key}_magn.tif")
        self.pa_vect_path = Path(self.pa_path, f"{self.pa_key}_vect.gpkg")
        self.pa_stats_path = Path(self.pa_path, f"{self.pa_key}.json")

        # Current state of the pair
        self.pa_status = self.get_status()

        # Pair spatial extent
        self.geometry = left.geometry

    def __repr__(self):
        """
        Return a formatted string representation of the Pair.

        Displays key metadata: processing zone, left/right dates and sensors,
        temporal direction, temporal baseline, and correlation status.

        :return: Formatted string representation.
        :rtype: str
        """
        return f"""---------
type      : GMC_Pair
pzone     : {self.pa_pz_name}
left      : {self.pa_left.th_date}-{self.pa_left.th_sensor}
right     : {self.pa_right.th_date}-{self.pa_right.th_sensor}
direction : {self.pa_direction}
dt        : {self.pa_dt_days} days / {self.pa_dt_months} months / {self.pa_dt_years} years
status    : {self.pa_status}
---------
"""

    def get_status(self):
        """
        Determine the correlation processing status of this pair.

        Status levels:

        - **empty**: Pair directory does not exist yet.
        - **clipped**: Symlinks to input thumbs created; awaiting correlation.
        - **complete**: ASP correlation finished; all outputs present.
        - **corrupt**: Pair directory exists but outputs are incomplete or malformed.

        :return: Current pair status.
        :rtype: str ("empty", "clipped", "complete", or "corrupt")
        """
        if self.pa_path.exists():
            if self.pa_disparity_f_path.exists():
                pa_status = "complete"
            elif self.pa_left_link_path.exists() and self.pa_right_link_path.exists():
                pa_status = "clipped"
            else:
                pa_status = "corrupt"
        else:
            pa_status = "empty"
        return pa_status

    def check_corr_outputs(self) -> dict[str, bool]:
        """
        Check which ASP correlation output files exist for this pair.

        Verifies the presence of all expected ASP output suffixes defined in the
        ASP class (e.g., ``-F.tif``, ``-ncc.tif``, ``-RD.tif``).

        :return: Dictionary mapping each expected suffix to True (file exists) or False (missing).
        :rtype: dict[str, bool]
        """
        return {
            suffix: (self.pa_path / f"{self.pa_key}{suffix}").exists()
            for suffix in ASP._KEEP_SUFFIXES
        }

    def to_pdserie(self):
        """
        Convert Pair metadata to a pandas Series.

        Serializes all pair attributes and file paths into a pandas Series for
        integration with GeoDataFrames and tabular workflows.

        Its keys are :data:`PAIR_LAYER_COLUMNS` plus ``geometry``.
        ``pa_left_key`` / ``pa_right_key`` are the two thumbs' ``th_key``, so
        nothing downstream has to parse ``pa_key``.

        :return: Series containing pair metadata, dates, sensors, paths, and geometry.
        :rtype: pd.Series
        """
        return pd.Series(
            {
                "pa_pz_name": self.pa_pz_name,
                "pa_key": self.pa_key,
                "pa_left_key": self.pa_left.th_key,
                "pa_right_key": self.pa_right.th_key,
                "pa_path": str(self.pa_path),
                "pa_left_date": self.pa_left.th_date,
                "pa_left_datetime": self.pa_left.th_date_datetime,
                "pa_left_sensor": self.pa_left.th_sensor,
                "pa_right_date": self.pa_right.th_date,
                "pa_right_datetime": self.pa_right.th_date_datetime,
                "pa_right_sensor": self.pa_right.th_sensor,
                "pa_dt_days": self.pa_dt_days,
                "pa_dt_months": self.pa_dt_months,
                "pa_dt_years": self.pa_dt_years,
                "pa_direction": self.pa_direction,
                "pa_disparity_f_path": str(self.pa_disparity_f_path),
                "pa_status": self.pa_status,
                "pa_type": self.pa_type,
                # getattr: a Pair built with Pair.__new__ (tests, old pickles)
                # has no placeholder attribute.
                "pa_signed_angle": float(getattr(self, "pa_signed_angle", np.nan)),
                "pa_strategy": str(getattr(self, "pa_strategy", "") or ""),
                "geometry": self.geometry,
            }
        )

    def get_magn_raster(self):
        """
        Load and cache the displacement magnitude raster.

        Reads the magnitude raster file (``pa_magn_path``) from disk on first call,
        then caches it as ``pa_magn`` for subsequent calls.

        :return: Magnitude raster in metres.
        :rtype: geoutils.Raster
        """
        try:
            return self.pa_magn
        except AttributeError:
            self.pa_magn = gu.Raster(str(self.pa_magn_path), load_pixels=True)
            return self.pa_magn

    # END def

    def get_cc_raster(self):
        """
        Load and cache the correlation coefficient raster.

        Reads the raw NCC (normalized cross-correlation) raster from disk on first call,
        then caches it as ``pa_cc`` for subsequent calls.

        :return: Correlation coefficient raster (range 0–1).
        :rtype: geoutils.Raster
        """
        try:
            return self.pa_cc
        except AttributeError:
            self.pa_cc = gu.Raster(str(self.pa_cc_raw_path), load_pixels=True)
            return self.pa_cc

    def get_disp_corr_raster(self):
        """
        Load the full 3-band disparity raster (xDisp, yDisp, GoodPixMap).

        Reads the final disparity output from ASP (``pa_disparity_f_path``)
        containing horizontal displacement, vertical displacement, and quality map.

        :return: 3-band raster with all disparity components.
        :rtype: geoutils.Raster
        """
        try:
            return self.pa_disparity_f
        except AttributeError:
            self.pa_disparity_f = gu.Raster(
                str(self.pa_disparity_f_path), load_pixels=True, nBands=3
            )
            return self.pa_disparity_f

    def get_xDisp_raster(self):
        """
        Load and cache the horizontal (EW) displacement raster in pixels.

        Extracts band 1 from the final disparity raster. Values are in pixel coordinates
        before unit conversion (see ``pa_ew_path`` for metre-converted version).

        :return: Horizontal displacement raster (pixels).
        :rtype: geoutils.Raster
        """
        try:
            return self.pa_xDisp
        except AttributeError:
            raw = gu.Raster(str(self.pa_disparity_f_path), load_pixels=True, nBands=1)
            pxSizeX, _ = raw.res
            self.pa_xDisp = raw * pxSizeX
            return self.pa_xDisp

    def get_yDisp_raster(self):
        """
        Load and cache the vertical (NS) displacement raster in pixels.

        Extracts band 2 from the final disparity raster. Values are in pixel coordinates
        before unit conversion (see ``pa_ns_path`` for metre-converted version).

        :return: Vertical displacement raster (pixels).
        :rtype: geoutils.Raster
        """
        try:
            return self.pa_yDisp
        except AttributeError:
            raw = gu.Raster(str(self.pa_disparity_f_path), load_pixels=True, nBands=2)
            _, pxSizeY = raw.res
            # Flip NS sign (ASP uses upper-left corner convention)
            self.pa_yDisp = raw * (pxSizeY * -1.0)
            return self.pa_yDisp

    def get_xVel(self):
        """
        Compute annual horizontal (EW) velocity.

        Divides horizontal displacement by the temporal baseline (``pa_dt_years``).

        :return: Horizontal velocity raster in pixels/year.
        :rtype: geoutils.Raster
        """
        return self.get_xDisp_raster() / self.pa_dt_years

    def get_yVel(self):
        """
        Compute annual vertical (NS) velocity.

        Divides vertical displacement by the temporal baseline (``pa_dt_years``).

        :return: Vertical velocity raster in pixels/year.
        :rtype: geoutils.Raster
        """
        return self.get_yDisp_raster() / self.pa_dt_years

    def get_vMagn_raster(self):
        """
        Compute annual velocity magnitude.

        Divides the displacement magnitude by the temporal baseline (``pa_dt_years``).

        :return: Velocity magnitude raster in metres/year.
        :rtype: geoutils.Raster
        """
        return self.compute_magnitude() / self.pa_dt_years

    ### Creation of the displacement fields

    def clip(self, numBand=1):
        """
        Prepare the pair for correlation by creating symlinks to input thumbs.

        Creates the pair directory and symbolic links to the left and right Thumb files.
        This is the first step before launching ASP correlation. If the pair already
        has a "clipped" or "complete" status, returns early.

        :param numBand: Unused parameter (for API compatibility).
        :type numBand: int

        :return: True if clipping succeeded.
        :rtype: bool
        """
        if self.pa_status in ["complete", "clipped"]:
            return True

        self.pa_path.mkdir(parents=True, exist_ok=True)

        if not self.pa_left_link_path.exists():
            self.pa_left_link_path.symlink_to(Path(self.pa_left.th_path).resolve())
        if not self.pa_right_link_path.exists():
            self.pa_right_link_path.symlink_to(Path(self.pa_right.th_path).resolve())

        self.pa_status = "clipped"
        return True

    # def define_parameters(self):

    # ! This function is useless because the new implementation on correlation.py replace Should be removed
    @gmc_profile("gmc.pair.launch_correlation")
    def launch_correlation(
        self,
        corr_algorithm="asp_mgm",
        corr_kernel_size=7,
        corr_xthreshold=10,
        corr_tile_size=2048,
        dry_run=False,
    ):
        """
        Launch ASP correlation via the ASP correlation handler.

        .. warning::
            This method is deprecated. Use the new correlation pipeline in
            ``geomulticorr.correlation.correlation`` instead.

        Triggers the full ASP correlation workflow if the pair is not already complete.
        Passes parameters to the ASP handler for execution.

        :param corr_algorithm: ASP correlation algorithm (default "asp_mgm").
        :type corr_algorithm: str

        :param corr_kernel_size: Correlation kernel size in pixels.
        :type corr_kernel_size: int

        :param corr_xthreshold: Cross-correlation threshold for outlier rejection.
        :type corr_xthreshold: float

        :param corr_tile_size: Tile size for processing.
        :type corr_tile_size: int

        :param dry_run: If True, prepare but do not execute correlation.
        :type dry_run: bool

        :return: True if correlation succeeded or was already complete.
        :rtype: bool
        """

        # Check if pair already exists
        if self.get_status() == "complete":
            return True
        asp = ASP(session=self.session)

        params_file_path = self.pa_path / "corr_params.txt"

        return asp.run_correlation(
            left=self.pa_left.th_path,
            right=self.pa_right.th_path,
            params_file_path=params_file_path,
        )

    # ! This function is useless because the new implementation on correlation.py replace Should be removed
    def corr(
        self,
        corr_algorithm=2,
        corr_kernel_size=7,
        corr_xthreshold=10,
        corr_tile_size=2048,
    ):
        """
        Execute ASP correlation directly (legacy method).

        .. warning::
            This method is deprecated and uses outdated parameters.
            Use the new correlation pipeline instead.

        Constructs and executes an ``parallel_stereo`` command with the specified
        parameters. Outputs are written directly to the pair directory.

        :param corr_algorithm: Algorithm code for stereo (default 2 = semi-global).
        :type corr_algorithm: int

        :param corr_kernel_size: Correlation window size.
        :type corr_kernel_size: int

        :param corr_xthreshold: Cross-correlation threshold.
        :type corr_xthreshold: float

        :param corr_tile_size: Tile size for processing.
        :type corr_tile_size: int

        :return: True if execution completed (regardless of success).
        :rtype: bool
        """

        # Check clip
        # self.clip()

        # Check existing correlation
        if self.get_status() == "complete":
            return True

        # Create a directory in a place where ASP can write their outputs : the temp directory, inside GeoMultiCorr app
        temp = Path(ROOT_OUTPUTS, self.pa_key)
        if not temp.exists():
            temp.mkdir()

        # Write correlation command
        # Diego remove run, and replace temp by self.pa_path
        # corr_command = f'parallel_stereo {self.pa_left.th_path} {self.pa_right.th_path} {temp}/{self.pa_key} \
        corr_command = f"parallel_stereo {self.pa_left.th_path} {self.pa_right.th_path} {self.pa_path}/{self.pa_key} \
            --correlator-mode \
            --threads-multiprocess 8 \
            --processes 1 \
            --stereo-algorithm {corr_algorithm} \
            --corr-kernel {corr_kernel_size} {corr_kernel_size} \
            --xcorr-threshold {corr_xthreshold} \
            --corr-tile-size {corr_tile_size} \
            --corr-memory-limit-mb 8000 \
            --save-left-right-disparity-difference\
            --ip-per-tile 200 \
            --min-num-ip 2"

        # Launch
        os.system(corr_command)
        # self.pa_status='complete'
        return True

    # ! This function is useless because the new implementation on correlation.py replace Should be removed
    def corr_eval(self, corr_kernel_size=7, metric="ncc"):
        """
        Compute correlation quality metrics using ASP's ``corr_eval`` tool (legacy).

        .. warning::
            This method is deprecated. Use the modern corrections pipeline for
            quality assessment.

        Calls the ASP ``corr_eval`` command to generate a normalized cross-correlation
        (NCC) quality raster. Renames the output to follow GMC naming conventions and
        applies a default QGIS style.

        :param corr_kernel_size: Kernel size for correlation evaluation.
        :type corr_kernel_size: int

        :param metric: Quality metric ("ncc" by default).
        :type metric: str

        :return: True if evaluation succeeded.
        :rtype: bool
        """
        """
        Appel de la fonction d'ASP pour générer un raster SNR
        """

        # Check if the snr is already existing for this pair
        if self.pa_cc_raw_path.exists():
            return True

        # Get Left and Right normalized thumbs
        left_p = self.pa_raw_left_path
        right_p = self.pa_raw_right_path

        # Get Run-F path
        disp_p = self.pa_disparity_f_path

        # Build output suffix. Add by default "-ncc"
        suffix = str(self.pa_path / self.pa_key)

        # Build command
        corr_eval_command = f"corr_eval {left_p} {right_p} {disp_p} {suffix}\
        --kernel-size {corr_kernel_size} {corr_kernel_size}\
        --metric {metric}\
        --prefilter-mode 2"  # Used by Amaury in his command but... I don't know why

        # Launch
        os.system(corr_eval_command)

        # Rename corr_eval to fit with GMC structure
        self.pa_cc_path = self.pa_cc_raw_path.rename(
            self.pa_path / f"{self.pa_key}_CC.tif"
        )

        # Copy .qml file for set a default style in Qgis
        template_style = Path(
            Path(__file__).parent, "resources", "map_styles", "corr-eval_style.qml"
        )
        target_style = str(self.pa_cc_raw_path)[:-4]
        cp_command = f"cp {template_style} {target_style}.qml"
        os.system(cp_command)

        return True

    # ! This function is useless. Should be removed
    def save_corrdata(self, verbose=False):
        """
        Move ASP correlation outputs from temporary storage to the pair directory (legacy).

        .. warning::
            This method is deprecated. Modern workflows write directly to the pair directory.

        Relocates correlation results from GeoMultiCorr's temporary staging area
        (``geomulticorr/temp/``) to the final project pair directory.

        :param verbose: If True, print shell command output; otherwise suppress it.
        :type verbose: bool

        :return: True if transfer succeeded; False if the directory does not exist afterward.
        :rtype: bool
        """
        # ! This function should be evaluated

        # Hide ugly warnings about symlinks
        verbose_mode = {False: " > /dev/null 2>&1", True: ""}

        # get the GeoMultiCorr temp storage location
        departure = Path(ROOT_OUTPUTS, self.pa_key)

        # get the displacements folder path in the current session
        destination = self.pa_path

        # send the command to bring back the temporal data in the current session
        os.system(f"mv {departure} {destination} {verbose_mode[verbose]}")

        # If the transfer have worked, we delete the data in the temp dir
        if self.pa_path.exists():
            os.system(f"rm -rf {departure}")
            return True

        return False

    def compute_magnitude(self):
        """
        Compute and save the displacement magnitude raster in metres.

        Extracts EW and NS displacements from the final disparity raster (``pa_disparity_f_path``),
        converts from pixel to metre coordinates, computes the vector magnitude,
        and saves to ``pa_magn_path``. Returns cached result on subsequent calls.

        :return: Magnitude raster in metres.
        :rtype: geoutils.Raster

        :raises AssertionError: If the disparity raster does not exist.
        """

        assert self.pa_disparity_f_path.exists(), "this pair is not yet correlate"

        # Check if the file is ever existing
        if self.pa_magn_path.exists():
            return self.get_magn()

        # Open the stack with horizontal and vertical displacements
        xDisp, yDisp = gu.Raster(
            str(self.pa_disparity_f_path), nBands=[1, 2], load_pixels=True
        ).splitBands()

        # We switch values using negative values because ASP gives displacements
        # in pixel coordinates using as reference upper-left corner
        yDisp *= -1.0

        # Get Metadata
        pxSizeX, _ = xDisp.getPixelSize()

        # Magnitude raster creation
        magn = (xDisp**2 + yDisp**2) ** 0.5

        # Magnitude in meters
        magn_in_meters = magn * pxSizeX
        magn_in_meters.to_file(str(self.pa_magn_path))

        return magn_in_meters

    # Derived rasters of the corrected maps (``write_derived``). Properties, so
    # they follow ``pa_path`` / ``pa_key`` and exist on any Pair.
    @property
    def pa_mag_corr_path(self) -> Path:
        """``<pa_key>-F_MAG_corr.tif``: corrected displacement magnitude (m)."""
        return self.derived_path("magnitude")

    @property
    def pa_vel_corr_path(self) -> Path:
        """``<pa_key>-F_VEL_corr.tif``: corrected velocity magnitude (m/yr)."""
        return self.derived_path("velocity")

    @property
    def pa_ew_vel_corr_path(self) -> Path:
        """``<pa_key>-F_EW_VEL_corr.tif``: corrected EW velocity (m/yr)."""
        return self.derived_path("ew_velocity")

    @property
    def pa_ns_vel_corr_path(self) -> Path:
        """``<pa_key>-F_NS_VEL_corr.tif``: corrected NS velocity (m/yr)."""
        return self.derived_path("ns_velocity")

    def derived_path(self, product: str) -> Path:
        """Path of a derived raster: ``<pa_key>-F_<MAG|VEL|EW_VEL|NS_VEL>_corr.tif``.

        :param product: One of ``"magnitude"``, ``"velocity"``, ``"ew_velocity"``,
            ``"ns_velocity"`` (see :mod:`geomulticorr.utils._derived`).
        :raises ValueError: Unknown product.
        """
        (product,) = _derived.check_products(product)
        return Path(
            self.pa_path, f"{self.pa_key}-F_{_derived.DERIVED_PRODUCTS[product]}.tif"
        )

    def write_derived(
        self,
        products=("magnitude", "velocity"),
        overwrite: bool = False,
    ) -> dict[str, Path]:
        """Write magnitude and velocity rasters computed from the corrected maps.

        Reads ``-F_EW_corr.tif`` and ``-F_NS_corr.tif``; nothing is recomputed
        from the correlation. Outputs are float32 GeoTIFFs on the same grid,
        with nodata ``-9999`` (0 is a real velocity), wherever an input they
        need is nodata.

        =============== ============================ ===========================
        product          file                         formula
        =============== ============================ ===========================
        ``magnitude``    ``-F_MAG_corr.tif``          sqrt(EW² + NS²), m
        ``velocity``     ``-F_VEL_corr.tif``          magnitude / ``pa_dt_years``, m/yr
        ``ew_velocity``  ``-F_EW_VEL_corr.tif``       EW / ``pa_dt_years``, m/yr
        ``ns_velocity``  ``-F_NS_VEL_corr.tif``       NS / ``pa_dt_years``, m/yr
        =============== ============================ ===========================

        :param products: Product names (a name or an iterable).
        :param overwrite: Rewrite files that already exist. Without it they are
            left alone and not reported.
        :returns: ``{product: path}`` of the files **written** by this call.
        :raises FileNotFoundError: The corrected EW or NS raster is missing.
        :raises ValueError: Unknown product, a non-positive ``pa_dt_years``, or
            EW and NS on different grids.
        """
        import numpy.ma as ma

        names = _derived.check_products(products)
        todo = [p for p in names if overwrite or not self.derived_path(p).exists()]
        if not todo:
            return {}
        for src in (self.pa_ew_corr_path, self.pa_ns_corr_path):
            if not Path(src).exists():
                raise FileNotFoundError(f"Corrected raster not found: {src}")
        if not self.pa_dt_years or self.pa_dt_years <= 0:
            raise ValueError(
                f"Pair '{self.pa_key}' has a non-positive time span "
                f"({self.pa_dt_years} years): no velocity can be computed."
            )

        with (
            rasterio.open(self.pa_ew_corr_path) as ew_src,
            rasterio.open(self.pa_ns_corr_path) as ns_src,
        ):
            if (ew_src.shape, ew_src.transform, ew_src.crs) != (
                ns_src.shape,
                ns_src.transform,
                ns_src.crs,
            ):
                raise ValueError(
                    f"EW and NS corrected rasters of '{self.pa_key}' are not on the same grid."
                )
            profile = ew_src.profile
            # nodata is 0 in the corrected maps; honour the tag, and treat NaN as nodata
            ew = ma.masked_invalid(ew_src.read(1, masked=True).astype("float64"))
            ns = ma.masked_invalid(ns_src.read(1, masked=True).astype("float64"))

        profile.update(
            driver="GTiff",
            dtype="float32",
            count=1,
            nodata=_derived.DERIVED_NODATA,
            compress="deflate",
        )
        written: dict[str, Path] = {}
        arrays = _derived.compute_derived(todo, ew, ns, self.pa_dt_years)
        for product, array in arrays.items():
            out_path = self.derived_path(product)
            filled = ma.filled(array.astype("float32"), _derived.DERIVED_NODATA)
            filled[~np.isfinite(filled)] = _derived.DERIVED_NODATA
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(filled, 1)
            written[product] = out_path
        return written

    @gmc_profile("gmc.pair.save_correction_masks")
    def save_correction_masks(
        self,
        x_stable: np.ndarray | None,
        y_stable: np.ndarray | None,
        reference: gu.Raster,
    ) -> dict[str, Path]:
        """Write the per-component stable-ground keep-masks as 1-bit GeoTIFFs.

        These record which pixels the corrections were *fitted* on, so a
        corrected pair stays reproducible after the fact.

        The masks are binary, so they are packed one pixel per bit
        (``NBITS=1``) and deflated by
        :func:`~geomulticorr.utils._grid.write_binary_raster`: a 1500x1500
        mask lands around 14 kB instead of the megabytes a float32 write
        would produce. GDAL, rasterio and QGIS expand ``NBITS=1``
        transparently on read, so consumers see an ordinary uint8 0/1 raster.

        Args:
            x_stable: Boolean keep-array for the EW component (True = kept),
                as returned by ``FilterPipeline.compute``. None skips it.
            y_stable: Same for the NS component. None skips it.
            reference: Raster supplying CRS, transform and shape.

        Returns:
            Mapping of ``"ew"`` / ``"ns"`` to the written path. A component
            passed as None is absent from the mapping.
        """
        written: dict[str, Path] = {}

        for key, mask, out_path in (
            ("ew", x_stable, self.pa_ew_mask_path),
            ("ns", y_stable, self.pa_ns_mask_path),
        ):
            if mask is None:
                continue

            write_binary_raster(mask, reference.transform, reference.crs, out_path)
            written[key] = out_path

        return written

    @gmc_profile("gmc.pair.extract_raw_displacements", memprof=True)
    def extract_raw_displacements(
        self,
        save_plot: bool = True,
        target_resolution: float | None = None,
        resampling: str = "bilinear",
        canonical_bounds: "object | None" = None,
        canonical_grid_size: "tuple[int, int] | None" = None,
        out_dtype: str = "float32",
        out_nodata: float = 0.0,
    ) -> dict:
        """
        Extract and convert EW/NS displacements from ASP disparity raster to metres.

        Reads the 3-band final disparity raster (xDisp, yDisp, GoodPixMap in pixels),
        converts pixel values to metres using the raster resolution, flips the NS sign
        (ASP uses upper-left corner convention), saves individual EW/NS rasters,
        renames the NCC quality raster, computes displacement statistics, and optionally
        generates a 9-panel control figure.

        **Output files created:**

        - ``pa_ew_path``: EW displacement in metres
        - ``pa_ns_path``: NS displacement in metres
        - ``pa_cc_path``: Renamed quality raster (NCC)
        - ``pa_plot_raw_path``: Control plot (if ``save_plot=True``)
        - ``pa_stats_path``: JSON file with raw correlation statistics

        :param save_plot: If True, generate and save a 9-panel control figure.
        :type save_plot: bool
        :param target_resolution: If provided, resample EW, NS, and NCC outputs to this
            pixel size (in the pair's CRS units, typically metres) after extraction.
            Useful for homogenising multi-sensor archives (e.g. downsampling SPOT 1.5 m
            outputs to 3.0 m to match PlanetScope). ``None`` keeps native resolution.
        :type target_resolution: float or None
        :param resampling: Rasterio resampling algorithm name used when
            ``target_resolution`` is set. ``"bilinear"`` (default) gives smooth
            interpolation; ``"average"`` is physically appropriate for aggregating
            displacement fields.
        :type resampling: str
        :param canonical_bounds: Exact output bounds (rasterio BoundingBox) for the
            resampling step. When provided together with *canonical_grid_size*, forces
            all pairs to share the same pixel grid origin and extent, preventing
            sub-pixel misalignments between sensors. Typically computed via
            :meth:`~geomulticorr.core.session.Session._compute_canonical_grid`.
        :type canonical_bounds: rasterio.coords.BoundingBox or None
        :param canonical_grid_size: Exact output grid size ``(width, height)`` in pixels
            for the resampling step. Must be provided together with *canonical_bounds*.
        :type canonical_grid_size: tuple[int, int] or None

        :return: Full pair stats dictionary (persisted to JSON).
        :rtype: dict

        :raises AssertionError: If the disparity raster does not exist.
        """
        assert (
            self.pa_disparity_f_path.exists()
        ), f"Disparity raster not found: {self.pa_disparity_f_path}"

        # 1. Split bands from -F.tif
        # ASP writes 0 where there is no match but does not tag it as nodata: mask
        # it here, before geoutils does it with one UserWarning per pair.
        f = gu.Raster(str(self.pa_disparity_f_path), load_data=True)
        r = gu.Raster.from_array(
            np.ma.masked_equal(f.data, 0.0),
            transform=f.transform,
            crs=f.crs,
            nodata=0.0,
            area_or_point=f.area_or_point,
            tags=f.tags,
        )
        del f
        xDisp_px, yDisp_px, _ = r.split_bands(copy=True)

        # 2. Convert pixels → metres; NS sign convention (ASP uses UL-corner reference)
        res_x, res_y = r.res
        xDisp_m = xDisp_px * res_x
        yDisp_m = yDisp_px * res_y * -1.0

        # 3. Save EW and NS rasters
        xDisp_m.to_file(str(self.pa_ew_path), dtype=out_dtype, nodata=out_nodata)
        yDisp_m.to_file(str(self.pa_ns_path), dtype=out_dtype, nodata=out_nodata)
        logger.file(f"Saved EW displacement: {self.pa_ew_path.name}")
        logger.file(f"Saved NS displacement: {self.pa_ns_path.name}")

        # 4. Compute stats and persist to JSON under "raw_corr_stats"

        stats_dict = gmc_stats.save_raw_corr_stats(self)

        # 5. Control plot
        if save_plot:
            ncc = (
                gu.Raster(str(self.pa_cc_raw_path))
                if self.pa_cc_raw_path.exists()
                else None
            )
            fig = plot_show_raw_results(
                xDisp=xDisp_m,
                yDisp=yDisp_m,
                ncc=ncc,
                fig_name=self.pa_key,
            )
            # No bbox_inches="tight": it forces a second full renderer pass to
            # measure the bounding box, and plot_show_raw_results already calls
            # tight_layout(). Decimation for display is handled by that function's
            # preview_px default.
            fig.savefig(str(self.pa_plot_raw_path), dpi=150, format="JPEG")
            plt.close(fig)
            logger.save(f"Control plot saved: {self.pa_plot_raw_path.name}")

        # 6. Copy -F-ncc.tif → -F_CC.tif (keep original ncc file intact)
        if self.pa_cc_raw_path.exists() and not self.pa_cc_path.exists():
            shutil.copy2(self.pa_cc_raw_path, self.pa_cc_path)
            logger.file(f"Copied {self.pa_cc_raw_path.name} → {self.pa_cc_path.name}")

        # 7. Optional: resample EW, NS, and NCC to a common target resolution.
        # Resampling happens after pixel→metre conversion so displacement values are
        # already in metres when averaged/interpolated — not raw pixel offsets.
        # When canonical_bounds + canonical_grid_size are provided, pass them to
        # reproject() so all pairs snap to the same pixel grid (same origin and
        # exact dimensions), preventing off-by-one row/column mismatches between
        # sensors with different native resolutions (e.g. SPOT 1.5 m vs Planet 3 m).
        if target_resolution is not None:
            use_canonical = (
                canonical_bounds is not None and canonical_grid_size is not None
            )
            for path in [self.pa_ew_path, self.pa_ns_path, self.pa_cc_path]:
                if path.exists():
                    r = gu.Raster(str(path))
                    if use_canonical:
                        r_resampled = r.reproject(
                            bounds=canonical_bounds,
                            grid_size=canonical_grid_size,
                            resampling=resampling,
                            silent=True,  # already on that grid: nothing to do
                        )
                    else:
                        r_resampled = r.reproject(
                            res=target_resolution, resampling=resampling, silent=True
                        )
                    r_resampled.to_file(str(path), dtype=out_dtype, nodata=out_nodata)
            logger.info(
                f"Resampled EW/NS/NCC to {target_resolution} m ({resampling}): {self.pa_key}"
            )

        return stats_dict

    # def vectorize(self, epsg, output_pixel_size=None, method='average', write=True, crop='', cropFeatureNum=0):
    #     """
    #     create a points vector layer, mappable as a vector field in Qgis

    #     output_pixel_size : space between each point. By default, it is the pixel size of the pair disparity map
    #     method  : algorithm to use to resample the data (is a output_pixel_size value is given)
    #     """

    #     # Get vector components - unit = pixels and referential = matrix (Y top is Y min)
    #     if crop == '':
    #         initial_dx = self.get_dispX_geoim()
    #         initial_dy = self.get_dispY_geoim()
    #     else:
    #         disp = rt.Open(self.pa_disparity_f_path, geoExtent=crop, featureNum=cropFeatureNum, load_pixels=True, nBands=[1,2])
    #         initial_dx, initial_dy = disp.splitBands()

    #     initial_pixel_size_x, initial_pixel_size_y = initial_dx.getPixelSize()

    #     # Modify the original displacement rasters by resampling them with output resolution asked
    #     if output_pixel_size != None:
    #         dx_in_pixels = initial_dx.resize(output_pixel_size, method=method)
    #         dy_in_pixels = initial_dy.resize(output_pixel_size, method=method)

    #     # Elsewhere, we will work on a copy of the original displacement rasters
    #     else:
    #         dx_in_pixels = initial_dx.copy()
    #         dy_in_pixels = initial_dy.copy()
    #         output_pixel_size = initial_pixel_size_x

    #     # Get metadata
    #     _, nRows, nCols = dx_in_pixels.getShape()

    #     # Convert displacements in meters
    #     dx_in_meters = dx_in_pixels * initial_pixel_size_x
    #     dy_in_meters = dy_in_pixels * initial_pixel_size_y

    #     # Switch the displacements if the pair is reversed
    #     if self.pa_left.th_year > self.pa_right.th_year :
    #         dx_in_meters *= -1
    #         dy_in_meters *= -1

    #     # Compute vector norm (magnitude) in meters
    #     d_in_meters = (dx_in_meters ** 2 + dy_in_meters ** 2) **0.5

    #     # Convert into annual velocity using decimal dt for precision
    #     dx_in_meters_per_year = dx_in_meters / self.pa_dt_years
    #     dy_in_meters_per_year = dy_in_meters / self.pa_dt_years
    #     d_in_meters_per_year  = d_in_meters  / self.pa_dt_years

    #     # Compute displacement geographic direction (vector orientation)
    #     array_complex_dx_dy = np.apply_along_axis(lambda args: [complex(*args)], 0, [dx_in_meters.array,dy_in_meters.array]).reshape(nCols, nRows)
    #     array_direction = np.angle(array_complex_dx_dy, deg=True)
    #     direction = d_in_meters.copy()
    #     direction.array = array_direction

    #     # Make a big GeoIm with all this lovely dataset
    #     to_vectorize = rt.stack([
    #         dx_in_pixels,
    #         dy_in_pixels,
    #         dx_in_meters,
    #         dy_in_meters,
    #         d_in_meters,
    #         dx_in_meters_per_year,
    #         dy_in_meters_per_year,
    #         d_in_meters_per_year,
    #         direction
    #     ])

    #     # Use the vectorize raster_tools function to make a vector point on each pixel
    #     # with an attribute column with the pixel value for each band (here we got 9 band)
    #     vectors = rt.vectorize(to_vectorize).set_crs(epsg=epsg)
    #     vectors.columns = [
    #             'dx_in_pixels',
    #             'dy_in_pixels',
    #             'dx_in_meters',
    #             'dy_in_meters',
    #             'd_in_meters',
    #             'dx_in_meters_per_year',
    #             'dy_in_meters_per_year',
    #             'd_in_meters_per_year',
    #             'direction',
    #             'geometry']

    #     # Write vector layer in geopackage
    #     if write == True:
    #         current_vector_layer_name = f"{output_pixel_size}_{self.pa_key}"
    #         vectors.to_file(self.pa_vect_path, layer=current_vector_layer_name+'shift')

    #         # Copy .qml file
    #         template_style = Path(Path(__file__).parent, 'resources', 'map_styles', 'vector-field_style_1.qml')
    #         target_style = str(self.pa_vect_path)[:-5]
    #         cp_command = f"cp {template_style} {target_style}.qml"
    #         os.system(cp_command)

    #     return vectors

    def pa_full(
        self,
        epsg,
        corr_algorithm=2,
        corr_kernel_size=7,
        corr_xthreshold=10,
        vector_res=20,
        method="average",
        metric_eval="ncc",
    ):
        """
        Execute the full pair processing pipeline (legacy method).

        .. warning::
            This method is deprecated. Use individual workflow methods or the
            modern corrections pipeline instead.

        Runs all processing steps in sequence: clipping, correlation, data migration,
        quality evaluation, magnitude computation, and vectorization.

        :param epsg: EPSG code for vector output CRS.
        :type epsg: int

        :param corr_algorithm: ASP algorithm code.
        :type corr_algorithm: int

        :param corr_kernel_size: Correlation kernel size.
        :type corr_kernel_size: int

        :param corr_xthreshold: Cross-correlation threshold.
        :type corr_xthreshold: float

        :param vector_res: Output vector point spacing in metres.
        :type vector_res: int

        :param method: Resampling method for vectorization ("average", etc.).
        :type method: str

        :param metric_eval: Quality metric ("ncc", etc.).
        :type metric_eval: str

        :return: True if all steps completed successfully.
        :rtype: bool
        """

        # Clip
        self.clip()

        # Corr
        self.corr(corr_algorithm, corr_kernel_size, corr_xthreshold)

        # Save
        self.save_corrdata()

        # Eval
        self.corr_eval(corr_kernel_size=corr_kernel_size, metric=metric_eval)

        # Magn
        self.compute_magnitude()

        # Vectors
        self.vectorize(epsg, output_pixel_size=vector_res, method=method)

        return True

    ### Analyze of the displacement fields

    # def get_moving_areas(self, n_clusters=2, mode='m', save=True):

    #     """
    #     Make a segmentation of a displacement
    #     raster with K-Means clustering
    #     """

    #     outpath = Path(self.pa_path, f"KMe_N{n_clusters}_{self.pa_key}.tif")

    #     # Check if the raster is already existing
    #     if outpath.exists():
    #         return rt.geoim.Geoim(outpath)

    #     # Get the interesting GeoIm
    #     disp = self.get_interesting_geoim(mode)

    #     # Extract his array
    #     disp_ar = disp.array

    #     # Reshape for the clustering
    #     disp_arX = disp_ar.reshape(-1,1)

    #     # Create the classifier
    #     k_means_classifier = cluster.KMeans(n_clusters=n_clusters, n_init=10)

    #     # Fit to the data
    #     k_means_classifier.fit(disp_arX)

    #     # Get the labels
    #     clusters_labels = k_means_classifier.labels_

    #     # re-switch the classified vector as image (2D array)
    #     cluster_disp_ar = clusters_labels.reshape(disp_ar.shape)

    #     # Assign this array to a new geoim
    #     cluster_disp = disp.copy()
    #     cluster_disp.array = cluster_disp_ar

    #     # Save it
    #     if save:
    #         cluster_disp.save(str(outpath))

    #     return cluster_disp

    # def denoise_moving_areas(self, operator_size=30, n_clusters=2, mode='m', save=True):
    #     """
    #     Create new raster of moving areas, normally with less noise
    #     """

    #     # Build output filepath
    #     outpath = Path(self.pa_path, f"KMe_N{n_clusters}_Un-{operator_size}_{self.pa_key}.tif")

    #     # Build a morphological operator
    #     operator = np.ones((operator_size, operator_size))

    #     # Get the moving areas from displacement field by k-means clustering
    #     mas = self.get_moving_areas(n_clusters, mode)

    #     # Extract the array and convert it compatible with the operator
    #     mas_ar = mas.array.astype('uint8')

    #     # Denoise
    #     mas_denoised_ar = cv.morphologyEx(mas_ar, cv.MORPH_OPEN, operator)

    #     # Build a new geoim and change his array
    #     mas_denoised = self.get_moving_areas().copy()
    #     mas_denoised.array = mas_denoised_ar

    #     # Save
    #     if save:
    #         mas_denoised.save(str(outpath))

    #     return mas_denoised

    def vectorize_moving_areas(self, epsg=21781, min_surf="", n_clusters=4, mode="m"):
        """
        Create vector polygon layer from moving areas (K-Means clustering result).

        Vectorizes the classified raster (from K-Means clustering; see ``get_moving_areas``)
        into polygon geometries, filters by minimum surface area, and saves to a GeoPackage.

        **Prerequisites:**

        - A classified raster must exist: ``KMe_N<n_clusters>_<pa_key>.tif``
          (generated by ``get_moving_areas`` method)

        **Output files:**

        - GeoPackage with polygon geometries
        - Optional minimum surface filter applied if ``min_surf`` is provided

        :param epsg: Target EPSG code for output CRS (default: 21781 = CH1903+).
        :type epsg: int

        :param min_surf: Minimum polygon surface area in km² to retain (empty string = no filter).
        :type min_surf: str or float

        :param n_clusters: Number of clusters used in K-Means classification.
        :type n_clusters: int

        :param mode: Displacement mode ("m", "x", "y", etc.; for future use).
        :type mode: str

        :return: None

        :raises FileNotFoundError: If the classified raster does not exist.
        """
        mask = None
        with rasterio.Env():
            target_path = str(
                Path(self.pa_path, f"KMe_N{n_clusters}_{self.pa_key}.tif")
            )
            with rasterio.open(target_path) as src:
                image = src.read(1)  # first band
                results = (
                    {"properties": {"raster_val": v}, "geometry": s}
                    for i, (s, v) in enumerate(
                        shapes(image, mask=mask, transform=src.transform)
                    )
                )
        geoms = list(results)
        gpd_polygonized_raster = gpd.GeoDataFrame.from_features(geoms).set_crs(
            epsg=epsg
        )
        if min_surf != "":
            gpd_polygonized_raster = gpd_polygonized_raster[
                gpd_polygonized_raster.area / 1000 > min_surf
            ]
            output_path = str(
                Path(
                    self.pa_path,
                    f"{self.pa_key}_classif-{n_clusters}_min-surf-{min_surf}.gpkg",
                )
            )
        else:
            output_path = str(
                Path(self.pa_path, f"{self.pa_key}_classif-{n_clusters}.gpkg")
            )
        gpd_polygonized_raster.to_file(output_path)

    def get_interesting_geoim(self, mode):
        """
        Retrieve the raster corresponding to a requested displacement or velocity mode.

        Provides a unified interface for accessing different raster types (displacement,
        velocity, or component-specific). Useful for generalized analysis workflows.

        **Supported modes:**

        - ``m``: Displacement magnitude (metres)
        - ``x``: EW displacement (metres)
        - ``y``: NS displacement (metres)
        - ``vm``: Velocity magnitude (metres/year)
        - ``vx``: EW velocity (metres/year)
        - ``vy``: NS velocity (metres/year)

        :param mode: Mode identifier (case-insensitive).
        :type mode: str

        :return: Raster object for the requested mode.
        :rtype: geoutils.Raster

        :raises ValueError: If the mode is not recognized.
        """
        match mode.lower():
            case "m":
                x, y = self.get_xDisp_raster(), self.get_yDisp_raster()
                return _derived.magnitude(x, y)
            case "x":
                return self.get_xDisp_raster()
            case "y":
                return self.get_yDisp_raster()
            case "vm":
                x, y = self.get_xDisp_raster(), self.get_yDisp_raster()
                return _derived.velocity(_derived.magnitude(x, y), self.pa_dt_years)
            case "vx":
                return self.get_xVel()
            case "vy":
                return self.get_yVel()
            case _:
                raise ValueError(
                    f"Unknown mode {mode!r}; expected one of m, x, y, vm, vx, vy"
                )

    def get_slice(self, geoLine, mode="m"):
        """
        Extract displacement values along a linear geomultifeature.

        Samples a cross-section of displacement or velocity values at regular intervals
        along a provided line geometry. Useful for profile analysis and transect studies.

        :param geoLine: Linear geometry; can be a GeoSeries, GeoDataFrame,
                        shapely LineString, file path, or coordinate pair (A, B).
        :type geoLine: gpd.GeoSeries, gpd.GeoDataFrame, shapely.geometry.LineString, str, Path, or tuple

        :param mode: Displacement/velocity mode ("m", "x", "y", "vm", "vx", "vy").
        :type mode: str

        :return: Cross-section values along the line.
        :rtype: array-like
        """
        return self.get_interesting_geoim(mode).inspectGeoLine(geoLine)

    def get_slices(self, geoLine, ribLength, ribStep, ribOrientation="v", mode="m"):
        """
        Extract displacement profiles perpendicular to a linear feature.

        Creates perpendicular "ribs" (transects) at regular intervals along a provided
        line, sampling displacement or velocity values. Useful for geomorphic feature
        analysis (e.g., glacier flow across a centerline).

        **Profile parameters:**

        - ``ribLength``: Total rib length (metres)
        - ``ribStep``: Spacing between ribs along the feature (metres)
        - ``ribOrientation``: Direction perpendicular to the feature ("v" = vertical, "h" = horizontal)

        :param geoLine: Linear geometry (GeoSeries, GeoDataFrame, LineString, path, or tuple).
        :type geoLine: gpd.GeoSeries, gpd.GeoDataFrame, shapely.geometry.LineString, str, Path, or tuple

        :param ribLength: Total length of each perpendicular rib (metres).
        :type ribLength: float

        :param ribStep: Spacing between ribs along the centerline (metres).
        :type ribStep: float

        :param ribOrientation: Rib orientation ("v" or "h"; default "v").
        :type ribOrientation: str

        :param mode: Displacement/velocity mode ("m", "x", "y", "vm", "vx", "vy").
        :type mode: str

        :return: Transect profiles with displacement values.
        :rtype: array-like
        """
        return self.get_interesting_geoim(mode).inspectRibsAlongthumb(
            geoLine, ribLength, ribStep, ribOrientation
        )
