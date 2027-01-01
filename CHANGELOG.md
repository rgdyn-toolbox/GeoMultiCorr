# Changelog

## [0.9.7] — 2027-01-01

### Removed
- **Example notebooks.** The `notebooks/` folder now lives in the
  [geomulticorr-demo](https://github.com/rgdyn-toolbox/geomulticorr-demo) repository. The package is unchanged: neither the wheel nor the
  sdist ever included them.

## [0.9.6] — 2026-12-26

### Added
- **Final corrected figure.** `apply_pairs_corrections` writes `<pa_key>_final_disp.jpg` for each
  pair (`plot_show_final_results`): the corrected maps in the layout **and at the colour scale of
  the raw figure**, with the NMAD before → after in the title (on stable ground when masks are
  used, otherwise on all pixels). The `_corrections_disp.jpg` dashboard is still written: its
  own, tighter scale shows what the corrections left.
- `shared_disp_limit(xDisp, yDisp)`: the colour limit used by both figures.
- **How much did the corrections gain?** `Session.plot_corrections_summary()` draws the NMAD of
  each pair before vs after the corrections (coloured by sensor) and the gain of each step, and
  writes it to `<pz>/figures/corrections/`. `plot_correction_gain(pair_stats)` shows one pair step
  by step. Both use the stable ground when masks were used, and read the stats JSON only.
- `Session.corrections_gain_frame()`: the table behind these figures, one row per pair, step and
  component.
- `gmc correct` records the gain (`gain_*`) and its figure, which the report shows.
- **Docstring check.** A `pydoclint` pre-commit hook, also run by CI, asks for reST docstrings
  (`:param:`, `:returns:`, `:raises:`, without `:type:`: the types come from the signature).
  `.pydoclint-baseline.txt` lists the violations older than the hook, so that only new ones fail.
- **Similarity control figure.** `Session.plot_similarity_pair(pz, left_key, right_key)` draws both
  images of a measured couple and the density of their pixel values on stable ground, with the
  1:1 line and the indices (R², Pearson, Spearman, `trial_peak_median`, `coh_mean`). It uses the grid,
  the moving areas and the indices of the stored run, and warns when the images changed since. The
  figure goes to `<pz>/figures/similarity/`. The plot itself, `plot_similarity_pair(left, right, mask)`,
  takes any two arrays.
- `compute_thumbs_similarity(pair_plots=n)`, also a key of the `similarity` section of `gmc`: write
  this figure for the `n` best and the `n` worst couples.
- **`similarity_validation` writes its figures** (`plots=True`, `formats=`), in `<pz>/figures/similarity/`:
  the indices against what ASP achieved and, with `validation=True`, the similarity before vs after
  correlation, as a table for all the indices and with one point per pair for `trial_peak_median`,
  `coh_mean` and `trial_valid_frac` (`plot_similarity_before_after`).
- `similarity.validation.before_after_frame()`: the per-pair table behind these figures. The matched
  table also has the NMAD of each component (`nmad_corr_ew_m`, `nmad_corr_ns_m`).
- `similarity.raster.read_couple()`: two images on one grid with their stable-ground mask, as `compare_rasters` measures them.
- **Packaging for PyPI.** `pyproject.toml` now declares the runtime `dependencies` (numpy, scipy,
  pandas, geopandas, shapely, pyproj, rasterio, pyogrio, xarray, rioxarray, affine, dask,
  rasterstats, scikit-image, scikit-learn, matplotlib, plotly, ipywidgets, ipyleaflet, rich,
  requests, geoutils 0.2.5). Before, `pip install` gave a package that failed on import.
  - New extra `download` (pystac, pystac-client, planetary-computer, earthengine-api, geemap,
    teledetection) for `data_sources/`.
  - `pyyaml`, `pydantic>=2` and `jinja2` are main dependencies, so `gmc` works after a plain
    `pip install geomulticorr` (it failed on `pydantic` before). The `cli` extra is removed; the
    `report` extra keeps only `plutoprint`, for PDF reports.
  - `.github/workflows/publish.yml`: a published GitHub release uploads to PyPI, a manual run to
    TestPyPI (trusted publishing). It first checks that the tag matches `__version__`, runs
    `twine check` and installs the wheel in a clean venv (`import geomulticorr`, `gmc --help`).
  - `[project.urls]`: homepage, documentation, changelog.
  - The sdist holds only `geomulticorr/`, `tests/` and README, LICENSE, CHANGELOG, CITATION
    (`only-include`): 5.8 MB instead of 153 MB, which was over PyPI's 100 MB limit (it picked up
    untracked notebooks and `docs/`).
  - The distribution name is lowercase, `geomulticorr`.

### Changed
- The docstrings of `utils/gmc_functions.py`, `utils/_durations.py` and `utils/_grid.py` follow
  this format, and three functions of `gmc_functions.py` got their missing type hints. The rest of
  the package is still to be converted.
- **The `_corrections_disp.jpg` dashboard fills its 3×3 grid**: the displacement density and the
  histograms are drawn twice, for all the corrected pixels and for the stable area only. The two
  densities share their cells and colour scale, the two histograms their displacement axis and bars.
- The colour limits of the raw figure are rounded up to 1 m instead of 10 m, so small
  displacements are easier to see. Raw figures written before have another scale: run the
  extraction with `overwrite=True` to compare them with the final ones.
- **GDAL (`osgeo`) is optional when installed with pip**, which cannot install its Python bindings.
  pixi, conda (`gmc_env.yml`) and conda-forge still install it. Without it, `import geomulticorr`
  works; `Thumb.get_ds()` raises an `ImportError` that says how to install GDAL, and the GDAL metadata
  lookup of `supported_sensors` returns `{}`, so the sensor date comes from the file name and the
  sidecar files. rasterio and pyogrio wheels bring their own GDAL library, so reading and writing
  are not affected.
- `pyogrio` is pinned `>=0.12,<0.13` for pip too, as in `pixi.toml` and `gmc_env.yml` (GDAL 3.13 with
  pyogrio 0.13 fails writing GeoPackage fields). pip used to pick 0.13.
- The licence is a PEP 639 expression, `license = "AGPL-3.0-or-later"` with
  `license-files = ["LICENSE.md"]`; the licence classifier is removed (hatchling refuses both) and
  the build needs `hatchling>=1.27`.

### Fixed
- Correcting a pair again with other steps no longer keeps the steps of the previous run in its
  stats JSON. This also corrects `pa_n_corrections` when it is computed from that file.
- The NMAD figure of the report said "stable ground" but shows all the valid pixels: the text is
  corrected.
- The "± 1 NMAD" ellipse of the displacement figures was drawn at half its size.
- Histograms of the displacement figures (raw, final, dashboard and correction steps): both
  components, or before and after, now use bars of the same width, and the highest bars are no
  longer cut.
- Colour limits of the displacement figures no longer count nodata pixels as zeros.
- **Licence metadata agrees everywhere: AGPL-3.0-or-later.** `.zenodo.json` said `agpl-3.0-only`,
  while `LICENSE.md`, the file headers ("or any later version"), `CITATION.cff` and `pyproject.toml`
  say "or later"; Zenodo reads `.zenodo.json` first, so the archived versions showed the wrong
  licence. The leftover CC BY-NC-ND badge (`by-nc-nd.svg`), which contradicts the AGPL, is removed.

## [0.9.5] — 2026-12-26

### Added
- `core/_batch_report.py`: shared console output of the batch methods. `log_skipped` and
  `log_failures` print one warning with the count and the first items, `log_done` prints the
  closing line (duration and counts), and `BatchWarnings` counts the Python warnings raised per
  item and shows them as one line per batch. It respects the user's warning filters and `-W error`.
- `tests/core/test_batch_report.py`: 18 tests, with extraction and corrections run on a synthetic
  project that has a normal pair, a pair without any valid pixel and missing pairs.

### Changed
- **Batch methods print their main steps only.** `extract_pairs_raw_displacements`,
  `apply_pairs_corrections` and `write_derived_rasters` print a start line, the progress bar
  (unchanged), one warning for all the skipped pairs, and an end line such as
  `Extraction done in 0:11 — 3 extracted, 2 skipped`. The summary tables are unchanged, and
  `verbose=True` still shows the per-pair messages.
- `TIOInversion.prepare_inversion` prints its settings on one line and one closing line instead of
  one line per written file; `post_process` prints counts instead of one line per date. Pairs
  without stats (quality weights, NMAD filter) and weights that could not be saved give one
  warning each time, not one per pair.
- `sieve_bulk`, `register_existing_thumbs`, `prepare_pairs_correlation` and the stat columns
  sync report skipped or changed items once, after the loop.
- The full list of failed items of a batch goes to the debug level. The file level used since
  0.9.3 also prints on the console.

### Fixed
- **A pair without any valid pixel no longer fails in extraction** with "Invalid vmin or vmax": its
  figure is drawn with empty panels, and `apply_pairs_corrections` refuses the pair with "Too few
  valid/stable pixels". `compute_shift` returns NaN when there is no stable valid pixel.
- Python warnings of extraction, corrections and statistics are fixed at the source: the zeros ASP
  writes where it found no match are masked when `-F.tif` is read, values equal to nodata are
  masked before a corrected raster is built, statistics no longer pass masked arrays to
  `np.median`/`np.percentile`, and the deprecated `Raster.save` is replaced by `to_file`. The
  output rasters and statistics do not change.

## [0.9.4] — 2026-12-22

### Added
- **ASP is found through pixi.** `pixi.toml` runs `scripts/activate_asp.sh` on activation: when
  `ASP_HOME` points at an unpacked ASP release, its `bin/` is appended to `PATH` in every pixi
  environment (`pixi shell`, `pixi run`). Set `export ASP_HOME=...` once in `~/.bashrc` instead of
  adding the folder to `PATH`; a new ASP release only changes that path. The folder is appended,
  never prepended, because ASP ships its own `gdal*` tools and `python` and must not shadow the
  environment's. With `ASP_HOME` unset nothing changes and `ASP()` raises its usual
  "unable to find ASP executable" error. `pixi.toml` holds no machine-specific path.

### Changed
- **The pixi environments are named `gmc-usr` (users) and `gmc-dev` (users + pytest,
  pytest-cov, black, flake8, mypy, pre-commit)**, replacing `default` and `dev`. Pixi accepts only
  lowercase letters, digits and dashes in an environment name, so there is no `gmc_usr`. The
  implicit `default` environment cannot be removed: it stays in the same solve group as `gmc-usr`
  (it never resolves differently) and is not meant to be installed. Use `pixi install -e gmc-usr`
  or `-e gmc-dev`, `pixi shell -e gmc-dev`, `pixi run -e gmc-dev test`. The environment folder is
  now `.pixi/envs/gmc-dev/`.
- `tests.yml` installs the `gmc-dev` environment (`environments: gmc-dev`, `pixi run --locked
  -e gmc-dev pytest ...`). The README and CONTRIBUTING use the new names.
- The workspace can be registered once (`pixi workspace register --name gmc`) and activated
  from any folder with `pixi shell -w gmc -e gmc-dev`.

## [0.9.3] — 2026-12-21

### Added
- `BatchProgress` can draw its live bar with `tqdm` instead of `rich`: pass `backend="tqdm"`,
  call `set_progress_backend("tqdm")` or set `GMC_PROGRESS_BACKEND=tqdm`. `rich` stays the default.
- **pixi environment** (`pixi.toml` + `pixi.lock`): `pixi install` for users, `pixi install -e dev`
  for developers (pytest, pytest-cov, black, flake8, mypy, pre-commit). GeoMultiCorr is installed
  editable in both. `gmc_env.yml` stays for conda/micromamba users. `.gitattributes` marks
  `pixi.lock` as generated (no diff, no 3-way merge).
- `.github/scripts/build_code_map.py`: builds an interactive map of the package code with Graphify
  (staging copy of `*.py` only; the repository is never written).

### Changed
- **Batch loops in `core/` use `BatchProgress`** (TO_DO/05 A.1–A.3). The six raw `rich`
  `Live`/`Progress` blocks of `session.py` (`prepare_pairs_correlation`,
  `launch_pairs_correlation`, `sync_after_cluster`, `reset_outputs`, `sieve_bulk`, ...) and the
  `tqdm` loops of `compute_thumbs_similarity`, the similarity-after-correlation loop,
  `Pzone.get_moving_areas`, `Spine` rib figures and `Xzone.get_disp_overview` now draw one
  `BatchProgress` bar. `progress=False` builds no bar at all.
- Failed items of a batch loop are reported once, after the loop: one warning with the count and
  the first three (`"Similarity: 3 failed: ..."`), and one file-level line per item. Before, one
  warning per item scrolled the bar away.
- Dry-run commands of `launch_pairs_correlation` and the "correlation parameters changed —
  regenerating" message of `prepare_pairs_correlation` log with `ALWAYS`, so they stay visible
  through the bar. `ASP.clean_pair_directory(dry_run=True)` logs each file at
  the file level; the caller logs the total. The similarity parameter fingerprint moved to debug.
- `import geomulticorr` no longer loads `rich.live`/`rich.progress`: `sklearn` (which imports
  `rich.progress` from 1.9) is imported inside `Pzone.cluster_addition` only, and the unused
  `from sklearn import cluster` of `pair.py` is gone. The strict xfail on
  `test_importing_geomulticorr_does_not_load_rich_live` is removed.
- README and CONTRIBUTING describe the pixi route first; the README shows pre-commit and tests
  badges.

### Fixed
- `gmc_env.yml` pins `gdal`/`libgdal` 3.12 and `pyogrio` 0.12: GDAL 3.13 with pyogrio 0.13 fails
  writing GeoPackage fields. Keep in step with `pixi.toml`.

### CI
- `tests.yml` installs the `dev` pixi environment from `pixi.lock` (`setup-pixi`, `--locked`)
  instead of the micromamba lock in `ci/`. Pull-request runs are limited to PRs into `main`.
- New `pre-commit.yml` workflow: `pre-commit run --all-files --show-diff-on-failure` on pushes
  to `main` and PRs into `main`, with the hook environments cached.

## [0.9.2] — 2026-12-01

### Added
- **`update_pairs` records the pairing recipe.** Every call is written to
  `<pz>/image_correlation/pairing_recipe_<pz>[_<type>].json`, one file per pzone and image type.
  Before, the recipe (for example PlanetScope `redundancy`, then SPOT with `append=True`, then
  `similarity` bridges) lived only in the notebook or the kernel.
  - Each call has its `seq`, every `update_pairs` argument as applied (`"2Y"` is stored as `730`;
    `couples` as `[left, right]` lists), the pairs it produced (`pa_keys`, `n_pairs`), `n_added`
    (those not already in the layer), its figure, and `similarity_run` when it used the
    similarity trace.
  - `append=False` rewrites the Pairs layer, so it also resets the recipe to that one call. It
    empties the recipes of the other pzones and types too, since their pairs left the layer.
  - New Pairs column **`pa_strategy` = `"<seq>:<strategy>"`**: the call that created each pair.
    A pair produced again by a later `append=True` call keeps its first value. `backfill_keys`
    adds the column as `""` to older layers.
  - `update_pairs(save_figure=True, figure_view="network", figure_formats=("png",))` saves a
    figure of the pairs the call produced, in `<pz>/figures/pairs/`, named like
    `save_pairs_figure` plus `_call<seq>`.
  - `Session.load_pairing_recipe(pz, image_type)` and `Session.pairing_recipe_path(...)` read
    the file. `utils/_pairing_recipe.py` has `recipe_table` (one row per call) and `replay_params`
    (the arguments of each call, ready for `update_pairs(**p)`).
  - A write or figure failure is logged, never raised. The seven-key `_last_pairs_params` stash
    still splats into `update_pairs`.
  - `gmc pairs` saves each call's figure, reads the recipe back into `records/pairs.json`
    (`summary["recipes"]`), and the report shows a "Pairing recipe" table per pzone.
- **`load_moving_areas` accepts a list of sources** (paths, `(path, layer)` tuples, `gu.Vector`,
  GeoDataFrames), each in its own CRS: for example a rock-glacier inventory plus urban areas.
  They are reprojected to the session CRS and stored as one layer with an `origin` column (the file
  name, or `<type>#<index>` for an object). New `dissolve=False` merges the features of each
  source. In the CLI, `prepare.moving_areas.source` may be a list, and `dissolve` is a new field.
- **`prepare_pairs_correlation` writes the effective correlation plan** (new `write_plan=True`;
  `correlate.write_plan` in the CLI). The file is
  `<pz>/image_correlation/correlation_plan_<name>[_<type>]_effective.json`, one per pzone and
  image type. It records the parameters each pair actually got after `scalar → group → override`,
  so a run started with scalar arguments alone now leaves a trace.
  - `<name>` is the input plan's name, or `prepared` without one. The input plan is never
    overwritten.
  - Pairs that took no plan group are in the group `scalar`. Each pair row keeps its facts,
    `source`, the resolved `params`, and `action` (`written`, `reused`, `skipped (complete)`).
  - `corrparams_frame_from_plan` replays the file, because it now looks each pair's group up by
    the `group` the plan records.
  - A write failure is logged, never raised.
  - The `gmc correlate` record and the report show the plan's groups as one table per pzone.
- **Key columns in the geodatabase.** `Thumb.to_pdserie` now writes `th_key`, and
  `Pair.to_pdserie` writes `pa_key`, `pa_left_key` and `pa_right_key` (the two thumbs' `th_key`),
  so nothing downstream has to parse paths or the `__` key. `split_pa_key()` (in `core/pair.py`)
  is the only parser of `pa_key`; `Pair(path)` uses it.
- **`th_signed_angle` (Thumbs) and `pa_signed_angle` (Pairs)**: float columns, `nan` for now.
  They are placeholders for the signed view angle, which is not looked up yet.
- **`Session.backfill_keys(pz_name="", overwrite=False)`** fills the key columns of rows written
  before them, from `th_path` / `pa_path`, and adds the two angle columns. It is idempotent. Old
  `pa_key`s (without `__`) are kept as they are, with a warning: recreate those pairs with
  `update_pairs`.
- **`create_project(root, epsg=None, template="empty", overwrite=False)` and
  `create_geodatabase(path, epsg=None, overwrite=False)`** (exported from `geomulticorr`).
  - The geodatabase is built from code: every layer has zero rows and the CRS you give. Only
    the QGIS styles are copied.
  - `overwrite=True` keeps the old geodatabase as `GMC_geodatabase_<name>_backup-<time>.gpkg`.
- `THUMB_LAYER_COLUMNS` / `PAIR_LAYER_COLUMNS`: the columns of the two layers in one place. A
  schema test checks them against `to_pdserie` and both shipped templates.
- `tools/update_gpkg_templates.py`: adds missing schema columns to the shipped templates and fixes
  stale OGR feature counts. Re-run it after adding a column.

### Changed
- **New projects get an empty geodatabase in the session CRS by default.**
  - Before, `open_gmc_session()` copied the "project" template: it was in EPSG:2154 and held
    3 292 Geomorphs and 3 259 Protomap rows from a past project.
  - The old content is still there with `template="project"` (new argument of
    `open_gmc_session` / `Session`, and `project.template` in the CLI) or `empty_geodatabase=False`.
  - Because the stored CRS now equals the session CRS, `insert_pzone` no longer stores the polygon
    in EPSG:2154. That mismatch was the cause of the "502 columns" grid in UTM projects.
- The shipped templates now carry `th_key`, `th_res`, `th_type`, `th_signed_angle`, `pa_key`,
  `pa_left_key`, `pa_right_key`, `pa_type`, `pa_signed_angle` and `pa_strategy`. They are no longer in WAL mode,
  and the empty one went from 19 MB to 0.4 MB.

### Fixed
- **A project created in an existing empty folder got no `.qgz`**, so the next `open_gmc_session`
  refused it. `Session` now creates projects through `create_project` (one code path), and
  restores a missing mapset when it opens such a project.

## [0.9.1] — 2026-11-25

### Changed
- **`apply_pairs_corrections`: corrections are fitted on stable ground only, and moving ground
  stays in the output. The corrected maps change.** Every mask now has a role. `quality` masks
  (`CCFilter`, `OutlierFilter`, `SnowMask`, `CloudMask`, `ShadowMask`) remove a pixel from the
  fit and from the output. `fit` masks (`StableAreaMask`, `SlopeMask`) remove it from the fit
  only, so a `StableAreaMask` no longer erases the moving ground and `SlopeMask` no longer blanks
  steep pixels. Re-run with `overwrite=True` to refresh existing projects.
  - New `moving_areas="auto"` argument (also `CorrectConfig.moving_areas` in the CLI): when
    no `StableAreaMask` is given, the pzone's stored moving areas are added to the fit side.
    `None` restores the old behaviour.
  - `TIOInversion(filter_pipeline=...)` applies the `quality` masks only.
  - New API: `FilterPipeline.compute_split`, `apply_quality`, `as_pipeline`, `mask_raster`.
- **The per-pair fit masks are now `<pa_key>-F_EW_stable.tif` / `<pa_key>-F_NS_stable.tif`**
  (same 1-bit content as the former `-F_EWmask.tif` / `-F_NSmask.tif`, which were quality-only
  before the change above). The old files are no longer read or written. `pair.pa_ew_mask_path`
  / `pair.pa_ns_mask_path` keep their names. With `overwrite=False`, a pair that only has the
  old files is corrected again.

### Added
- **`Session.write_derived_rasters(criterias, image_type, products, overwrite)`** writes, on demand,
  float32 rasters (nodata `-9999`) next to the corrected maps: `-F_MAG_corr.tif` (magnitude, m),
  `-F_VEL_corr.tif` (m/yr), `-F_EW_VEL_corr.tif` and `-F_NS_VEL_corr.tif` (components, m/yr).
  Backed by `Pair.write_derived` and `pair.derived_path()`; the formulas are shared with
  `Pair.get_interesting_geoim`. CLI: `correct: {derived: [...]}`.
- **`InversionExtractor.extract`** accepts a `GeoDataFrame` (or `geoutils.Vector`) as well as a path,
  `keep_attributes=True` (the input's columns are carried into the long and wide results) and
  `stats=(...)` to choose the statistic columns.
- **Stable-ground statistics.** New stats sections `raw_corr_stats_stable`,
  `correction_stats_stable` and `final_corrected_stats_stable` (NMAD and the rest, on the fit
  pixels only), the Pairs columns `pa_{ew,ns}_nmad_stable_{raw,corr}` (`STABLE_STATS_SYNC`), and
  a stable-NMAD column pair in the console summary. The existing sections still cover every
  valid pixel.

### Fixed
- **`InversionExtractor.extract` returned the buffer, not the point.** A point layer used with
  `buffer_m` came back with buffer polygons as geometry; the result now carries the input
  geometries (the buffer only measures), and the input attributes are no longer dropped.
  `gpkg_path=` still works but is deprecated in favour of `source`.
- `apply_pairs_corrections(filter_pipeline=<single mask>)` failed silently on every pair.
- **`apply_pairs_corrections` memory.** Each pair is processed in its own function, so its
  rasters, masks and fitted surfaces are released when it ends instead of when the next pair
  overwrites them. The loop also runs `gc.collect()` and returns freed heap to the OS after
  every pair (`malloc_trim` on Linux), and each control figure is cleared and closed even when
  saving fails. Measured on 4 Mpx synthetic pairs, the RSS after the run drops from 990 MB to
  449 MB without plots, and a GUI matplotlib backend (Qt) grows by ~35 MB per pair instead of ~270 MB.
  The corrected rasters are bit-identical.

## [0.9.0] — 2026-11-20

### Added
- **Georeferenced Planet thumbnails: `georeference_thumbnails(thumbs, images_gdf)`**
  (`geomulticorr.data_sources`). It turns the free PNG quicklooks into RGB + alpha GeoTIFFs
  (`<image_id>.tif`), using the footprints from the search frame or the GPKG it was saved to.
  - A thumbnail is the footprint's EPSG:3857 bounding box, drawn north-up with square pixels and
    letterboxed into the frame. The geotransform is therefore exact from the footprint
    (`thumbnail_transform`), with no corner detection. The alpha channel only checks it: the
    footprint/alpha IoU, ~0.98 on real thumbnails, is reported in `iou`, with a warning below
    `min_iou`.
  - `dst_crs=None` keeps EPSG:3857 (no resampling). `"utm"` is resolved once per batch, so the
    outputs share a CRS. `crop_to=` clips to an AOI bounding box. An AOI that misses the scene
    footprint writes nothing (`status="outside"`).
  - `resolution=` puts every output on one grid: the pixel size is fixed and the origin is
    snapped to a multiple of it, as with `gdalwarp -tr -tap`. With `crop_to`, every date gets the
    same bounds and shape: the whole AOI box, transparent where a scene does not reach. On
    rasuwa, 259 thumbnails at 50 m gave one 88 × 121 grid. `resampling=` (default `"nearest"`)
    sets the warp method.
  - Parallel through `concurrent.futures`: threads by default, `n_jobs=`, and
    `executor="process"` as an option. On 259 real thumbnails: 4.0 s serial, 1.7 s with threads.
    One failing PNG does not stop the others (`status="failed"`, error text in `message`).
  - `georeference_thumbnail(png, footprint)` does a single file.
- **`PlanetImageFinder(workdir=)`: the search table is saved by default.** With a workdir,
  `search_metadata()` writes the table to `<workdir>/footprints.gpkg`, which is rewritten on each
  search. `save=False` only searches, and `save=True` without a workdir raises. **No image is
  downloaded by the search.** Clean the table, then run `finder.download_thumbnails(gdf)`, which
  now defaults to `<workdir>/thumbnails/<image_id>.png`. `search_metadata(download_thumbnails=True)`
  downloads every found scene at search time when that is really wanted, and a failed download is
  logged without losing the search. `finder.georeference_thumbnails(**kw)` defaults to those two
  places and to the finder's AOI as `crop_to`. Without a workdir nothing changes.
- **Planet thumbnails wider than 512 px no longer abort the batch.** Planet serves them only for
  scenes whose visual asset the account may download, and this varies per scene (a recent
  preview scene, or one outside the plan's area of access). `search_metadata` now records it in
  a `visual_download` column, read from each scene's `_permissions`. `download_thumbnails(width>512)`
  fetches the scenes without that permission at 512 px instead: directly when the column says so,
  otherwise after Planet answers 400/403. Their ids go to `finder.last_thumbnail_fallbacks`, and
  one warning lists them. Other HTTP errors still raise.
- **`PlanetClient.info()`**: account summary covering the organisation, plan and validity, area
  quota (total / used / remaining per interval), scene and basemap tile quotas, global or
  restricted area of access, and one line per plan policy (item types, assets, **download
  delay**, GeoTIFF flag). It is read from the experimental `auth/v1` subscriptions and plans
  endpoints and the documented `account/v1/my/products`. A failing call goes to `errors` and
  never raises. `verbose=False` only returns the dict. **`PlanetClient.item_permissions(id)`**
  gives one scene's `_permissions` and `visual_download`. Education & Research plans delay
  PlanetScope download rights by **30 days**. Measured live on 2026-11-18, the cut-off fell
  between 2026-10-19 (allowed) and 2026-10-27 (refused). That delay is why recent scenes refuse
  thumbnails wider than 512 px, and the fallback warning now says so.
- **`gmc` command line.** `gmc <stage> cfg.yaml` for `prepare`, `crop`, `similarity`, `pairs`, `correlate`,
  `extract`, `correct`, `invert` and `fuse`; `gmc run cfg.yaml [--only a,b]` for the chain; plus
  `--template-config`, `--dry-run`, `--profile` and `--no-report`. The config is a YAML file validated by
  pydantic (unknown keys are rejected); section fields are the method parameter names. Each stage writes a
  record under `<project>/gmc_runs/<config stem>/records/`. Example: `examples/cli/pasdelours.yaml`.
- **Automatic run reports.** `gmc report RUN_DIR|cfg.yaml` renders `report.html`, and `report.pdf` when
  `plutoprint` is installed, from the stage records. Install the extras with `pip install -e .[cli,report]`.
- `@gmc_profile` on `Pair.launch_correlation`, `Pair.extract_raw_displacements`, `Pair.save_correction_masks`,
  `fuse_inversions`, `calibrate_to_reference` and the `TIOInversion` prepare, launch and post-process methods.

- **CiGri grid as a correlation target: `cluster="cigri"`.** It is chosen like `gricad` or
  `isterre`, in `prepare_pairs_correlation` and `launch_pairs_correlation`. Instead of one
  `oarsub` per pair, every pair of a pzone (and image type) goes into **one** CiGri campaign,
  which runs best-effort on idle cores and re-submits killed jobs by itself.
  - Spellings: `"cigri"` (grid cluster `dahu`), `"cigri:dahu,luke"`, and `"cigri-test[:…]"`
    for CiGri's test mode (one job at a time per cluster). `walltime` and `nodes`/`cores` become
    the JDL `walltime`/`resources`; the project is `rgdyn`.
  - Files are written flat in `<pz>/image_correlation/` (no new folder): `cigri_<name>.jdl`,
    `cigri_<name>_params.txt`, the runner `gmc_cigri_job.sh` and, after submission,
    `cigri_campaign_<id>.json`. Each job logs to `<pa_key>_cigri.log` in its pair folder.
  - The runner is idempotent: a job whose `-F.tif`/`-F-ncc.tif` exist exits 0, and a job that
    ends without them exits 3, so CiGri raises an event.
  - `gridsub` runs here when it is on `PATH` (killeen), otherwise through
    `ssh killeen.ciment` with the JDL piped on stdin. `$GMC_CIGRI_HOST` overrides this
    (`local` forces here).
  - `Session.cigri_status()` reads the campaigns of the last launch, or the latest record of
    each pzone after a restart. `sync_pairs_after_cluster` collects the results, as for OAR.
  - The TIO inversion keeps rejecting `cigri`: an inversion is one job.
- New package `geomulticorr.scheduler`: `profiles` (one cluster-profile table,
  `parse_cluster`), `oar`, and `cigri` (`build_jdl`, `write_campaign`, `submit_campaign`,
  `campaign_status`, `campaign_events`, `fix_campaign_events`, `cancel_campaign`).
  `geomulticorr.utils.hpc_tools` now re-exports from it, so every existing import works, and
  the GRICAD/ISTerre job scripts are byte-identical to before.
- **Similarity after correlation: `similarity_validation(pz, validation=True)`.** It measures the
  similarity of every correlated pair again, once ASP has aligned it, with the same thumbs,
  parameters and stable-ground mask as the similarity run:
  - `raw`: the right thumb is aligned by ASP's disparity (`<pa>-F.tif`). The NCC of
    `<pa>-F-ncc.tif` on stable ground is added.
  - `corrected`: the right thumb is aligned by the corrected maps (`<pa>-F_{EW,NS}_corr.tif`).
    Their NMAD on stable ground is added. On stable ground, `raw − corrected` shows what the
    corrections removed.

  The results are written into each **pair's stats JSON** under a new key `similarity`, holding
  `before` (the run's row), `after.raw` and `after.corrected` (`null` until corrections ran). A
  stored block is reused until a source raster or the run parameters change. `matched` gains
  `<index>_raw` / `<index>_corr`, `ncc_median`, `ncc_q50` and `nmad_corr_px`, with forward and
  backward pairs averaged. `table` gains them as predictors, plus the columns
  `before_vs_raw` / `before_vs_corr`. The default `validation=False` behaves as before. On 16
  PasDeLours PlanetScope pairs, the raw-aligned `trial_sigma_px` drops to 0.04–0.11 px, and the
  raster NCC median matches the JSON `cc_median` to ±0.01.
- `geomulticorr.similarity.raster`: `read_disparity`, `displacement_to_disparity` (corrected maps
  in metres on the extraction grid, NS north-positive, nodata 0 → left-image pixels on the thumb
  grid), `apply_disparity` (NaN-aware bilinear) and `masked_stats`. Also
  `compare_after_correlation`, which `geomulticorr.similarity` exports.
- `geomulticorr.similarity.validation`: `flatten_similarity_block`, `before_after_table`,
  `with_asp_twins`, `ASP_VARIANTS`, `RASTER_OUTCOMES`. `geomulticorr.similarity.trace.json_tree`.
- `stats.update_stats_file(path, section, data)`, a path-based section writer that needs no `Pair`.
  `update_pair_stats` now writes through it, atomically (`.part` then rename).
- **Real test data: `geomulticorr.examples`.** `get_project(name, dest)` installs a copy of a published GMC project with its paths rewritten, `get_bank(site, sensor)` returns an image bank for `map_georasters_bank`, plus `get_path`, `download`, `relocate_project` and `available`. Each asset is a release tarball of the `geomulticorr-data` repository, pinned by SHA-256 in `REGISTRY` and cached in `$GMC_DATA_DIR`, else `~/.cache/geomulticorr/data/<version>/`. Extraction rejects unsafe archive members. First site: Pierre Brune (Vanoise), one project per sensor (PlanetScope, SPOT, Sentinel-2, Landsat), same-sensor pairs only.


### Changed
- `PlanetImageFinder.download_thumbnails` names files `<image_id>.png` instead of
  `<YYYY-MM-DD>_<image_id>.png`, because the PSScene id already starts with the date. Folders
  downloaded before this change need their `YYYY-MM-DD_` prefix removed before they are
  georeferenced.
- `Session._similarity_outcomes` now scans the pairs through `_correlated_pair_folders`, which the
  after-correlation step shares, so both agree on which pairs count. Its output is unchanged.
  - **DINAMIS SPOT 6/7 collection `dinamis-openspot-6-7`.** `spot-6-7-drs` was removed in 2026, and
  an unknown collection returns 0 items rather than an error, so `search_metadata` now checks the
  collection and raises. Asset keys were renamed; `_ASSET_ALIASES` maps the old keys, so both
  spellings work. Filenames carry `{scene_part}` (empty for `SCENE1`), because the `SCENE1`/`SCENE2`
  items of one strip share an acquisition stamp. `_plan_downloads` raises on any filename collision
  before downloading.

### Fixed
- `launch_pairs_correlation(dry_run=True)` now logs each command, as its docstring promised.
- **Cleaning a pair no longer deletes results.** `sync_pairs_after_cluster` (`clean=True` by default,
  also reached through `gmc correlate` with `sync: true`), `ASP.clean_pair_directory` and
  `ASP.run_correlation(clean=True)` deleted everything outside a keep-list made for fresh ASP output.
  Run on a pair that had already been extracted or corrected, they removed the EW/NS and corrected
  maps, masks, the stats JSON and the plots. They now delete only known ASP intermediates, listed in
  `ASP._INTERMEDIATE_SUFFIXES` from a real ASP 3.6.0 run, so repeating them is safe. Files from other
  ASP versions that are not listed stay on disk. **If results went missing from a pair folder after
  such a call, re-run extraction and corrections**: `-F.tif` was always kept.
- Cleaning no longer needs ASP installed: `ASP.clean_pair_directory` is a classmethod that only deletes
  files. `launch_pairs_correlation` (dry run, cluster or local) and `sync_pairs_after_cluster` no
  longer build `ASP`, which raised `FileNotFoundError` on a machine without it on its `PATH`. Their
  `asp_bin_dir` argument is now unused, and kept so existing calls keep working. If ASP is missing
  during a real local launch, the failure now appears per pair, through the script's return code.
- `ASP.run_correlation(clean=True)` no longer deletes the input symlinks in the output folder.
- **Planet orders are recognised as delivered.** An order unpacked as
  `Planet_<site>_…_psorthotile_…/files/<item>_BGRN_SR_clip.tif` names its sensor in neither the file
  name nor `files/`, so `map_georasters_bank` mapped it as `unknown`. Sensor detection
  (`supported_sensors.detect_sensor_token`) now reads the file name, then every folder up to the bank
  folder (never above it), then a Planet `<item>_metadata.json` sidecar (`item_type` starting with
  `PS`). `psorthotile` is a new Planet alias. `map_single_georaster` takes a new optional `bank_root`
  argument; without it, only the file name and its parent folder are read, as before.


### Deprecated
- `Session.insert_pzone_to_gdb` (use `insert_pzone`) emit a `DeprecationWarning` and will be removed
  in a future release.

### Removed
- **`map_georasters_bank(save_georaster_bank=)`.** It called a method that never existed, so `True`
  always raised `AttributeError`. `exclude_patterns` moves up one position, so a call passing it
  by position needs updating.
- `Session._search_engine_thibaut` (unused) and unused imports in `session.py`.
- `Session.pr_full` (use `prepare_pairs_correlation` then `launch_pairs_correlation`)

### Known issues
- `apply_pairs_corrections(filter_pipeline=<a single mask>)` fails on every pair and only logs the error, because a single mask has no `compute()`. Combine masks with `+` into a `FilterPipeline`. Pinned by a strict `xfail`.
- `apply_pairs_corrections` uses one pipeline both for the fit pixels and for masking its output, so adding `StableAreaMask` erases the moving ground from the corrected maps. Fit with `make_corrections` and separate masks for now. Pinned by a strict `xfail` in `tests/realdata/test_projects.py`.


### Tests
- +20 tests (2834 passing, 1 xfail) in `tests/core/test_session_cleanup.py`: `launch_pairs_correlation`
  dry and real runs, local and cluster, with no ASP install; `sync_pairs_after_cluster` keeps every
  product and removes the real ASP 3.6.0 intermediates; both deprecations; corrected maps written
  from a `FilterPipeline`. The fixtures in `tests/correlation/test_integration.py` now use real names.
- +35 tests (2815 passing):
  - a known shift recovered by alignment;
  - the corrected-map sign and grid conversion;
  - a zero disparity reproduces the before indices;
  - the pair JSON block, its reuse by mtime, and a missing `-F.tif`;
  - `corrected: null` without corrections;
  - a failing write does not raise;
  - forward and backward pairs are averaged.

### CI
- CI installs the test environment from an explicit lock file (`ci/gmc_env.linux-64.lock`) plus pinned pip packages (`ci/requirements-pip.txt`), with no solve.

## [0.8.1] — 2026-10-30

### Added
- **Image similarity — `geomulticorr.similarity`**: predicts whether two images will correlate, from
  the images alone, before any ASP run. Usable outside GMC (no `geomulticorr.core` import): any two
  rasters, same-sensor or cross-sensor, optical or hillshade. Metrics are measured on stable ground:
  Pearson/Spearman, mutual information, local ZNCC, SSIM contrast/structure, orientation correlation,
  spectral coherence and a small trial block matcher (`trial_peak_median`, `trial_sigma_px`,
  `trial_valid_frac`). Validated on 61 correlated PasDeLours couples: `trial_peak_median` and
  `coh_mean` predict correlation quality best. Theory: `docs/source/theory/image_similarity.md`.
- `Session.compute_thumbs_similarity(pz, image_type, couples="all"|<strategy>, cross_sensor_only,
  moving_areas="auto", grid="coarser"|"reference", plots=True)`. Results are kept in a JSON trace,
  `<pz>/similarity/thumb_similarity_<pz>[_<type>].json`, with one run per parameter set. Couples
  already measured with the same parameters are reused, not recomputed. `score` is the couple's
  percentile rank over the whole run (`rank_score`). `load_thumbs_similarity` reads a run back;
  `similarity_validation` checks the predictions against already-correlated pairs.
- Static figures in `<pz>/figures/similarity/`: `plot_similarity_matrices`,
  `plot_similarity_by_sensor`, `plot_similarity_validation`, `plot_similarity_selection`.
- **`update_pairs(strategy="similarity")`** builds pairs from the latest similarity run: a metric
  threshold (`min_similarity`, `similarity_metric`), a cap per anchor image (`per_image`),
  `cross_sensor_only` and the usual Δt filters. This is how SPOT ↔ PlanetScope bridges are chosen.
  `strategy="manual", couples=[...]` commits an explicit list. `min_similarity` also filters a
  date-based strategy. Every new keyword is optional, so existing calls are unchanged.
- **`Session.explore_similarity_pairs(pz, …)`**, an interactive explorer with two views (similarity
  matrix with the selected couples outlined, and the network of selected pairs). The current
  selection is saved in `session._last_similarity_params`; commit it with
  `session.update_pairs(**session._last_similarity_params, append=True)`. A **Save figure** button
  writes the view on screen (`html`, `png`, `jpg`, `pdf`, `svg`) to `<pz>/figures/similarity/`,
  under a name built from the selection (e.g.
  `PasDeLours_selection_network_score_cross_per2_dt0-730.png`). `interactive=False` returns
  `(selected, fig)` for scripts. `Session.save_similarity_figure(view, formats=…)` saves from a
  script.
- `geomulticorr._profiling.profile` decorator on the long-running `Session` methods. It does nothing
  unless the geoutils profiler is switched on.
- GitHub Actions workflow (`.github/workflows/tests.yml`) that runs the test suite with coverage on every
  push to `main` and on every pull request, and uploads the report to Coveralls. A Coveralls coverage
  badge is shown in the README.

### Changed
- New pzone folder **`similarity/`** (`PZ_KIND_SIMILARITY`), created with every new pzone;
  `NEW_LAYOUT_PZ_SUBDIRS` now has 9 entries. A similarity JSON left in `image_correlation/` by an
  earlier version is moved there on first use, with a log line. Old `thumb_similarity_*.csv` files
  are no longer read and can be deleted. `migrate_to_new_structure` moves the folder of legacy
  projects.
- `plot_pairs_network`: the sensor legend moved to the upper right, so it no longer hides the
  "above: forward" note.
- **Code formatted with Black** (`line-length = 88`, `target-version = ["py310"]`, configured in
  `pyproject.toml`). Every module under `geomulticorr/` and `tests/` now passes `black --check`; the
  change is whitespace and line wrapping only, with no behaviour change (the test suite is unchanged
  at 2474 passing tests).

### Fixed
- **Package metadata builds again**: the licence classifier in `pyproject.toml` now uses the official trove-classifier spelling. The previous spelling made `pip install -e .` fail with current hatchling.
- **The test suite runs without ASP installed**: the `asp_helper` fixture now points `ASP` at stub `parallel_stereo` / `corr_eval` executables in a temporary folder. Before, a `patch` that expired on `return` made these tests depend on a local ASP install. The fusion NaN test now escalates only `RankWarning` to an error, not unrelated pandas/numpy deprecation warnings.
- **Pléiades is detected from a bare file name**, like SPOT and PlanetScope. A file such as `..._pleiades.tif`, `..._pléiades.tif`, `..._pleiades-1b.tif` or `..._pleiades-neo.tif` used to come
  out as `sensor="unknown"`, so `sieve_bulk` refused it and registered thumbs carried no family. The variant is now optional (`pleiades` → sensor `pleiades`, family `pleiades`, platform `None`;
  `phr1a` → platform `pleiades-1a`), the Neo branch is checked first, `pleiades-neo` is listed before `pleiades` in `supported_sensors` (the shorter token shadowed it), and `phr1a`/`phr1b` are recognised.
- `sensor_normalize("ple" | "pl1a" | "PHR1A")` no longer raises `AttributeError`.
- `Pair.get_xDisp_raster` / `get_yDisp_raster` now cache and return the **scaled (metre)** raster on
  every call. Before, the first call returned the scaled raster and later calls the raw cached one, and
  the Y getter failed unless the X getter had run first.
- `Pair.corr_eval` returns `True` when the raw CC file already exists (it called a method that does
  not exist).
- `Pair.get_interesting_geoim(mode)` — and so `get_slice` / `get_slices` — works again: it uses the real
  getters (`x`/`y`/`vx`/`vy`), computes `m` as √(x²+y²) and `vm` as `m / pa_dt_years`, and raises the
  documented `ValueError` for an unknown mode. The docstring now says velocities are in metres/year.
- `Pzone.add_moving_areas` sums every map after the first (it skipped the 2nd–4th, iterating `mas[3:]`)
  and raises a clear `ValueError` when the pzone has no complete pair.

### Tests
- +393 offline tests (2081 → 2474), total coverage **71 % → 81 %**. New: `test_pair_methods.py`,
  `test_pzone_methods.py`, `test_hpc_tools.py`; extended for the USGS M2M, DINAMIS, Planet, GEE and MPC
  modules (now 85–99 %), `InversionExtractor` (42 % → 99 %), `supported_sensors`, `corrections`, `fit`,
  `masks`, `corr_params`, `correlation`, `fusion`, `_stack` and others. `corrections`, `fit`, `masks`,
  `corr_params`, `correlation`, `_correlation_plan`, `stats` and `hpc_tools` are at 100 %.

### Known quirks (documented by tests, not changed)
- `corr_params.assign_dt_bin` returns the last label for a value below the first edge.
- `supported_sensors.sensors()` with no argument raises `TypeError`.
- Only the matched token reaches `sensor_normalize`, so a variant in the file name (`1b`, `neo3`) is
  not carried into the platform column.

## [0.8.0] — 2026-10-26

### Changed (breaking)
- **`pa_key` is now the two `th_key`s joined by `__`, pzone written once**:
  `Chimborazo_2016-11-17_planetscope_3m__2017-08-14_planetscope_3m` (untagged: `Chimborazo_2016-11-17_planetscope__2017-08-14_planetscope`). Each side reads exactly like the thumb it comes from, tag included; the old `-` between date and sensor is gone. The key is also the pair folder name, so every file inside (`…-F.tif`, `…-F_EW.tif`, `…_CorrParameters.txt`) is renamed.
- `Pair(path)` parses the key by splitting on `__` and rebuilds the exact thumb names. This also fixes pairs whose sensor contains a `-` (`sentinel-2`), which the old parser could not reload.
- `Thumb` rejects a name with an empty field (`pz_2020-01-01__x.tif`, `pz_2020-01-01_.tif`), so `__`  cannot appear inside a `th_key`.
- **Migration:** pair folders, `Pairs` geodatabase rows and correlation plans made with an older version use the old key and no longer resolve. Delete the old pair folders and run `update_pairs` again (thumbs are unaffected). `get_pairs(criterias=…)` strings written in the old key shape must be updated.

## [0.7.4] — 2026-10-23

### Added
- **Resolution in thumb names.** `sieve_bulk` now writes `<pz>_<date>_<sensor>_<res>m.tif`
  (`..._planetscope_3m.tif`; whole metres as `3m`/`10m`, fractional with `p`: `1p5m`).
  `resolution_in_name=False` restores the old three-field names. `Thumb` accepts both forms (new `th_res_tag`; `th_sensor` stays the bare sensor; `th_res` is still read from the header and a mismatch with the name is warned about).
- **Polygon mask in `sieve_bulk`** — `mask_vector`, `mask_buffer_value` (metres), `mask_layer`.
  Rasterised once per pzone on the output grid (`buffer(...).create_mask(...)`); masked pixels are `0` in optical and hillshade thumbs (ASP ignores 0) and the float nodata (`-9999`) in DEM/slope thumbs, applied after the terrain products are derived. Existing thumbs are not re-masked unless `skip_existing=False`. A large polygon file (e.g. a continental glacier inventory) is cropped per pzone **before** it is reprojected (`read_file(bbox=…)` for paths, spatial index otherwise; features selected, never clipped), so memory and time follow the pzone, not the file; the buffer is applied after reprojection, in metres.

### Changed
- `Pair.pa_key` carries the resolution tag of each thumb that has one
  (`...-planetscope3m_...`), so one date+sensor at two resolutions gives distinct pairs. Keys of untagged thumbs are unchanged. `Pair(path)` finds tagged thumbs again.

### Known limitation
- `Session._thumb_resolution_lookup` is keyed on `(pzone, date, sensor)`; the same date+sensor at two resolutions in one pzone is ambiguous for the correlation-parameter explorer.

## [0.7.3] — 2026-10-19

### Added
- **`geomulticorr.data_sources`** — satellite imagery and DEM discovery/download behind one
  `Finder` + `Client` pattern (search is free and returns a GeoDataFrame; downloads are a
  separate, explicit step). Each source is documented in its own tutorial notebook under
  `notebooks/`:
  - **Microsoft Planetary Computer** (`MPC_ImageFinder`, `MPC_ImageCollectionCatalog`) —
    Landsat 5/7/8/9 C2 L2 and Sentinel-2 L2A, no account needed (anonymous SAS signing).
  - **USGS M2M** (`M2MClient`, `M2MImageFinder`) — Landsat Collection-2 L1/L2 with
    application-token login, per-band selection, MTL/ANG sidecars, `RATE_LIMIT` back-off and
    `resume_label()` to collect downloads already staged server-side.
  - **Planet** (`PlanetClient`, `PlanetImageFinder`) — PlanetScope search, thumbnails,
    perspective groups from view angle, and quota-guarded orders (cost estimate, remaining
    quota, per-order budget, duplicate-scene ledger, dry run, confirmation prompt).
  - **DINAMIS / Théia** (`DinamisClient`, `DinamisImageFinder`) — SPOT 6/7 via STAC, with
    presigned MinIO URLs through the `teledetection` SDK, COG clips, and
    `filename_template` (`DINAMIS_DEFAULT_FILENAME_TEMPLATE`, `DINAMIS_LEGACY_FILENAME_TEMPLATE`).
  - **Google Earth Engine** (`GEEClient`, `GEE_ImageFinder`, `GEE_ImageCollectionCatalog`).
  - **Global DEMs** (`DEMClient`, `DEMFinder`) — SRTM GL1 and Copernicus GLO-30, cached and
    mosaicked, no account needed.
- **Archive layout** (`data_sources/_layout.py`): `sensor_pathrow` organisation for Landsat
  and Sentinel-2 downloads, and `safe_filename` / `filename_from_content_disposition`, so a
  server-supplied filename can never write outside its destination folder.
- `tests/data_sources/` — 234 offline tests (no network, no credentials): tile and product-id
  parsing, filename sanitisation, quota guards, rate-limit retry, error diagnosis, atomic
  downloads, and a guard that fails if a credential-shaped literal appears in the sources.

### Changed
- `geomulticorr.gee` is now a deprecated alias of `geomulticorr.data_sources`. Its duplicate
  `gee_image_search_download.py` is removed; `from geomulticorr.gee import GEEClient,
  ImageFinder, …` keeps working with a `DeprecationWarning`, but importing the old
  *submodule* path (`geomulticorr.gee.gee_image_search_download`) no longer does.

### Security
- Credentials are read only from arguments or environment variables (`PL_API_KEY`,
  `USGS_M2M_USERNAME` / `USGS_M2M_TOKEN`, `MDT_SPOT67_STAC_ACCESS_KEY` /
  `MDT_SPOT67_STAC_SECRET_KEY`, `.env` via python-dotenv); none is stored in the package.
  MPC SAS tokens are stripped from derived filenames.

### Fixed
- `DEMClient`: every successful tile download failed with `Cannot reach …` — `_write_atomic`
  read the size of its temporary file *after* renaming it away.
- `DEMFinder.search_metadata` for `provider="cop30"` took the latitude from the wrong token
  of the tile id (always 10°), so the returned tile footprints were in the wrong place.
- `CITATION.cff` — metadata now validated using `$cffconvert --validate` and compatible with 'AGPL-3.0-or-later', pointing at the concept DOI (all versions).

## [0.7.2] — 2026-10-19

### Added
- `.zenodo.json` — Zenodo deposit metadata (title, description, AGPL-3.0 licence, creators with ORCID, contributors, keywords), so each GitHub release is archived with complete metadata.
- `CITATION.cff` — "Cite this repository" metadata for GitHub and reference managers,
  pointing at the concept DOI (all versions).

### Changed
- Package authors in `pyproject.toml` now carry contact addresses.

No code change: the library behaves exactly as 0.7.1.

## [0.7.1] — 2026-10-15

### Added
- **Correlation of multi-temporal DEMs.** DEMs correlate badly on raw elevation, so they
  are correlated through terrain products, each its own **image type**: `hillshade`
  (single light), `mdhillshade` (multidirectional), `slope`, plus the cropped `dem`.
  `sieve_bulk(image_type="dem", terrain_products=…)` crops, reprojects and merges each
  DEM onto the pzone grid as float32, *then* derives the products. Doing it after the
  merge avoids seam artefacts and computes slope/shading at the correlated resolution.
  Thumbs go to `<pz>/elevation/<type>/`, pairs to `image_correlation/<type>/`. Optical
  paths are unchanged. See `docs/dem_correlation.md`.
- `Thumb.th_type` / `Pair.pa_type` (read from the folder) and the `th_type` / `pa_type`
  columns; `Session.thumb_dir()` / `pair_dir()`.
- `image_type=` on `update_pairs`, `get_pairs`, `get_pairs_overview`, the correlation,
  extraction and correction batch methods, and both explorers. Pairs never cross types.
  Use it instead of `criterias`: `"hillshade"` is a substring of `"mdhillshade"`.
- `prepare_pairs_correlation(nodata_value=, individual_normalization=,
  pre_normalization=)`, with per-type defaults (`CORR_INPUT_DEFAULTS`). Changing them
  regenerates the job script.
- DEM source inference from file names (`infer_dem_sensor`): `pleiades`, `spot6`,
  `spot7`, `worldview`, `lidar`, `uav`, `aerial`, else `dem`.
- `geomulticorr/utils/_terrain.py`: slope, single-light and multidirectional hillshade
  with true pixel spacing and NaN propagation.

### Changed
- **`sieve_bulk(image_type="dem")` now writes dated DEM thumbs.** The previous
  single-correction-DEM behaviour is `image_type="reference_dem"` (or
  `build_reference_dem`).
- `map_georasters_bank(image_type="dem")` writes the `Protomap_dem` layer, so it no longer
  overwrites the optical `Protomap`; `get_georasters_map(image_type)` now honours its
  argument.
- The pzone gains an eighth subfolder, `elevation/`. The pairs explorer stash gains a
  seventh key, `image_type`, and the figure stem adds it for non-optical types only.

### Fixed
- `update_thumbs` crashed with `KeyError: 'th_path'` when no thumb was found; it now warns,
  naming the globs and the no-`_` pzone rule.
- `Pair(session, target_path=<pathlib.Path>)` ignored the path (`type(...) in (str, Path)`
  is false for `PosixPath`); only strings worked.

## [0.7.0] — 2026-09-29

### Fixed
- **Pair weights never reached the solver.** `input_tio` hard-coded the *"weighting by
  interferogram variance"* line to `0`, and `invers_pixel_omp` reads the third column of
  `liste_couple` only when that line is `2` — every `weight_mode` ever written was ignored
  and the solver used its own 1/σ per map. `TIOConfig(weight_mode="file")` is the new
  default, so **re-running an inversion changes its result**; `TIOConfig.legacy()`
  reproduces the earlier block byte-for-byte for comparison.

### Added
- **`geomulticorr.inversion.pytio`** — the Python port of `invers_pixel_brit_omp.f90`
  (M.-P. Doin, CNRS/ISTerre; optical variant Bontemps et al. 2018) and
  `lect_depl_cumule_lin.f`, vendored with a test suite (`tests/inversion/pytio/`).
  Validated against the Fortran to float32 rounding.
- **`TIOInversion.launch(mode="python")`** — runs the inversion in-process with no
  Fortran binaries, writes `TOT_<date>_<dir>.tif` directly plus `diagnostics/`
  (rms, rank defect, pairs per pixel, velocity fit; per-pair residuals on request) and
  returns the solver's xarray datasets. `tio_binaries_dir=None` is now accepted.
- **`TIOConfig`** as the single solver configuration: `prepare_inversion(solver=…)`,
  `input_tio` rendered from it (`input_tio_text`), recorded in the run-parameters
  trace (`solver`, `weights.applied_by_solver`). A warning fires when non-uniform
  weights are written under a mode the solver will not read.
- **`TIOInversion.network_components()`** — connected components of the pair graph
  with dates and sensors; `prepare_inversion` warns when there is more than one
  (no pair links them, so the offset between them is decided by the smoothing prior)
  and records them in the trace (`network`).
- **`sensor_weights`** — thirteenth weighting parameter: `{"spot": 1.0, "planetscope": 0.5}`
  multiplied into every mode's weights per sensor (substring match, longest key wins,
  min of the two sides). Explorer text field, figure stem fragment, `sensor` column in
  the weights frame, per-sensor colouring in both figure backends.
- **`geomulticorr.inversion._stack`** — `load_cumulative_stack` / `write_cumulative_stack`
  / `TIOInversion.to_xarray()`: the `TOT_*.tif` series as one `(time, y, x)` dataset and
  back. `InversionExtractor` now also accepts an inversion directory.
- **`geomulticorr.inversion.fusion`** — `pair_closure_against_series` + `closure_summary`
  (which sensor disagrees with which, per pair and per pixel), `calibrate_to_reference`
  (per-pixel offset + rate over the overlap), `fuse_series`, and the `fuse_inversions`
  orchestrator writing the `TOT_*.tif` layout, `calibration/*.tif` and
  `fusion_parameters.json`. `resolve_inversion_dir(session, pzone, name)` for its output.
- **`plot_cumulative_time_series`** — per-point EW/NS/magnitude panels with one line per
  inversion (e.g. SPOT, PlanetScope, fused) and a buffer-std band.
- Docs: `multi_sensor_fusion.md`, `tio_algorithm_guide.md`, `tio_inversion_by_hand.md`;
  `dask` added to `gmc_env.yml`.

### Changed
- `_WEIGHT_PARAM_KEYS` has thirteen entries; `WEIGHTS_FRAME_COLUMNS` gains `sensor`;
  `run-parameters` JSON gains `solver` and `network` and no longer lists `input_tio` as
  unrecorded.
- The Python backend writes full-height rasters where the Fortran post-processor drops
  the last row; do not fuse runs from different backends (`xr.align(join="exact")` refuses).

### Future
- A joint two-sensor inversion with cross-sensor bias terms on the vendored kernel; HPC
  submission of the Python backend.

## [0.6.2] — 2026-09-14

### Updates

Updates on email. No important changes.

## [0.6.1] — 2026-09-14

### Added
- **Community standards** — Code of Conduct (Contributor Covenant), Contributing guidelines (workflow, testing, commit conventions), and Security policy (vulnerability reporting)
- **README** — DOI reference for citation

## [0.6.0] — 2026-09-14

### Added
- **Correlation parameters infrastructure recovery**:
  - `geomulticorr.correlation.corr_params`: ASP parameter derivation (kernel sizing, search reach, dynamic range calculation, strain-rate ceilings)
  - `geomulticorr.correlation._correlation_plan`: correlation plan JSON structure, precedence resolver (`scalar → group → override`), file comparison guard
  - `geomulticorr.utils._corrparams_plotly`: interactive 4-view correlation-parameters explorer (design_map, kernel_search, SNR, cost)
  - `geomulticorr.utils._corrparams_frame`: parameter frame contract (`CORRPARAMS_FRAME_COLUMNS`) and group aggregation
  - `geomulticorr.utils._corrparams_export`: figure export with stem pruning (`relevant_corr_keys`)
  - `geomulticorr.utils._durations`: duration string parsing (`"1Y"`, `"6M"`, `"2W"`, `"30D"`) for Δt filters
  - Comprehensive test suite (`test_corr_params`, `test_correlation_plan`, `test_corrparams_contracts`, `test_prepare_per_pair`, `test_explore_correlation_params`, `test_thumb_resolution`)
- **`Session.explore_correlation_params()`** — interactive correlation-parameters explorer (headless + widget modes), parameter plan builder, stashes `_last_corr_params` for pipeline replay
- **`Session.save_correlation_figure()`** — exports correlation-parameters figures (html + static formats)
- **`Thumb.th_res`** — per-image GSD tracking from raster headers (float dtype); backfill support via `Session.backfill_thumb_resolution()`
- **License badge** — CC BY-NC-ND 4.0 SVG asset (`by-nc-nd.svg`)

### Changed
- **Core explorer state consolidation** — `Session._thumb_resolution()` memoised (lazy, bounds-checked), correlation-parameter frame builders split into `_corrparams_pair_facts` (table-based, no `Pair` construction) and `_corrparams_frame` (pure arithmetic over cached facts)
- **Console tables** — enhanced formatting for correlation-group summaries and parameter details
- **`TIOInversion` / inversion** — run-parameters trace improvements, weights and state consolidation
- **`gmc_functions`** — updated plotting with per-correction before/after visuals
- **`correlation.py`** — ASP parameter passing and `corr_eval` command construction updates
- **GEE integration (`geomulticorr.gee`)** — improved image search and download robustness

### Technical Details
- Correlation-parameter explorer recovers table-only design from pair-strategy explorer: reads from `get_pairs_overview()` and Thumbs layer, never constructs `Pair` objects (~100× faster than `get_pairs()` footprint cost)
- Parameter resolution: `scalar arguments → plan group → per-pair override` precedence, with reuse guard that compares parameters, not just file existence
- Per-group parameter derivation runs twice: per-pair ideal, then reduced to groups, so figures and files agree with plan replay
- Δt filters use duration strings; min/max threshold gates whether explicit search box is used; uniform overrides are flagged, never clamped

## [0.5.2] — 2026-08-31

### Added
- **`TIOInversion.save_weights_figure()` and a Save-figure button in
  `explore_weights`.** Writes to `<project>/<pzone>/figures/inversion/` (created on
  demand; project-wide with a warning on a legacy-layout project). Like the pair
  figures, the file name is a pure function of the weighting parameters — no
  timestamp — so re-running a notebook refreshes the same files rather than
  accumulating copies, and only the parameters that *affect* the chosen mode appear in
  it. Static formats go through a new matplotlib twin, never `kaleido`.
- **A run-parameters trace, written per direction** by `prepare_inversion` to
  `inverse_{EW,NS}/inverse_{EW,NS}_parameters.json`. Per-pair weights already reached
  disk in four places, but the *recipe* did not: `save_pair_weight`'s `params` field
  only ever held `{"weight_mode": …}`, so `slope`, `sharpness`, `cc_gamma` and the rest
  were lost when the kernel died — along with the filter pipeline, the NMAD threshold,
  the launch profile and which pairs went in (`liste_couple` holds dates, so two
  sensors on one date are indistinguishable). The file carries the **full unpruned**
  twelve parameters, so `write_liste_couple(**params)` reproduces the run from the file
  alone. A write failure is logged, never raised: losing a trace must not cost an
  otherwise fully prepared inversion.
- `explore_weights(interactive=False)` returns `(frame, fig)` — the weights frame and a
  built-but-never-displayed plotly figure — importing no ipywidgets and needing no
  display, so the figure is reachable from scripts and batch jobs.
- Three pure helper modules mirroring the pair-figure stack, so the interactive figure
  and its static twin draw provably the same thing: `utils/_weights_frame.py` (the
  frame contract and the shared colour/marker/mode tables), `utils/_weights_plotly.py`
  and `utils/_weights_export.py`.

### Changed
- **`explore_weights` now stashes one parameters dict**, `_last_weights_params`,
  mirroring `Session.explore_pairs_strategy`'s `_last_pairs_params`, in place of three
  loose attributes none of which was initialised. It holds exactly the twelve keys both
  writers accept, so `inv.prepare_inversion(**inv._last_weights_params)` is a legal
  splat. `_last_weights` keeps its shape and meaning — parameters are the input you
  replay, results are the output you consume — and the vectors are now computed *from*
  the dict, so the two cannot disagree.
- `explore_weights` moved off `go.FigureWidget`, which since plotly 6 is an *anywidget*
  whose front-end JS is not bundled with the VSCode Jupyter extension. It now redraws a
  plain `go.Figure` into a `widgets.Output`, the way the pairing explorer already did.
- `explore_weights(**defaults)` **validates its keyword arguments** and raises
  `TypeError` on an unknown one; `sharpnes=8` used to be silently ignored. It also
  accepts `dt_range`, which it previously could not reproduce at all.
- Recognising the explorer's own weights no longer depends on object *identity*, so
  `dict(inv._last_weights)` is no longer mislabelled `"explicit"`. The comparison is
  numpy-safe: a dict of ndarrays used to make a plain `==` raise "truth value of an
  array is ambiguous", and a provenance *label* must never abort a write.
- `_pair_quality_metrics()` is memoised. It opens one stats JSON per pair and the
  explorer called it twice per redraw — 920 file opens per slider tick at 460 pairs.
  The cache is cleared by `filter_pairs_by_nmad`, which changes the pair list.
- **`TIOInversion.post_process()` now writes direction-suffixed GeoTIFF names** —
  `TOT_<date>_EW.tif` / `TOT_<date>_NS.tif` / `TOT_<date>_magn.tif` — instead of the
  same `TOT_<date>.tif` in both `inverse_EW/` and `inverse_NS/` (and unsuffixed in
  `inverse_magn/`). The old name never collided on disk — the per-direction
  directories already kept them apart — but it lost the direction the moment a file
  was copied elsewhere or listed flat. All three components now go through one
  `_tot_tif_name()` name-builder instead of deriving the pattern independently in
  `_tot_to_geotiff` and twice more in `post_process`, and
  `InversionExtractor._discover_tif_paths` strips the suffix back off when building
  its date keys, so `EW`/`NS`/`magn` still align on the same `YYYYMMDD` string. It
  also tolerates a pre-change unsuffixed file already on disk — stripping a suffix
  that isn't there is a no-op.

### Deprecated
- `TIOInversion._last_weight_mode` and `._last_combine` are now read-only views onto
  `_last_weights_params`, each emitting a `DeprecationWarning`. **Removal in 0.7.0**,
  the same horizon as `TIOInversion.prepare()`.

## [0.5.1] — 2026-08-31

### Fixed
- **The GMC log handler pinned `sys.stdout` at import time**, so it never saw a later
  swap. Inside a `rich.live.Live` region rich replaces `sys.stdout` with a `FileProxy`
  precisely so ordinary writes render *above* the bar; the handler kept writing to the
  original stream, underneath rich's cursor bookkeeping, and smeared the progress bar —
  it looked stuck or duplicated while the work proceeded and files landed correctly.
  `LazyStdoutHandler` now resolves `sys.stdout` at emit time, which fixes **every**
  progress bar in the package and also makes `contextlib.redirect_stdout` and notebook
  output capture work on GMC logs. As a side benefit, log lines are now ANSI-decoded by
  rich, so colours survive and bracketed text such as `[MedianCentering]` is no longer
  at risk of being read as console markup.
- Progress bars now degrade usefully with no terminal. `Live.refresh()` is a no-op
  unless the console is a terminal or a Jupyter kernel, so a redirected run (`nohup`,
  OAR, SLURM) rendered *nothing* until the loop ended and then dumped one final frame.
  Such runs now get throttled one-line progress records instead.

### Changed
- **`TIOInversion.prepare()` → `TIOInversion.prepare_inversion()`**, so the verb says
  what is being prepared (`Session.prepare_pairs_correlation` is the correlation-side
  counterpart). `prepare()` remains as a deprecated forwarder emitting both a
  `DeprecationWarning` and a GMC warning; **it will be removed in 0.7.0**.
- `extract_pairs_raw_displacements`, `apply_pairs_corrections` and `prepare_inversion`
  print **one header describing the whole run** instead of 1–5 log lines per pair. A
  3-step correction pipeline over 200 pairs previously emitted up to ~1800 lines, which
  buried the progress bar. The per-pair messages are unchanged when the same helpers are
  called directly on a single pair, and all three functions accept `verbose=True` to
  restore the old behaviour. Warnings and errors are unaffected either way.
- `TIOInversion.prepare_inversion` announces its steps *before* doing them; the previous
  code logged "Creating directory tree" after the tree was already created.

### Added
- `geomulticorr.core.console.BatchProgress` — one reusable two-row progress reporter
  (item label on row 1, bar on row 2) replacing the ~20-line rich `Live`/`Progress`
  block that was copy-pasted at nine call sites. Handles the label, the advance, the
  early-`continue` branches, the non-tty fallback and the log quieting. The six
  remaining call sites move onto it in a follow-up change.
- `geomulticorr._logging.quiet()` — context manager silencing low-severity GMC records
  for the duration of a block, with `extra=ALWAYS` as an escape hatch. Ranks records via
  the new `severity()` rather than by raw level number, because `LIST=31` and
  `LAUNCH=32` sit *above* `WARNING=30` and would slip past a plain `setLevel(WARNING)`.

## [0.5.0] — 2026-08-30

### Fixed
- **Grid alignment was checked by shape alone.** `TopoCorrection`,
  `TopoRampCorrection`, `SlopeRampCorrection` and the plotting helper `_dem_on_grid`
  guarded with `dem.data.shape != raster.data.shape`. Two rasters can share a shape and
  still sit on different ground, so a DEM with a matching shape but a different origin
  or CRS was used **as-is** — no error, no warning, a wrong topographic correction.
  Most likely to bite precisely when a DEM was prepared "at the right resolution and
  extent". All four sites now compare `(shape, transform, crs)`. When the old check
  would have passed and the new one does not, a `WARNING` names both grids and states
  that the pair's earlier output should be re-run; a routine regrid logs at `INFO`.
- **Moving-area polygons were rasterized without any CRS handling.**
  `_rasterize_moving_areas` passed geometries straight to
  `rasterio.features.geometry_mask`, which reads coordinates in the transform's
  coordinate space. Polygons in another CRS landed outside the grid, so the moving mask
  came back all-`False`, inverted to an all-`True` *stable* mask, and **the corrections
  were fitted on moving terrain — silently**. Every notebook used this path
  (`StableAreaMask(<path>)`); only the `gu.Vector` branch was safe. The target CRS is
  now threaded through `_resolve_stable_mask` and `StableAreaMask`, and a CRS-less
  GeoDataFrame warns instead of being assumed correct.
- `Session.get_dems()` called `pz.get_dem()` twice per pzone — once in the filter and
  once in the body — reading every DEM off disk twice with `load_data=True`.
- `TopoCorrection`, `TopoRampCorrection` and `SlopeRampCorrection` now declare
  `_REQUIRED_KWARGS = ("dem",)`. No correction class declared it, so
  `apply_pairs_corrections`' upfront validation never caught a missing `dem=`; the run
  failed deep inside the per-pair loop after wasted I/O.

### Features
- **Persisted reference DEM.** `Session.build_reference_dem()` crops a DEM to the pzone
  AOI, regrids it onto the reference grid, and writes it to the path `Pzone.get_dem()`
  already read — connecting `sieve_bulk(image_type="dem")`, `Pzone.get_dem()` and
  `DEMFinder.download_dem()`, which all existed but were wired to nothing. Once stored,
  the DEM shares the pair grid and the corrections stop re-warping it (previously twice
  per pair, plus once more for the control figure).
- **Moving-area polygon import.** `Session.load_moving_areas()` reprojects outlines to
  the session CRS, trims them to the reference grid, and stores them at
  `<pzone>/vector/<pz>_moving-areas.gpkg`; `get_moving_areas()` returns a `gu.Vector`
  ready for `StableAreaMask`. Polygons live with the project instead of at an absolute
  path in a notebook.
- New `geomulticorr/utils/_grid.py`: `grid_key`, `grids_match`, `describe_grid`,
  `regrid_to_ref`, `write_binary_raster` — no GMC imports, so `corrections` and `core`
  both use it. The 1-bit writer is now shared by the reference grid and the per-pair
  masks rather than duplicated.

### Changed
- `<pzone>/reference_raster/` added to the new layout (`PZ_KIND_REFERENCE_RASTER`,
  7 subfolders). Legacy-layout projects collapse it to the pzone root, as they already
  do for `reference_dem`/`vector`/`inversion`.
- `insert_pzone_from_file` now shares its input normalisation with the new loaders via
  `Session._normalize_vector_source()`. A CRS-less source is declared as the session CRS
  with a warning instead of failing in `reproject`.

## [0.4.2] — 2026-08-14

### Features
- **Per-pair stable-ground masks.** The boolean keep-mask that `FilterPipeline.compute()`
  produces was used to fit the corrections and then discarded, leaving no record of which
  pixels a correction was fitted on. `apply_pairs_corrections()` now writes it per pair, per
  component, into the pair folder as `{pa_key}-F_EWmask.tif` / `{pa_key}-F_NSmask.tif`
  (new `Pair.save_correction_masks()`; paths on `pair.pa_ew_mask_path` /
  `pair.pa_ns_mask_path`, also returned as `"ew_mask"` / `"ns_mask"` in the results dict).
  Written only when a `filter_pipeline` is supplied; the `overwrite=False` skip guard now
  treats a corrected-but-maskless pair as needing reprocessing.

  Masks are binary, so they are stored as **1-bit GeoTIFFs** (`NBITS=1` + DEFLATE): a
  1500×1500 mask is ~14 kB instead of the megabytes a float32 write would produce. GDAL,
  rasterio and QGIS expand `NBITS=1` transparently, so consumers see an ordinary uint8 0/1
  raster with no nodata — `0` means "not kept", not "no data".

### Changed
- **BREAKING (new-layout projects): the pzone-level `masks/` folder is removed.** It never
  held per-pair data. `PZ_KIND_MASKS` is gone and `NEW_LAYOUT_PZ_SUBDIRS` is now 6 entries;
  `pz_dir(pz, "masks")` raises `ValueError` so stale call sites fail loudly. The pzone-level
  moving-areas raster/vector pair (`<pz>_moving-areas_round-0.{tif,gpkg}`) now lives in
  `vector/`, and `migrate_to_new_structure()` moves it there. **Legacy-layout projects are
  unaffected** — `pz_dir(name, "vector")` already collapsed to the pzone root, which is
  exactly where those files sat. Existing new-layout projects with a populated `masks/`
  folder should move its contents into `vector/`.

## [0.4.1] — 2026-08-14

### Performance
- **Light control figures (~6× faster per pair).** `apply_pairs_corrections` spent ~83 % of its
  wall time in matplotlib, drawing 10+ Mpx rasters into panels that render under 1000 px. Every
  public `plot_*` now decimates for display first (`_preview` / `_preview_mask`, `preview_px`
  default 1400 px on the long axis), the hexbin grid drops from 1000 to 200 bins, and the
  redundant `bbox_inches="tight"` second render pass is gone. Measured on 3708×3158 PlanetScope
  output: the three figures written per pair go from **39.6 s to 6.5 s**, with smaller files and
  no visible difference. New `plot_level="light"|"full"` parameter on
  `Session.apply_pairs_corrections` (`PLOT_LEVELS` in `session.py`); `"full"` restores native
  resolution, 1000-bin hexbin and 150 dpi. Statistics written to the pair stats JSON are
  unchanged — only the numbers annotated inside the figures come from the decimated sample.

## [0.4.0] — 2026-08-11

### Features
- **Folder structure refactor (Option C: new-default, backward-compatible)** — New projects use a flatter, Pzone-centric layout (`<pzone>/{optical,image_correlation,reference_dem,masks,vector,inversion,figures}/`) instead of the nested `raster_data_<project>/<pzone>/` wrapper. Single unified path resolver `Session.pz_dir(pz_name, kind)` handles both layouts transparently. Legacy projects (v0.3.x and earlier) continue working unchanged, with opt-in migration via `Session.migrate_to_new_structure()`.
- **Per-pzone figures** — For new-layout projects, `save_pairs_figure()` routes single-pzone frames to `<pzone>/figures/<subdir>/` (fallback to project-wide `figures/` for multi-pzone). Explicit `pz_name` parameter overrides automatic routing.
- **Migration helper** — `Session.migrate_to_new_structure(dry_run=True/False)` consolidates legacy projects to the new layout: moves folders, rewrites geodatabase path columns (th_path, pa_path, pa_disparity_f_path), backs up the geodatabase, and updates the session state.
- **Fixed `copy_geodb()` bug** — Was using `shutil.copytree()` (requires directory) on a `.gpkg` file (single file); now uses `shutil.copy2()`.

### Other
- bump: 0.3.0 → 0.4.0

## [0.3.0] — 2026-07-28

### Features
- pair figure export to html/png/jpg/pdf/svg with deterministic names. Self-contained interactive html via plotly plus publication-quality raster and vector output via the matplotlib twins — no kaleido dependency. File names are a pure function of the parameters ({pzone}_{view}_{strategy}[_maxstep{n}] [_dt{min}-{max}]), so re-running a sweep refreshes files instead of accumulating copies. (6d54850)
- multi-view pairing-strategy explorer (chord, network, dt histogram). Plot-kind dropdown with four views over one cached candidate frame, so switching view never re-pairs. Chord places dates proportionally to time with a colour ring, year ticks and optional arrowheads; network mirrors backward pairs below the timeline. Every repeated element is batched into one artist: ~1040 ms -> ~50 ms per redraw at 460 pairs. Also replaces the deprecated matplotlib cm.get_cmap, removed in 3.11. interactive=False returns (frame, fig) for scripts and batch jobs: no ipywidgets import, no display required. BREAKING CHANGE: plot_pairs_chord keeps its signature but produces a different figure (time-proportional angles, colour ring, no colorbar — code reading fig.axes[1] will break). plot_pairs_network mirrors backward pairs by default; pass mirror_direction=False for the previous layout. figure_network's color_by default moved from "direction" to "dt". (fc5883e)
- shared pair-layout geometry and canonical pairs-frame contract. Pure-numpy layout maths (decimal year, circular time scale, Bezier sampling, chord/arc polylines, colour-ring mesh, arrowhead tangents, signed arc heights) plus a single pairs-frame contract built either from candidate index pairs or from committed pairs, so a preview and a commit render identically. Consolidates three duplicated decimal-year implementations. (d3b1152)

### Other
- bump: 0.2.7 → 0.3.0 (20e3d50)

## [0.2.7] — 2026-07-27

### Improvements
- separate module for print control tables (a9b1d1a)

## [0.2.6] — 2026-07-27

### Features
- separate module for print control tables (53b3959)

## [0.2.5] — 2026-07-15

### Features
- `explore_pairs_strategy()` interactively with Plottly; update: session.py and pzone.py for pair indexing and update interactively (8639c1c)

## [0.2.4] — 2026-07-09

### Improvements
- separate control plots for each correction method; update: session.py for saving control plots (6b2fe66)

## [0.2.3] — 2026-07-09

### Features
- combine weights using spatial method (NMAD and CC); UnitTest for weights method (2212b56)

## [0.2.2] — 2026-07-08

### Features
- UnitTest for `Destriping()` methods and `FitFourierStripProfile()` (61051b5)

## [0.2.0] — 2026-07-06

### Features
- major update weighting calculation (6 methods) and unit test (1e8277c)
- `save_pair_weight()` on unit test (bd7b721)
- major update weighting calculation (6 methods); sync weights and inversion stats with GPKG database; `explore_weights()` interactively function on Geojson and GPKG database; update: in function documentation (f0765a7)
- `save_pair_weight()` function on Geojson and GPKG database (f279a58)
- `save_pair_weight()` on init file (4afada9)
- sync_pairs_weight() Sync important statistics in GPKG database (7a97343)

### Improvements
- ipywidgets, ploty for interactive data analysis (6096436)

## [0.1.2] — 2026-07-02

### Features
- unit test for stats.py module. Using `Mock` for generate synthetic data until we get the examples. (21d91c8)
- Enriching default statistics on CC map. Estimation of general CC quality score based on fixed thresholds (0.25; 0.5; 0.75) and the proportion of valid pixels. add functions: `fraction_above() and count_above()`. Function helper in black format (47a9bc2)

### Bug Fixes
- homogenize template geodatabase and `pair.to_pdserie()` function for better sync (31ee1f9)

### Improvements
- small modifications on raster statistics keys after `save_corrected_stats()`. add new key final_corrected_stats() after corrections. Even it is redundant, it allows to isolate final stats; add: `sync_pairs_stats()`, `sync_raw_stats()` and `sync_corrected_stats()`; add: sync_geodb argument to `extract_pairs_raw_displacements()`, `apply_pairs_corrections()`, for syncing to GPKG database (65169be)

## [0.1.1] — 2026-06-30

### Improvements
- `README` with new `DirectionalBiasCorrection()` method (052851a)

## [0.1.0] — 2026-06-30

### Features
- tutorial notebooks for VieuxMarinet (157cff9)
- and  for already cropped images. (a4b2435)
- plot helpres to DirectionalBiasCorrection filter. (b43492d)
- DirectionalBiasCorrection filter with directional-profile fit. Reduce orthorectification bands on displacement rasters. (f651a9e)
- corr-search example in function doc. (2af00d1)
- auxiliary files with excluded file list. (c8444b9)
- exclude_patterns option in . usefull for PlanetScope images; add:  to update pairs status in database; add: summary_tables for printing in console; add: fancy progress bar with richtext library (4e390b1)
- base notebooks for developments (ef636eb)
- inversion extractor class (3256285)
- downsample and target resoludion at extract_raw_displacements() (7ebebb7)
- sync_pairs_after_cluster method; fix: avoid clean directory in cluster mode; fix: oarsub runs always with full path (9e75090)
- base full GMC project (f7c93ee)
- temporary logo folder (bf7a1bc)
- SPOT 6/7 data download exemples (439739a)
- .env Environment variables (b96eb65)
- tot to tif; sigmode weight function; write_launch_script; post_proces() (3964ba1)
- function documentation; fix: functions in agreement with geoutils (1ce6aba)
- pre, proc modules for launching TIO_inversion. (79f6264)
- GMC local ressources; tempate database, QGIS project (b101744)
- base folder for motion analysis (e5c9816)
- save_corrected_stats(), compute_array_stats() (187fa5c)
- hpc headers based on local available ressources (637b8c3)
- plot functions (a1c67ad)
- import utils.py functions (69b0d7f)
- init module for tests/utils (1bc1f21)
- init module for tests/stats (f239aea)
- init module for tests/inversion (59282c2)
- init module for tests/fixtures (4389b01)
- conftest.py rules for core module. (119a4ab)
- init module for tests/core/ (b305b38)
- test_masks.py with synthetic data (defecd5)
- test_fit.py with synthetic data (731e9b1)
- test_corrections.py with synthethic data (2c76dfd)
- conftest.py rules with synthethic data (a2c701b)
- init module for test/corrections (9696c7a)
- init module for importing (084d0b8)
- mask.py add mask class for filtering values (5fd2be3)
- fit.py mofule for pure mathemathical calculations. (c1f8d34)
- corrections clases and module. (012f3a1)
- functions help; fix: black text formatter. (1213dd7)
- caplog_gmc fixture for cleaner tests; function help using reST style; black formatter (76ed280)
- _logging.py small edits; fix:init.py import modules (ab1a665)
- extract_pairs_raw_displacements();fix:sync pa_status launch_pairs_correlation (e9273e5)
- license statement AGPLv3; fix:old asp structure extract_raw_displacements() (46b8188)
- example notebooks (e1a8e4c)
- plot_show_raw_results; histogram; rounded_limits (a21cf3b)
- license statement AGPL3 (c22cce1)
- automatic version handling (62a1f99)
- python wrappers for image correlation using ASP (85aa89d)

### Bug Fixes
- add GMC logo and docs/_static structure (d3f344e)
- out_dtype ad out_nodata in geoutils. Change gu.save to gu.to_file in agreement with the latest version of GeoUtils. (51e73de)
- out and error log files (hpc) in correct pair directory (e0525ff)
- fix canonical grid for inversion in mixed sensors example (fd6dd05)
- differences in grid size in TopoCorrection.fit(), TopoRampCOrrection.fit() and SlopeRampCorrection.fit(). Force to reproject for match grid size (3bc046e)
- full path on binary files (77d5601)
- updated micromamba env (96cb3b1)
- fix missing name from PlanetScope images (9493679)
- keep correlation parameters and bash job (d858a5c)
- apply_pair_corrections() pipeline and function help (6530d6c)
- fix EW, NS, NCC paths (5cb8e77)
- import missing functions (318e464)
- add geoutils0.2.5; pytest libs; python formatter; gdal libs; jupyterlab (fc2b86d)
- modif in general conftest.py on gmc._logging (2abdd07)
- pa_cc_raw_path in compute_pair_raw_stats (6ed7ef2)
- colors on prints; help on inner methods (dee3e4e)
- add corr_eval within same processing script; fix:symlink to cropped images (4c6dedb)
- fix automatic version handling, path to __init__.py (fc8c009)
- typo error on __init__.py (e0ed10f)
- remove - from hamonize sensor func (946c75b)

### Improvements
- ignore tests/__pycache__ (d252989)
- refresh GMC logo assets (light/dark variants) (905d168)
- small update in README.md (d4ff4a7)
- GMC logger icons using ANSI outputs (070877b)
- GMC logger icons using ANSI outputs (584d03c)
- readme (71b3f47)
- rich text library (a1625e0)
- inversion extractor class (c3f4da0)
- unit test useless files (e6ba000)
- documentation for each function. (db2117f)
- sensor_filter in get_valid_pairs_with_strategy_overview() and get_pairs_with_strategy() (2ef0331)
- sensor_filter in pairs_with_strategy(); insert gaoraster_bank in draw_polygon_manually(); add: apply_pair_corrections() in a single function. (fef633a)
- import inversion modules (42d7da0)

### Testing
- add correlation module integration and unit tests (bcf3e0e)
- add correlation module integration and unit tests; test_integration.py: ASP correlation workflow tests (8becccb)
- add correlation module integration and unit tests; test_asp.py: ASP class instantiation tests (44bd3d3)
- add correlation module integration and unit tests; test_command_building.py: ASP command building tests (e6eb1f2)
- add correlation module integration and unit tests; test_parameters.py: Correlation parameters tests (9c05cc4)
- add correlation module integration and unit tests; conftest.py: Shared fixtures for correlation tests (d75c2e9)

### Other
- Add/update notebooks (bbfa162)
- first test in _logging.py (63e284f)
- small deletes (9fbe963)
- Remove correlation.py and supported_sensors.py (e8f4b8e)
- set up version 0.1.0 o __init__.py (859c7e6)
- move notebooks to top-level notebooks/ directory (ccc6cbb)
- restructure into subpackages (core, correlation, stats, inversion, gee, utils) (f0d0850)
- remove src/ layout, old tests, and stale tracked files (b1c94a5)
- add utilities for normalizing satellite sensors (f1f0282)
- add logging module for fancy prints (46e077e)
- add generic typping aliases for internal use (f42606d)
- Update licence AGPL-3.0 (acc08ec)
- Replace bash installer with Python implementation (install_ASP.py) (54ae771)
- Add tool config to pyproject.toml (199bcd1)
- Add tool config to pyproject.toml (380291d)
- Add zenodo badge on README (12189f5)
