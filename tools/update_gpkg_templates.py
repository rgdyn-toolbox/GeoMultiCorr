"""Bring the shipped geodatabase templates up to the code's layer schemas.

Adds to the ``Thumbs`` and ``Pairs`` layers of every
``geomulticorr/resources/project_template/GMC_geodatabase_*.gpkg`` the columns
of ``THUMB_LAYER_COLUMNS`` / ``PAIR_LAYER_COLUMNS`` they lack, then switches
the file out of WAL mode and VACUUMs it. Existing columns, their types and
their rows are left alone, so the script is safe to re-run: run it again after
adding a column to one of the two constants, and commit the regenerated files.

Usage::

    env -u PROJ_LIB ~/micromamba/envs/gmc_env/bin/python tools/update_gpkg_templates.py [--check]

``--check`` only reports the missing columns and exits 1 if there are any.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from geomulticorr.core.pair import PAIR_LAYER_COLUMNS
from geomulticorr.core.thumb import THUMB_LAYER_COLUMNS

TEMPLATE_DIR = (
    Path(__file__).resolve().parent.parent
    / "geomulticorr"
    / "resources"
    / "project_template"
)
LAYERS = {"Thumbs": THUMB_LAYER_COLUMNS, "Pairs": PAIR_LAYER_COLUMNS}

# pandas dtype -> SQLite / GeoPackage column type (what OGR writes itself).
SQL_TYPES = {
    "str": "TEXT",
    "float64": "REAL",
    "int64": "INTEGER",
    "datetime64[ns]": "DATETIME",
}


def missing_columns(con: sqlite3.Connection) -> dict[str, list[str]]:
    """``{layer: [column, ...]}`` of the schema columns absent from the file."""
    out = {}
    for layer, schema in LAYERS.items():
        have = {row[1] for row in con.execute(f'PRAGMA table_info("{layer}")')}
        out[layer] = [c for c in schema if c not in have]
    return out


def update(path: Path, check: bool) -> int:
    """Add the missing columns to *path* and fix stale feature counts.

    Returns how many changes were (or, with *check*, would be) made.
    """
    con = sqlite3.connect(path)
    try:
        todo = missing_columns(con)
        n = sum(len(v) for v in todo.values())
        for layer, cols in todo.items():
            for col in cols:
                sql_type = SQL_TYPES[LAYERS[layer][col]]
                print(f"{path.name}: {layer}.{col} {sql_type}")
                if not check:
                    con.execute(f'ALTER TABLE "{layer}" ADD COLUMN "{col}" {sql_type}')
        # OGR sizes its reads from gpkg_ogr_contents.feature_count; QGIS left
        # some of these stale (layer_styles said 10 for 11 rows), which makes
        # OGR drop the last rows. Recount every table.
        stale = [
            (table, real)
            for table, stored in con.execute(
                "SELECT table_name, feature_count FROM gpkg_ogr_contents"
            ).fetchall()
            if stored
            != (real := con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        ]
        for table, real in stale:
            print(f"{path.name}: {table} feature_count -> {real}")
            n += 1
            if not check:
                con.execute(
                    "UPDATE gpkg_ogr_contents SET feature_count = ? WHERE table_name = ?",
                    (real, table),
                )
        if not check:
            con.commit()
            # A template in WAL mode leaves -wal/-shm files beside itself on
            # every read; the rollback journal does not.
            con.execute("PRAGMA journal_mode=DELETE")
            con.execute("VACUUM")
    finally:
        con.close()
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report only")
    args = parser.parse_args(argv)
    total = 0
    for path in sorted(TEMPLATE_DIR.glob("GMC_geodatabase_*.gpkg")):
        total += update(path, args.check)
    print(f"{total} change(s) {'needed' if args.check else 'made'}")
    return 1 if (args.check and total) else 0


if __name__ == "__main__":
    sys.exit(main())
