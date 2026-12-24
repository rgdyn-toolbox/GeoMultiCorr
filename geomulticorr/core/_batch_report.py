#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------- #
# Copyright (C) 2026 GeoMultiCorr developers | All rights reserved.
#
# This file is part of the GeoMultiCorr (GMC) project.
# https://github.com/rgdyn-toolbox/GeoMultiCorr
#
# _batch_report.py
# creation date: 2026-12-23.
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
"""Console report of a batch loop: main steps only, one line per kind of problem.

A batch method (``extract_pairs_raw_displacements``, ``apply_pairs_corrections``,
…) prints a start line, the progress bar and an end line. Everything it has to
say about *individual* items goes through this module, which turns N lines into
one: skipped items (:func:`log_skipped`), failed items (:func:`log_failures`),
and warnings repeated from one item to the next (:class:`BatchWarnings`). The
full lists are logged at DEBUG level.
"""

from __future__ import annotations

import contextlib
import logging
import time
import warnings
from collections import Counter
from typing import Iterator, Sequence

from geomulticorr._logging import logger
from geomulticorr.core.console.progress import _fmt_duration

#: Notices about future library versions: nothing the user can act on, DEBUG only.
_FOR_DEVELOPERS = (DeprecationWarning, PendingDeprecationWarning)

#: Items named in an aggregated line; the others are counted.
MAX_NAMED = 3


def first_items(items: Sequence[str], sep: str = ", ") -> str:
    """Return the first :data:`MAX_NAMED` *items* joined, and how many more there are."""
    more = f" (+{len(items) - MAX_NAMED} more)" if len(items) > MAX_NAMED else ""
    return sep.join(items[:MAX_NAMED]) + more


def log_failures(what: str, failures: list[tuple[str, str]]) -> None:
    """Report the failed items of a batch loop once, after the loop.

    :param what: What the loop did, e.g. ``"Similarity"``.
    :type what: str
    :param failures: ``(item, error message)`` per failed item.
    :type failures: list[tuple[str, str]]
    """
    if not failures:
        return
    lines = [f"{item}: {err}" for item, err in failures]
    for line in lines:
        logger.debug(f"{what} failed: {line}")
    logger.warning(f"{what}: {len(lines)} failed: {first_items(lines, '; ')}")


def log_skipped(what: str, reason: str, items: list[str]) -> None:
    """Report the items a batch loop skipped for the same *reason*, once.

    :param what: What the loop did, e.g. ``"Extraction"``.
    :type what: str
    :param reason: Why they were skipped, e.g. ``"disparity raster not found"``.
    :type reason: str
    :param items: Names of the skipped items.
    :type items: list[str]
    """
    if not items:
        return
    for item in items:
        logger.debug(f"{what} skipped {item}: {reason}")
    logger.warning(f"{what}: {len(items)} skipped, {reason}: {first_items(items)}")


def log_done(what: str, t0: float, **counts: int) -> None:
    """Log the end line of a batch: ``"Extraction done in 1:22 — 9 ok, 3 skipped"``.

    :param what: What the loop did.
    :type what: str
    :param t0: ``time.monotonic()`` at the start of the batch.
    :type t0: float
    :param counts: Number of items per outcome (underscores are shown as spaces);
        a zero count is left out, except the first one.
    """
    shown = [
        f"{n} {name.replace('_', ' ')}"
        for k, (name, n) in enumerate(counts.items())
        if n or k == 0
    ]
    logger.success(
        f"{what} done in {_fmt_duration(time.monotonic() - t0)} — {', '.join(shown)}"
    )


class _RepeatFilter(logging.Filter):
    """Let the first of identical WARNING records through, count the others."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: Counter[str] = Counter()

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno != logging.WARNING:
            return True
        message = record.getMessage()
        self.seen[message] += 1
        return self.seen[message] == 1


class BatchWarnings:
    """Collapse the warnings a batch loop repeats from one item to the next.

    Two kinds of repeats are handled:

    - **GMC log warnings** with the same text (the misaligned-DEM message of the
      topographic corrections, for instance): the first is shown when it happens,
      the others are counted.
    - **Python warnings** raised inside :meth:`item`, typically by a third-party
      library: recorded, then reported once per message with their count.

    The report comes when the block ends, so enter it *before* the progress bar::

        with BatchWarnings("Extraction") as notes, BatchProgress(n) as bar:
            for pair in bar.track(pairs):
                with notes.item():
                    ...

    The warning filters in force are respected: what the user ignores stays
    ignored, what is turned into an error (``-W error``) still raises.

    :param what: What the loop does, prefix of the report lines.
    :type what: str
    :param enabled: ``False`` (``verbose=True`` runs) lets everything through.
    :type enabled: bool
    """

    def __init__(self, what: str, *, enabled: bool = True) -> None:
        self.what = what
        self.enabled = enabled
        self.python: Counter[str] = Counter()
        self._repeats = _RepeatFilter()

    def __enter__(self) -> "BatchWarnings":
        if self.enabled:
            logger.addFilter(self._repeats)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.enabled:
            logger.removeFilter(self._repeats)
            self._report()
        return False

    @contextlib.contextmanager
    def item(self) -> Iterator[None]:
        """Record the Python warnings raised while one item is processed."""
        if not self.enabled:
            yield
            return
        with warnings.catch_warnings(record=True) as caught:
            try:
                yield
            finally:
                for w in caught:
                    first_line = str(w.message).strip().split("\n")[0]
                    text = f"{w.category.__name__}: {first_line}"
                    logger.debug(f"{w.filename}:{w.lineno}: {text}")
                    if not issubclass(w.category, _FOR_DEVELOPERS):
                        self.python[text] += 1

    def _report(self) -> None:
        for message, n in self._repeats.seen.items():
            if n > 1:
                logger.warning(
                    f"{self.what}: shown once, raised {n} times: "
                    f"{message.splitlines()[0]}"
                )
        if self.python:
            total = sum(self.python.values())
            detail = [f"{m} ×{n}" for m, n in self.python.most_common()]
            logger.warning(
                f"{self.what}: {total} Python warning(s): {first_items(detail, '; ')}"
            )
