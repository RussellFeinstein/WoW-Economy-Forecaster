"""
Pre-aggregated rollup table management.

Two rollup tables cache daily aggregates from ``market_observations_normalized``:

- ``daily_rollup_archetype``: grain (archetype_id, realm_slug, obs_date)
- ``daily_rollup_item``:      grain (item_id, realm_slug, obs_date)

After each hourly ingest, the previous and current UTC dates are re-aggregated
via UPSERT (two dates so post-midnight runs complete the prior day's tail).
All downstream consumers (daily_agg, drift, viz, margins, ...) read from the
rollup instead of scanning the full 110M-row normalized table.

Both tables store zero-inclusive AND positive-only price aggregates because
consumers differ on whether they filter ``price_gold > 0``.

The WHERE predicates compare ``observed_at`` as a raw column against a
half-open date range so ``idx_obs_norm_realm_outlier_time`` can serve them;
wrapping the column in ``DATE()`` there would force a table scan (issue #65).
``DATE(mon.observed_at)`` stays in the SELECT list and GROUP BY only, where it
cannot affect index use, and with the range covering exactly one date it
produces the same single group the old equality predicate did.

A date is rolled up when it is behind and never when the write would lower its
count (issue #177). ``rollup_gap`` compares a date's non-outlier normalized
rows with ``SUM(obs_count)`` in ``daily_rollup_item``. Once the pruner has
taken part of a date, the rows that survive describe a smaller day, and
an UPSERT can replace an item's row but cannot remove the row of an item
whose observations are all gone. ``backfill_rollups`` refuses such a date.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import Enum

logger = logging.getLogger(__name__)


# ── Archetype rollup UPSERT ──────────────────────────────────────────────────

_UPSERT_ARCHETYPE_SQL = """
INSERT INTO daily_rollup_archetype (
    archetype_id, realm_slug, obs_date,
    obs_count, price_sum_all, price_sum_sq_all,
    price_obs_count, price_sum, price_sum_sq, price_min, price_max,
    qty_weighted_price_sum, qty_weight_sum,
    market_value_sum, market_value_count,
    historical_value_sum, historical_value_count,
    quantity_sum, auctions_sum, is_volume_proxy
)
SELECT
    i.archetype_id,
    mon.realm_slug,
    DATE(mon.observed_at)                                                       AS obs_date,
    COUNT(*)                                                                    AS obs_count,
    COALESCE(SUM(mon.price_gold), 0.0)                                         AS price_sum_all,
    COALESCE(SUM(mon.price_gold * mon.price_gold), 0.0)                        AS price_sum_sq_all,
    SUM(CASE WHEN mon.price_gold > 0 THEN 1 ELSE 0 END)                       AS price_obs_count,
    COALESCE(SUM(CASE WHEN mon.price_gold > 0
        THEN mon.price_gold END), 0.0)                                         AS price_sum,
    COALESCE(SUM(CASE WHEN mon.price_gold > 0
        THEN mon.price_gold * mon.price_gold END), 0.0)                        AS price_sum_sq,
    MIN(CASE WHEN mon.price_gold > 0 THEN mon.price_gold END)                  AS price_min,
    MAX(CASE WHEN mon.price_gold > 0 THEN mon.price_gold END)                  AS price_max,
    COALESCE(SUM(CASE WHEN mon.price_gold > 0
        THEN mon.price_gold * COALESCE(mon.quantity_listed, 1) END), 0.0)      AS qty_wp_sum,
    COALESCE(SUM(CASE WHEN mon.price_gold > 0
        THEN COALESCE(mon.quantity_listed, 1) END), 0.0)                       AS qty_w_sum,
    SUM(mon.market_value_gold)                                                  AS mv_sum,
    COUNT(mon.market_value_gold)                                                AS mv_count,
    SUM(mon.historical_value_gold)                                              AS hv_sum,
    COUNT(mon.historical_value_gold)                                            AS hv_count,
    SUM(mon.quantity_listed)                                                    AS qty_sum,
    SUM(mon.num_auctions)                                                       AS auc_sum,
    CASE WHEN MAX(mon.quantity_listed) IS NULL THEN 1 ELSE 0 END               AS vol_proxy
FROM market_observations_normalized mon
JOIN items i ON mon.item_id = i.item_id
WHERE i.archetype_id IS NOT NULL
  AND mon.is_outlier  = 0
  AND mon.realm_slug  = ?
  AND mon.observed_at >= ?
  AND mon.observed_at <  DATE(?, '+1 day')
GROUP BY i.archetype_id, mon.realm_slug, DATE(mon.observed_at)
ON CONFLICT(archetype_id, realm_slug, obs_date) DO UPDATE SET
    obs_count              = excluded.obs_count,
    price_sum_all          = excluded.price_sum_all,
    price_sum_sq_all       = excluded.price_sum_sq_all,
    price_obs_count        = excluded.price_obs_count,
    price_sum              = excluded.price_sum,
    price_sum_sq           = excluded.price_sum_sq,
    price_min              = excluded.price_min,
    price_max              = excluded.price_max,
    qty_weighted_price_sum = excluded.qty_weighted_price_sum,
    qty_weight_sum         = excluded.qty_weight_sum,
    market_value_sum       = excluded.market_value_sum,
    market_value_count     = excluded.market_value_count,
    historical_value_sum   = excluded.historical_value_sum,
    historical_value_count = excluded.historical_value_count,
    quantity_sum           = excluded.quantity_sum,
    auctions_sum           = excluded.auctions_sum,
    is_volume_proxy        = excluded.is_volume_proxy,
    updated_at             = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
"""


# ── Item rollup UPSERT ───────────────────────────────────────────────────────

_UPSERT_ITEM_SQL = """
INSERT INTO daily_rollup_item (
    item_id, realm_slug, obs_date,
    obs_count, price_sum, price_sum_sq, price_min, price_max,
    price_obs_count_pos, price_sum_pos,
    qty_weighted_price_sum, qty_weight_sum,
    qty_weighted_price_sum_pos, qty_weight_sum_pos,
    quantity_sum, auctions_sum
)
SELECT
    mon.item_id,
    mon.realm_slug,
    DATE(mon.observed_at)                                                       AS obs_date,
    COUNT(*)                                                                    AS obs_count,
    COALESCE(SUM(mon.price_gold), 0.0)                                         AS price_sum,
    COALESCE(SUM(mon.price_gold * mon.price_gold), 0.0)                        AS price_sum_sq,
    MIN(mon.price_gold)                                                         AS price_min,
    MAX(mon.price_gold)                                                         AS price_max,
    SUM(CASE WHEN mon.price_gold > 0 THEN 1 ELSE 0 END)                       AS poc_pos,
    COALESCE(SUM(CASE WHEN mon.price_gold > 0
        THEN mon.price_gold END), 0.0)                                         AS ps_pos,
    COALESCE(SUM(
        mon.price_gold * COALESCE(mon.quantity_listed, 1)), 0.0)               AS qwp_sum,
    COALESCE(SUM(COALESCE(mon.quantity_listed, 1)), 0.0)                       AS qw_sum,
    COALESCE(SUM(CASE WHEN mon.price_gold > 0
        THEN mon.price_gold * COALESCE(mon.quantity_listed, 1) END), 0.0)      AS qwp_pos,
    COALESCE(SUM(CASE WHEN mon.price_gold > 0
        THEN COALESCE(mon.quantity_listed, 1) END), 0.0)                       AS qw_pos,
    SUM(mon.quantity_listed)                                                    AS qty_sum,
    SUM(mon.num_auctions)                                                       AS auc_sum
FROM market_observations_normalized mon
WHERE mon.is_outlier  = 0
  AND mon.realm_slug  = ?
  AND mon.observed_at >= ?
  AND mon.observed_at <  DATE(?, '+1 day')
GROUP BY mon.item_id, mon.realm_slug, DATE(mon.observed_at)
ON CONFLICT(item_id, realm_slug, obs_date) DO UPDATE SET
    obs_count                  = excluded.obs_count,
    price_sum                  = excluded.price_sum,
    price_sum_sq               = excluded.price_sum_sq,
    price_min                  = excluded.price_min,
    price_max                  = excluded.price_max,
    price_obs_count_pos        = excluded.price_obs_count_pos,
    price_sum_pos              = excluded.price_sum_pos,
    qty_weighted_price_sum     = excluded.qty_weighted_price_sum,
    qty_weight_sum             = excluded.qty_weight_sum,
    qty_weighted_price_sum_pos = excluded.qty_weighted_price_sum_pos,
    qty_weight_sum_pos         = excluded.qty_weight_sum_pos,
    quantity_sum               = excluded.quantity_sum,
    auctions_sum               = excluded.auctions_sum,
    updated_at                 = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
"""


# ── Public API ────────────────────────────────────────────────────────────────


def upsert_archetype_rollup(
    conn: sqlite3.Connection,
    realm_slug: str,
    obs_date: str,
) -> int:
    """Recompute and upsert archetype-grain rollup rows for one (realm, date).

    Scans only ``market_observations_normalized`` rows matching the given
    realm + date.  Returns number of rows upserted.
    """
    cur = conn.execute(_UPSERT_ARCHETYPE_SQL, (realm_slug, obs_date, obs_date))
    conn.commit()
    return cur.rowcount


def upsert_item_rollup(
    conn: sqlite3.Connection,
    realm_slug: str,
    obs_date: str,
) -> int:
    """Recompute and upsert item-grain rollup rows for one (realm, date).

    Returns number of rows upserted.
    """
    cur = conn.execute(_UPSERT_ITEM_SQL, (realm_slug, obs_date, obs_date))
    conn.commit()
    return cur.rowcount


def upsert_rollups_for_date(
    conn: sqlite3.Connection,
    realm_slug: str,
    obs_date: str | date,
) -> tuple[int, int]:
    """Update both rollup tables for one (realm, date).

    Args:
        conn:       Open SQLite connection.
        realm_slug: Realm to update.
        obs_date:   Calendar date (str ``YYYY-MM-DD`` or ``date`` object).

    Returns:
        Tuple of (archetype_rows_upserted, item_rows_upserted).
    """
    d = str(obs_date)
    arch = upsert_archetype_rollup(conn, realm_slug, d)
    item = upsert_item_rollup(conn, realm_slug, d)
    return arch, item


# ── Gap check (issue #177) ────────────────────────────────────────────────────


class RollupGapState(str, Enum):
    """How a date's item rollup stands against its normalized rows."""

    LEVEL = "level"
    BEHIND = "behind"
    WOULD_SHRINK = "would shrink"
    NO_SOURCE_ROWS = "no source rows"


@dataclass(frozen=True)
class RollupGap:
    """One date's non-outlier normalized row count against its item rollup."""

    obs_date: str
    normalized_rows: int
    rollup_rows: int
    state: RollupGapState


# Its own statement on purpose. It repeats the item UPSERT's filter and its
# half-open range so the count is the SUM(obs_count) that statement writes, but
# the two share no text: a line inside both UPSERTs is a learning-bank anchor.
_GAP_NORMALIZED_SQL = """
SELECT COUNT(*)
FROM market_observations_normalized
WHERE is_outlier  = 0
  AND realm_slug  = ?
  AND observed_at >= ?
  AND observed_at <  DATE(?, '+1 day')
"""

_GAP_ROLLUP_SQL = """
SELECT COALESCE(SUM(obs_count), 0)
FROM daily_rollup_item
WHERE realm_slug = ?
  AND obs_date   = ?
"""

# One aggregate per statement: SQLite answers MIN or MAX of an indexed column
# with a single seek only when it is the query's one aggregate (issue #59).
_RANGE_MIN_SQL = """
SELECT MIN(observed_at)
FROM market_observations_normalized
WHERE realm_slug = ? AND is_outlier = 0
"""

_RANGE_MAX_SQL = """
SELECT MAX(observed_at)
FROM market_observations_normalized
WHERE realm_slug = ? AND is_outlier = 0
"""


def _as_date(value: str | date, name: str) -> date:
    """Coerce a bound to a plain date.

    A datetime is a date, and its str() carries a time of day: bound as an
    obs_date it matches no rollup row, so the date would read behind forever.
    A string must be YYYY-MM-DD (date.fromisoformat also takes 20261107).
    """
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be YYYY-MM-DD, got {value!r}") from exc


def _dates(first: date, last: date) -> list[date]:
    return [first + timedelta(days=n) for n in range((last - first).days + 1)]


def _gap_for_date(conn: sqlite3.Connection, realm_slug: str, d: date) -> RollupGap:
    day = d.isoformat()
    normalized = int(
        conn.execute(_GAP_NORMALIZED_SQL, (realm_slug, day, day)).fetchone()[0]
    )
    rolled_up = int(conn.execute(_GAP_ROLLUP_SQL, (realm_slug, day)).fetchone()[0])

    if normalized == 0:
        # Checked first: a pruned date still has its rollup and is not level.
        state = RollupGapState.NO_SOURCE_ROWS
    elif normalized == rolled_up:
        state = RollupGapState.LEVEL
    elif normalized > rolled_up:
        state = RollupGapState.BEHIND
    else:
        state = RollupGapState.WOULD_SHRINK
    return RollupGap(day, normalized, rolled_up, state)


def rollup_gap(
    conn: sqlite3.Connection,
    realm_slug: str,
    start: str | date,
    end: str | date,
) -> list[RollupGap]:
    """Compare normalized rows with the item rollup, one entry per date.

    Each date from ``start`` to ``end`` inclusive reads one of four states:

    - ``level``: the rollup holds exactly the non-outlier normalized rows.
    - ``behind``: more normalized rows than the rollup holds, or no rollup.
    - ``would shrink``: fewer normalized rows than the rollup, above zero.
    - ``no source rows``: no normalized rows, whatever the rollup holds.

    Only the item rollup is read. That is sound because the item upsert is
    the last write for a date, so a level item rollup has an archetype rollup
    written from the same rows behind it.

    Raises:
        ValueError: A bound is not a date or ``YYYY-MM-DD``, or ``start`` is
            after ``end``.
    """
    first = _as_date(start, "start")
    last = _as_date(end, "end")
    if first > last:
        raise ValueError(f"start {first} is after end {last}")
    return [_gap_for_date(conn, realm_slug, d) for d in _dates(first, last)]


def normalized_date_range(
    conn: sqlite3.Connection,
    realm_slug: str,
) -> tuple[date, date] | None:
    """First and last dates holding non-outlier normalized rows, or None.

    observed_at is zero-padded ISO-8601 text, so its first ten characters
    are the date and the lexicographic MIN and MAX are the chronological ones.
    """
    oldest = conn.execute(_RANGE_MIN_SQL, (realm_slug,)).fetchone()[0]
    if oldest is None:
        return None
    newest = conn.execute(_RANGE_MAX_SQL, (realm_slug,)).fetchone()[0]
    return date.fromisoformat(oldest[:10]), date.fromisoformat(newest[:10])


@dataclass(frozen=True)
class BackfillResult:
    """What one ``backfill_rollups`` call wrote and what it left alone.

    ``written`` and ``skipped`` carry each date's gap as it was read before
    the write. ``skipped`` holds every date in the range that was not written,
    and its state says why.
    """

    archetype_rows: int = 0
    item_rows: int = 0
    written: tuple[RollupGap, ...] = ()
    skipped: tuple[RollupGap, ...] = ()


def backfill_rollups(
    conn: sqlite3.Connection,
    realm_slug: str,
    batch_days: int = 7,
    progress_callback: Callable[[int, int], None] | None = None,
    *,
    start: str | date | None = None,
    end: str | date | None = None,
    only_behind: bool = False,
) -> BackfillResult:
    """Roll up a range of dates, never lowering a date's count.

    A date is written when it is behind, and when it is level unless
    ``only_behind`` is set. A date that would shrink or has no source rows is
    never written: the rows that survive a prune describe a smaller day, and
    the upsert cannot remove the rows of items that are gone.

    The gap read and the write share one transaction. Each batch opens with
    ``BEGIN IMMEDIATE``, so no other writer can delete normalized rows between
    a date's gap read and its upsert. A caller already inside a transaction
    keeps its own.

    Args:
        conn:              Open SQLite connection.
        realm_slug:        Realm to roll up.
        batch_days:        Number of dates per commit, at least 1.
        progress_callback: Optional ``fn(dates_done, total_dates)`` for progress.
        start:             First date, inclusive. Default: the oldest
                           normalized row.
        end:               Last date, inclusive. Default: the newest
                           normalized row.
        only_behind:       Leave level dates alone as well.

    Returns:
        A ``BackfillResult``. It is empty when a bound is missing and there
        are no normalized rows, or when a derived bound leaves no dates.

    Raises:
        ValueError: ``batch_days`` is below 1, a bound is malformed, or two
            explicit bounds are in the wrong order.
    """
    if batch_days < 1:
        raise ValueError(f"batch_days must be at least 1, got {batch_days}")

    first = _as_date(start, "start") if start is not None else None
    last = _as_date(end, "end") if end is not None else None
    if first is not None and last is not None and first > last:
        raise ValueError(f"start {first} is after end {last}")

    # With both bounds given, no range probe runs at all.
    if first is None or last is None:
        found = normalized_date_range(conn, realm_slug)
        if found is None:
            logger.warning("No normalized data found for realm=%s", realm_slug)
            return BackfillResult()
        first = first or found[0]
        last = last or found[1]
        if first > last:
            logger.warning(
                "No dates to roll up for realm=%s: %s is after %s",
                realm_slug, first, last,
            )
            return BackfillResult()

    dates = _dates(first, last)
    total_days = len(dates)

    logger.info(
        "Backfilling rollups for realm=%s: %s -> %s (%d days)",
        realm_slug, first, last, total_days,
    )

    total_arch = 0
    total_item = 0
    written: list[RollupGap] = []
    skipped: list[RollupGap] = []

    for offset in range(0, total_days, batch_days):
        batch = dates[offset:offset + batch_days]

        opened_here = not conn.in_transaction
        if opened_here:
            conn.execute("BEGIN IMMEDIATE")
        committed = False
        try:
            for d in batch:
                gap = _gap_for_date(conn, realm_slug, d)
                owed = gap.state is RollupGapState.BEHIND or (
                    gap.state is RollupGapState.LEVEL and not only_behind
                )
                if not owed:
                    skipped.append(gap)
                    continue
                # Archetype first, item last: rollup_gap reads the item rollup.
                params = (realm_slug, gap.obs_date, gap.obs_date)
                total_arch += conn.execute(_UPSERT_ARCHETYPE_SQL, params).rowcount
                total_item += conn.execute(_UPSERT_ITEM_SQL, params).rowcount
                written.append(gap)
            conn.commit()
            committed = True
        finally:
            if opened_here and not committed:
                conn.rollback()

        dates_done = offset + len(batch)
        if progress_callback:
            progress_callback(dates_done, total_days)

        logger.info(
            "  Backfill progress: %d/%d dates (arch=%d, item=%d)",
            dates_done, total_days, total_arch, total_item,
        )

    logger.info(
        "Backfill complete: %d archetype rows, %d item rows, "
        "%d dates written, %d skipped",
        total_arch, total_item, len(written), len(skipped),
    )
    return BackfillResult(
        archetype_rows=total_arch,
        item_rows=total_item,
        written=tuple(written),
        skipped=tuple(skipped),
    )
