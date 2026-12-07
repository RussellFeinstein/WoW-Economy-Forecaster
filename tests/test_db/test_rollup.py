"""Tests for wow_forecaster.db.rollup — pre-aggregated rollup tables."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from wow_forecaster.cli import app
from wow_forecaster.db import rollup
from wow_forecaster.db.migrations import run_migrations
from wow_forecaster.db.rollup import (
    backfill_rollups,
    upsert_archetype_rollup,
    upsert_item_rollup,
    upsert_rollups_for_date,
)
from wow_forecaster.db.schema import apply_schema

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def conn() -> sqlite3.Connection:
    """In-memory DB with full schema + migrations applied."""
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON;")
    apply_schema(c)
    run_migrations(c)
    return c


def _seed_observations(conn: sqlite3.Connection) -> None:
    """Sample normalized observations: two items, two dates, one outlier row."""
    # Seed archetype + item
    conn.execute("""
        INSERT INTO economic_archetypes (archetype_id, slug, display_name, category_tag)
        VALUES (1, 'consumable.flask', 'Flasks', 'consumable')
    """)
    conn.execute("""
        INSERT INTO item_categories (category_id, slug, display_name, archetype_tag)
        VALUES (1, 'flask', 'Flasks', 'consumable.flask')
    """)
    conn.execute("""
        INSERT INTO items (item_id, name, category_id, archetype_id, expansion_slug, quality)
        VALUES (100, 'Flask A', 1, 1, 'tww', 'epic')
    """)
    conn.execute("""
        INSERT INTO items (item_id, name, category_id, archetype_id, expansion_slug, quality)
        VALUES (200, 'Flask B', 1, 1, 'tww', 'epic')
    """)

    # Seed raw observations (needed for FK)
    for obs_id in range(1, 11):
        conn.execute("""
            INSERT INTO market_observations_raw
                (obs_id, item_id, realm_slug, observed_at, source)
            VALUES (?, ?, 'us', '2026-03-15 12:00:00', 'blizzard_api')
        """, (obs_id, 100 if obs_id <= 6 else 200))

    # Seed normalized observations — mix of prices including a zero
    # Day 1: 2026-03-15
    test_data = [
        # (obs_id, item_id, price, market_val, hist_val, qty, auctions)
        (1, 100, 500.0, 550.0, 480.0, 10, 3),
        (2, 100, 520.0, 560.0, 490.0, 15, 4),
        (3, 100, 0.0, None, None, 5, 1),       # zero-price row
        (4, 200, 300.0, 320.0, None, None, 2),  # no quantity
        (5, 200, 310.0, 330.0, 290.0, 20, 5),
    ]
    # Day 2: 2026-03-16
    test_data_day2 = [
        (6, 100, 510.0, 555.0, 485.0, 12, 3),
        (7, 200, 305.0, 325.0, 292.0, 18, 4),
        (8, 200, 315.0, 335.0, 295.0, 22, 6),
    ]

    for obs_id, item_id, price, mv, hv, qty, auc in test_data:
        conn.execute("""
            INSERT INTO market_observations_normalized
                (obs_id, item_id, archetype_id, realm_slug, observed_at,
                 price_gold, market_value_gold, historical_value_gold,
                 quantity_listed, num_auctions, is_outlier)
            VALUES (?, ?, 1, 'us', '2026-03-15 12:00:00', ?, ?, ?, ?, ?, 0)
        """, (obs_id, item_id, price, mv, hv, qty, auc))

    # Need more raw obs for day 2
    for i, (_obs_id, item_id, price, mv, hv, qty, auc) in enumerate(test_data_day2):
        raw_id = 10 + i + 1
        conn.execute("""
            INSERT INTO market_observations_raw
                (obs_id, item_id, realm_slug, observed_at, source)
            VALUES (?, ?, 'us', '2026-03-16 12:00:00', 'blizzard_api')
        """, (raw_id, item_id))
        conn.execute("""
            INSERT INTO market_observations_normalized
                (obs_id, item_id, archetype_id, realm_slug, observed_at,
                 price_gold, market_value_gold, historical_value_gold,
                 quantity_listed, num_auctions, is_outlier)
            VALUES (?, ?, 1, 'us', '2026-03-16 12:00:00', ?, ?, ?, ?, ?, 0)
        """, (raw_id, item_id, price, mv, hv, qty, auc))

    # Also add an outlier row (should be excluded)
    conn.execute("""
        INSERT INTO market_observations_raw
            (obs_id, item_id, realm_slug, observed_at, source)
        VALUES (99, 100, 'us', '2026-03-15 12:00:00', 'blizzard_api')
    """)
    conn.execute("""
        INSERT INTO market_observations_normalized
            (obs_id, item_id, archetype_id, realm_slug, observed_at,
             price_gold, market_value_gold, historical_value_gold,
             quantity_listed, num_auctions, is_outlier)
        VALUES (99, 100, 1, 'us', '2026-03-15 12:00:00', 9999.0, 9999.0, 9999.0, 999, 99, 1)
    """)

    conn.commit()


@pytest.fixture
def seeded_conn(conn: sqlite3.Connection) -> sqlite3.Connection:
    """DB with sample normalized observations for rollup testing."""
    _seed_observations(conn)
    return conn


# ── Basic upsert tests ───────────────────────────────────────────────────────


class TestUpsertArchetypeRollup:
    def test_upserts_rows(self, seeded_conn):
        n = upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        assert n >= 1

        row = seeded_conn.execute(
            "SELECT * FROM daily_rollup_archetype WHERE obs_date = '2026-03-15'"
        ).fetchone()
        assert row is not None
        assert row["archetype_id"] == 1
        assert row["realm_slug"] == "us"

    def test_obs_count_includes_all(self, seeded_conn):
        """obs_count counts ALL rows including zero-price."""
        upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT obs_count FROM daily_rollup_archetype WHERE obs_date = '2026-03-15'"
        ).fetchone()
        # Day 1: 5 non-outlier rows (3 for item 100, 2 for item 200)
        assert row["obs_count"] == 5

    def test_price_obs_count_excludes_zeros(self, seeded_conn):
        """price_obs_count counts only price_gold > 0 rows."""
        upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT price_obs_count FROM daily_rollup_archetype WHERE obs_date = '2026-03-15'"
        ).fetchone()
        # Day 1: 4 positive-price rows (item 100: 500, 520; item 200: 300, 310)
        assert row["price_obs_count"] == 4

    def test_price_mean_derivation(self, seeded_conn):
        """price_sum / price_obs_count should match AVG(CASE WHEN price > 0)."""
        upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT price_sum, price_obs_count FROM daily_rollup_archetype "
            "WHERE obs_date = '2026-03-15'"
        ).fetchone()
        expected_mean = (500.0 + 520.0 + 300.0 + 310.0) / 4
        actual_mean = row["price_sum"] / row["price_obs_count"]
        assert actual_mean == pytest.approx(expected_mean)

    def test_price_min_max_positive_only(self, seeded_conn):
        upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT price_min, price_max FROM daily_rollup_archetype "
            "WHERE obs_date = '2026-03-15'"
        ).fetchone()
        assert row["price_min"] == pytest.approx(300.0)
        assert row["price_max"] == pytest.approx(520.0)

    def test_outlier_excluded(self, seeded_conn):
        """The is_outlier=1 row (price 9999) should not appear."""
        upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT price_max FROM daily_rollup_archetype WHERE obs_date = '2026-03-15'"
        ).fetchone()
        assert row["price_max"] < 9999.0

    def test_market_value_sum_count(self, seeded_conn):
        upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT market_value_sum, market_value_count "
            "FROM daily_rollup_archetype WHERE obs_date = '2026-03-15'"
        ).fetchone()
        # market_value_gold: 550, 560, NULL, 320, 330 -> sum=1760, count=4
        assert row["market_value_sum"] == pytest.approx(1760.0)
        assert row["market_value_count"] == 4


class TestUpsertItemRollup:
    def test_upserts_rows(self, seeded_conn):
        n = upsert_item_rollup(seeded_conn, "us", "2026-03-15")
        assert n >= 2  # at least items 100 and 200

    def test_item_100_obs_count(self, seeded_conn):
        upsert_item_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT obs_count FROM daily_rollup_item "
            "WHERE item_id = 100 AND obs_date = '2026-03-15'"
        ).fetchone()
        # Item 100 day 1: obs_ids 1, 2, 3 (including zero-price)
        assert row["obs_count"] == 3

    def test_item_100_positive_only(self, seeded_conn):
        upsert_item_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT price_obs_count_pos, price_sum_pos FROM daily_rollup_item "
            "WHERE item_id = 100 AND obs_date = '2026-03-15'"
        ).fetchone()
        # Item 100 positive: 500, 520
        assert row["price_obs_count_pos"] == 2
        assert row["price_sum_pos"] == pytest.approx(1020.0)

    def test_qty_weighted_price(self, seeded_conn):
        """Verify qty_weighted_price_sum / qty_weight_sum matches manual calc."""
        upsert_item_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT qty_weighted_price_sum, qty_weight_sum FROM daily_rollup_item "
            "WHERE item_id = 100 AND obs_date = '2026-03-15'"
        ).fetchone()
        # Item 100 all rows: (500*10 + 520*15 + 0*5) / (10+15+5)
        expected_num = 500.0 * 10 + 520.0 * 15 + 0.0 * 5
        expected_den = 10 + 15 + 5
        assert row["qty_weighted_price_sum"] == pytest.approx(expected_num)
        assert row["qty_weight_sum"] == pytest.approx(expected_den)


# ── Idempotency ───────────────────────────────────────────────────────────────


class TestIdempotency:
    def test_archetype_upsert_idempotent(self, seeded_conn):
        upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        row1 = dict(seeded_conn.execute(
            "SELECT obs_count, price_sum FROM daily_rollup_archetype "
            "WHERE obs_date = '2026-03-15'"
        ).fetchone())

        upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        row2 = dict(seeded_conn.execute(
            "SELECT obs_count, price_sum FROM daily_rollup_archetype "
            "WHERE obs_date = '2026-03-15'"
        ).fetchone())

        assert row1["obs_count"] == row2["obs_count"]
        assert row1["price_sum"] == pytest.approx(row2["price_sum"])

    def test_item_upsert_idempotent(self, seeded_conn):
        upsert_item_rollup(seeded_conn, "us", "2026-03-15")
        row1 = dict(seeded_conn.execute(
            "SELECT obs_count, price_sum FROM daily_rollup_item "
            "WHERE item_id = 100 AND obs_date = '2026-03-15'"
        ).fetchone())

        upsert_item_rollup(seeded_conn, "us", "2026-03-15")
        row2 = dict(seeded_conn.execute(
            "SELECT obs_count, price_sum FROM daily_rollup_item "
            "WHERE item_id = 100 AND obs_date = '2026-03-15'"
        ).fetchone())

        assert row1["obs_count"] == row2["obs_count"]
        assert row1["price_sum"] == pytest.approx(row2["price_sum"])


# ── Variance derivation ──────────────────────────────────────────────────────


class TestVarianceDerivation:
    def test_single_day_variance(self, seeded_conn):
        """Verify E[X^2] - E[X]^2 gives correct population variance."""
        upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT price_sum_all, price_sum_sq_all, obs_count "
            "FROM daily_rollup_archetype WHERE obs_date = '2026-03-15'"
        ).fetchone()

        n = row["obs_count"]
        mean = row["price_sum_all"] / n
        variance = row["price_sum_sq_all"] / n - mean * mean

        # Compute expected from raw data
        prices = [500.0, 520.0, 0.0, 300.0, 310.0]
        expected_mean = sum(prices) / len(prices)
        expected_var = sum((p - expected_mean) ** 2 for p in prices) / len(prices)

        assert mean == pytest.approx(expected_mean)
        assert variance == pytest.approx(expected_var, rel=1e-6)

    def test_multi_day_variance(self, seeded_conn):
        """Verify variance recovery across multiple daily rollup rows."""
        upsert_archetype_rollup(seeded_conn, "us", "2026-03-15")
        upsert_archetype_rollup(seeded_conn, "us", "2026-03-16")

        rows = seeded_conn.execute(
            "SELECT SUM(price_sum_all) AS total_sum, "
            "       SUM(price_sum_sq_all) AS total_sq, "
            "       SUM(obs_count) AS total_n "
            "FROM daily_rollup_archetype WHERE realm_slug = 'us'"
        ).fetchone()

        total_n = rows["total_n"]
        total_mean = rows["total_sum"] / total_n
        total_var = rows["total_sq"] / total_n - total_mean * total_mean

        # Expected from all raw prices (both days)
        all_prices = [500.0, 520.0, 0.0, 300.0, 310.0, 510.0, 305.0, 315.0]
        exp_mean = sum(all_prices) / len(all_prices)
        exp_var = sum((p - exp_mean) ** 2 for p in all_prices) / len(all_prices)

        assert total_mean == pytest.approx(exp_mean)
        assert total_var == pytest.approx(exp_var, rel=1e-6)


# ── Combined upsert ──────────────────────────────────────────────────────────


class TestUpsertRollupsForDate:
    def test_updates_both_tables(self, seeded_conn):
        arch, item = upsert_rollups_for_date(seeded_conn, "us", "2026-03-15")
        assert arch >= 1
        assert item >= 2

    def test_accepts_date_object(self, seeded_conn):
        from datetime import date
        arch, item = upsert_rollups_for_date(seeded_conn, "us", date(2026, 3, 15))
        assert arch >= 1


# ── Backfill ──────────────────────────────────────────────────────────────────


class TestBackfillRollups:
    def test_backfills_all_dates(self, seeded_conn):
        result = backfill_rollups(seeded_conn, "us", batch_days=1)
        assert result.archetype_rows >= 2  # at least day 1 and day 2
        assert result.item_rows >= 4  # 2 items x 2 days

    def test_progress_callback(self, seeded_conn):
        progress = []
        backfill_rollups(
            seeded_conn, "us", batch_days=1,
            progress_callback=lambda done, total: progress.append((done, total)),
        )
        assert len(progress) > 0
        assert progress[-1][0] == progress[-1][1]  # final: done == total

    def test_empty_realm(self, conn):
        result = backfill_rollups(conn, "nonexistent")
        assert result.archetype_rows == 0
        assert result.item_rows == 0

    def test_idempotent(self, seeded_conn):
        backfill_rollups(seeded_conn, "us")
        backfill_rollups(seeded_conn, "us")
        # Counts should be the same (upsert overwrites, doesn't duplicate)
        n = seeded_conn.execute("SELECT COUNT(*) FROM daily_rollup_archetype").fetchone()[0]
        assert n == 2  # 2 dates, 1 archetype each


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_no_data_for_date(self, seeded_conn):
        """Upsert for a date with no observations returns 0."""
        n = upsert_archetype_rollup(seeded_conn, "us", "2025-01-01")
        assert n == 0

    def test_wrong_realm(self, seeded_conn):
        n = upsert_archetype_rollup(seeded_conn, "eu", "2026-03-15")
        assert n == 0

    def test_item_with_no_quantity(self, seeded_conn):
        """Item 200 day 1 has one row with NULL quantity_listed."""
        upsert_item_rollup(seeded_conn, "us", "2026-03-15")
        row = seeded_conn.execute(
            "SELECT qty_weight_sum FROM daily_rollup_item "
            "WHERE item_id = 200 AND obs_date = '2026-03-15'"
        ).fetchone()
        # Item 200: (300*1 + 310*20) — NULL quantity -> COALESCE to 1
        assert row["qty_weight_sum"] == pytest.approx(1 + 20)


# ── Issue #65: half-open range predicates ─────────────────────────────────────

_RANGE_PREDICATE = (
    "AND mon.observed_at >= ?\n"
    "  AND mon.observed_at <  DATE(?, '+1 day')"
)
_LEGACY_PREDICATE = "AND DATE(mon.observed_at) = ?"


def _legacy_sql(sql: str) -> str:
    """Rebuild the pre-#65 DATE()-equality form of a rollup UPSERT statement."""
    legacy = sql.replace(_RANGE_PREDICATE, _LEGACY_PREDICATE)
    assert legacy != sql, "range predicate not found; keep _RANGE_PREDICATE in sync"
    return legacy


def _plan(conn: sqlite3.Connection, sql: str, params: tuple) -> str:
    rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
    return " | ".join(str(row[-1]) for row in rows)


def _rollup_rows(conn: sqlite3.Connection, table: str, key_cols: str) -> list[tuple]:
    cols = [
        r["name"]
        for r in conn.execute(f"PRAGMA table_info({table})")
        if r["name"] != "updated_at"
    ]
    sql = f"SELECT {', '.join(cols)} FROM {table} ORDER BY {key_cols}"
    return [tuple(row) for row in conn.execute(sql).fetchall()]


class TestQueryPlans:
    """Both UPSERTs must seek idx_obs_norm_realm_outlier_time on observed_at.

    The index name alone is not enough to pin #65: the legacy DATE() = ? form
    also touches the index for the realm/outlier equality prefix. The rewrite
    is proven by observed_at appearing in the seek terms. Only substrings are
    asserted; full plan wording varies across SQLite versions (pattern from
    tests/test_db/test_migration_0009.py).
    """

    PARAMS = ("us", "2026-03-15", "2026-03-15")

    def test_archetype_upsert_seeks_observed_at(self, seeded_conn):
        plan = _plan(seeded_conn, rollup._UPSERT_ARCHETYPE_SQL, self.PARAMS)
        assert "idx_obs_norm_realm_outlier_time" in plan
        assert "observed_at>" in plan

    def test_item_upsert_seeks_observed_at(self, seeded_conn):
        plan = _plan(seeded_conn, rollup._UPSERT_ITEM_SQL, self.PARAMS)
        assert "idx_obs_norm_realm_outlier_time" in plan
        assert "observed_at>" in plan

    def test_legacy_form_could_not_seek_observed_at(self, seeded_conn):
        """Documents why #65 exists: DATE(col) = ? blocks the observed_at seek."""
        plan = _plan(
            seeded_conn, _legacy_sql(rollup._UPSERT_ITEM_SQL), ("us", "2026-03-15")
        )
        assert "observed_at>" not in plan


@pytest.fixture
def edge_conn(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Observations with edge timestamps in every format production has stored.

    Target date 2026-03-15 rows: UTC midnight (T + offset), last second of the
    day (space form), fractional-second production form, plain midday form.
    Neighbor rows on 03-14 and 03-16 must stay outside the 03-15 group.
    """
    conn.execute("""
        INSERT INTO economic_archetypes (archetype_id, slug, display_name, category_tag)
        VALUES (1, 'consumable.flask', 'Flasks', 'consumable')
    """)
    conn.execute("""
        INSERT INTO item_categories (category_id, slug, display_name, archetype_tag)
        VALUES (1, 'flask', 'Flasks', 'consumable.flask')
    """)
    conn.execute("""
        INSERT INTO items (item_id, name, category_id, archetype_id, expansion_slug, quality)
        VALUES (100, 'Flask A', 1, 1, 'tww', 'epic')
    """)

    rows = [
        (1, "2026-03-15T00:00:00+00:00", 500.0),
        (2, "2026-03-15 23:59:59", 520.0),
        (3, "2026-03-15T18:30:12.123456+00:00", 540.0),
        (4, "2026-03-15 12:00:00", 560.0),
        (5, "2026-03-14 23:59:59", 111.0),
        (6, "2026-03-16T00:00:00+00:00", 222.0),
    ]
    for obs_id, observed_at, price in rows:
        conn.execute("""
            INSERT INTO market_observations_raw
                (obs_id, item_id, realm_slug, observed_at, source)
            VALUES (?, 100, 'us', ?, 'blizzard_api')
        """, (obs_id, observed_at))
        conn.execute("""
            INSERT INTO market_observations_normalized
                (obs_id, item_id, archetype_id, realm_slug, observed_at,
                 price_gold, quantity_listed, num_auctions, is_outlier)
            VALUES (?, 100, 1, 'us', ?, ?, 10, 2, 0)
        """, (obs_id, observed_at, price))
    conn.commit()
    return conn


class TestHalfOpenRangeEquivalence:
    """The range rewrite must produce byte-identical rollup rows to DATE() = ?."""

    def _snapshot_for(self, conn, sql, params, table, key_cols):
        conn.execute(f"DELETE FROM {table}")
        conn.execute(sql, params)
        conn.commit()
        return _rollup_rows(conn, table, key_cols)

    @pytest.mark.parametrize("obs_date", ["2026-03-15", "2026-03-14", "2026-03-16"])
    def test_archetype_rows_identical(self, edge_conn, obs_date):
        legacy = self._snapshot_for(
            edge_conn, _legacy_sql(rollup._UPSERT_ARCHETYPE_SQL),
            ("us", obs_date), "daily_rollup_archetype", "archetype_id, obs_date",
        )
        ranged = self._snapshot_for(
            edge_conn, rollup._UPSERT_ARCHETYPE_SQL,
            ("us", obs_date, obs_date), "daily_rollup_archetype", "archetype_id, obs_date",
        )
        assert ranged == legacy
        assert ranged, f"expected rollup rows for {obs_date}"

    @pytest.mark.parametrize("obs_date", ["2026-03-15", "2026-03-14", "2026-03-16"])
    def test_item_rows_identical(self, edge_conn, obs_date):
        legacy = self._snapshot_for(
            edge_conn, _legacy_sql(rollup._UPSERT_ITEM_SQL),
            ("us", obs_date), "daily_rollup_item", "item_id, obs_date",
        )
        ranged = self._snapshot_for(
            edge_conn, rollup._UPSERT_ITEM_SQL,
            ("us", obs_date, obs_date), "daily_rollup_item", "item_id, obs_date",
        )
        assert ranged == legacy
        assert ranged, f"expected rollup rows for {obs_date}"

    def test_target_date_groups_only_its_own_rows(self, edge_conn):
        upsert_archetype_rollup(edge_conn, "us", "2026-03-15")
        row = edge_conn.execute(
            "SELECT obs_count, price_sum FROM daily_rollup_archetype "
            "WHERE obs_date = '2026-03-15'"
        ).fetchone()
        assert row["obs_count"] == 4
        assert row["price_sum"] == pytest.approx(500.0 + 520.0 + 540.0 + 560.0)


# ── Issue #177: gap check, date bounds, guarded backfill ──────────────────────

_GAP_RANGE_PREDICATE = (
    "AND observed_at >= ?\n"
    "  AND observed_at <  DATE(?, '+1 day')"
)
_GAP_DATE_PREDICATE = "AND DATE(observed_at) = ?"

_ROLLUP_TABLES = ("daily_rollup_archetype", "daily_rollup_item")
_SENTINEL = "2000-01-01T00:00:00Z"


def _open(path: Path) -> sqlite3.Connection:
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON;")
    return c


@pytest.fixture
def empty_db(tmp_path: Path) -> Path:
    """A file database with the full schema and no observations."""
    path = tmp_path / "rollup.db"
    c = _open(path)
    apply_schema(c)
    run_migrations(c)
    c.commit()
    c.close()
    return path


@pytest.fixture
def seeded_db(empty_db: Path) -> Path:
    """The seeded_conn observations in a file, committed and closed."""
    c = _open(empty_db)
    _seed_observations(c)
    c.close()
    return empty_db


def _total(conn: sqlite3.Connection, table: str, obs_date: str) -> int:
    return conn.execute(
        f"SELECT COALESCE(SUM(obs_count), 0) FROM {table} "
        "WHERE realm_slug = 'us' AND obs_date = ?",
        (obs_date,),
    ).fetchone()[0]


def _rollup_dates(conn: sqlite3.Connection, table: str) -> list[str]:
    sql = f"SELECT DISTINCT obs_date FROM {table} ORDER BY obs_date"
    return [row[0] for row in conn.execute(sql)]


def _delete_normalized(conn: sqlite3.Connection, *obs_ids: int) -> None:
    conn.executemany(
        "DELETE FROM market_observations_normalized WHERE obs_id = ?",
        [(obs_id,) for obs_id in obs_ids],
    )
    conn.commit()


def _stamp_rollups(conn: sqlite3.Connection, obs_date: str) -> None:
    """Give a date's rollup rows an old updated_at, so a rewrite shows."""
    for table in _ROLLUP_TABLES:
        conn.execute(
            f"UPDATE {table} SET updated_at = ? WHERE obs_date = ?",
            (_SENTINEL, obs_date),
        )
    conn.commit()


def _stamps(conn: sqlite3.Connection, obs_date: str) -> set[str]:
    found: set[str] = set()
    for table in _ROLLUP_TABLES:
        rows = conn.execute(
            f"SELECT updated_at FROM {table} WHERE obs_date = ?", (obs_date,)
        )
        found |= {row[0] for row in rows}
    assert found, f"no rollup rows for {obs_date}"
    return found


def _all_rollup_rows(conn: sqlite3.Connection) -> dict[str, list[tuple]]:
    """Every column of both rollup tables, updated_at included."""
    return {
        table: [
            tuple(row)
            for row in conn.execute(f"SELECT * FROM {table} ORDER BY obs_date, 1")
        ]
        for table in _ROLLUP_TABLES
    }


def _traced(conn: sqlite3.Connection, fn) -> list[str]:
    """Run fn and return every statement the connection executed."""
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        fn()
    finally:
        conn.set_trace_callback(None)
    return statements


def _rollup_writes(statements: list[str]) -> list[str]:
    writes = []
    for sql in statements:
        if "INSERT INTO daily_rollup_archetype" in sql:
            writes.append("archetype")
        elif "INSERT INTO daily_rollup_item" in sql:
            writes.append("item")
    return writes


def _states(gaps) -> list[tuple[str, str]]:
    return [(gap.obs_date, gap.state.value) for gap in gaps]


class TestRollupGap:
    """rollup_gap() reads one of four states per date."""

    def _gap(self, conn, obs_date):
        gaps = rollup.rollup_gap(conn, "us", obs_date, obs_date)
        assert [gap.obs_date for gap in gaps] == [obs_date]
        return gaps[0]

    def test_state_values_are_the_printed_words(self):
        assert [state.value for state in rollup.RollupGapState] == [
            "level", "behind", "would shrink", "no source rows",
        ]

    def test_behind_when_no_rollup_exists(self, seeded_conn):
        gap = self._gap(seeded_conn, "2026-03-15")
        assert (gap.normalized_rows, gap.rollup_rows) == (5, 0)
        assert gap.state is rollup.RollupGapState.BEHIND

    def test_level_after_the_upsert(self, seeded_conn):
        upsert_rollups_for_date(seeded_conn, "us", "2026-03-15")
        gap = self._gap(seeded_conn, "2026-03-15")
        assert (gap.normalized_rows, gap.rollup_rows) == (5, 5)
        assert gap.state is rollup.RollupGapState.LEVEL

    def test_behind_when_rows_arrive_after_the_rollup(self, seeded_conn):
        upsert_rollups_for_date(seeded_conn, "us", "2026-03-15")
        # Raw row 6 is on 03-15 and has had no normalized child until now.
        seeded_conn.execute("""
            INSERT INTO market_observations_normalized
                (obs_id, item_id, archetype_id, realm_slug, observed_at,
                 price_gold, quantity_listed, num_auctions, is_outlier)
            VALUES (6, 100, 1, 'us', '2026-03-15 13:00:00', 505.0, 8, 2, 0)
        """)
        seeded_conn.commit()
        gap = self._gap(seeded_conn, "2026-03-15")
        assert (gap.normalized_rows, gap.rollup_rows) == (6, 5)
        assert gap.state is rollup.RollupGapState.BEHIND

    def test_would_shrink_when_rows_are_pruned(self, seeded_conn):
        upsert_rollups_for_date(seeded_conn, "us", "2026-03-15")
        _delete_normalized(seeded_conn, 1, 4)
        gap = self._gap(seeded_conn, "2026-03-15")
        assert (gap.normalized_rows, gap.rollup_rows) == (3, 5)
        assert gap.state is rollup.RollupGapState.WOULD_SHRINK

    def test_no_source_rows_even_when_a_rollup_exists(self, seeded_conn):
        """A pruned date is not level. The outlier row left behind does not count."""
        upsert_rollups_for_date(seeded_conn, "us", "2026-03-15")
        _delete_normalized(seeded_conn, 1, 2, 3, 4, 5)
        gap = self._gap(seeded_conn, "2026-03-15")
        assert (gap.normalized_rows, gap.rollup_rows) == (0, 5)
        assert gap.state is rollup.RollupGapState.NO_SOURCE_ROWS

    def test_no_source_rows_when_nothing_exists(self, seeded_conn):
        gap = self._gap(seeded_conn, "2026-03-20")
        assert (gap.normalized_rows, gap.rollup_rows) == (0, 0)
        assert gap.state is rollup.RollupGapState.NO_SOURCE_ROWS

    def test_one_entry_per_date_in_order(self, seeded_conn):
        gaps = rollup.rollup_gap(seeded_conn, "us", "2026-03-14", "2026-03-17")
        assert [gap.obs_date for gap in gaps] == [
            "2026-03-14", "2026-03-15", "2026-03-16", "2026-03-17",
        ]
        assert [gap.normalized_rows for gap in gaps] == [0, 5, 3, 0]

    def test_edge_timestamps_count_on_the_date_the_upsert_puts_them(self, edge_conn):
        days = ("2026-03-14", "2026-03-15", "2026-03-16")
        before = rollup.rollup_gap(edge_conn, "us", days[0], days[-1])
        assert [gap.normalized_rows for gap in before] == [1, 4, 1]
        for day in days:
            upsert_rollups_for_date(edge_conn, "us", day)
        after = rollup.rollup_gap(edge_conn, "us", days[0], days[-1])
        assert _states(after) == [(day, "level") for day in days]

    def test_datetime_bound_reads_as_the_date_it_falls_on(self, seeded_conn):
        """str(datetime) is not an obs_date, so a datetime bound must be coerced."""
        upsert_rollups_for_date(seeded_conn, "us", "2026-03-15")
        from_datetimes = rollup.rollup_gap(
            seeded_conn, "us",
            datetime(2026, 3, 15, 13, 45), datetime(2026, 3, 15, 23, 0),
        )
        from_dates = rollup.rollup_gap(
            seeded_conn, "us", date(2026, 3, 15), date(2026, 3, 15)
        )
        assert from_datetimes == from_dates
        assert _states(from_datetimes) == [("2026-03-15", "level")]

    def test_reversed_bounds_raise(self, conn):
        with pytest.raises(ValueError, match="after"):
            rollup.rollup_gap(conn, "us", "2026-03-16", "2026-03-15")

    def test_malformed_string_bound_raises(self, conn):
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            rollup.rollup_gap(conn, "us", "20260315", "2026-03-16")


class TestGapMatchesItemUpsert:
    def test_count_equals_what_the_item_upsert_writes(self, seeded_conn):
        """Outliers are in neither count, and an unmapped item is in both."""
        seeded_conn.execute("""
            INSERT INTO items
                (item_id, name, category_id, archetype_id, expansion_slug, quality)
            VALUES (300, 'Unmapped', 1, NULL, 'tww', 'common')
        """)
        for obs_id in (21, 22):
            seeded_conn.execute("""
                INSERT INTO market_observations_raw
                    (obs_id, item_id, realm_slug, observed_at, source)
                VALUES (?, 300, 'us', '2026-03-15 12:00:00', 'blizzard_api')
            """, (obs_id,))
            seeded_conn.execute("""
                INSERT INTO market_observations_normalized
                    (obs_id, item_id, archetype_id, realm_slug, observed_at,
                     price_gold, quantity_listed, num_auctions, is_outlier)
                VALUES (?, 300, NULL, 'us', '2026-03-15 12:00:00', 40.0, 3, 1, 0)
            """, (obs_id,))
        seeded_conn.commit()

        upsert_rollups_for_date(seeded_conn, "us", "2026-03-15")
        gap = rollup.rollup_gap(seeded_conn, "us", "2026-03-15", "2026-03-15")[0]

        assert gap.normalized_rows == 7
        assert gap.normalized_rows == _total(seeded_conn, "daily_rollup_item", "2026-03-15")
        assert gap.state is rollup.RollupGapState.LEVEL
        # The archetype rollup drops the unmapped item, so it cannot be the reference.
        assert _total(seeded_conn, "daily_rollup_archetype", "2026-03-15") == 5
        # The outlier row is in the table and in neither count.
        every_row = seeded_conn.execute(
            "SELECT COUNT(*) FROM market_observations_normalized "
            "WHERE observed_at >= '2026-03-15' AND observed_at < '2026-03-16'"
        ).fetchone()[0]
        assert every_row == 8


class TestGapQueryPlans:
    """The gap count must seek observed_at at both ends of the date.

    The DATE()-wrapped control reads the same covering index by its
    realm/outlier prefix, so neither the index name nor COVERING tells the
    two apart (the trap the #65 pin met). The seek terms do.
    """

    def test_gap_count_seeks_both_ends_of_the_date(self, seeded_conn):
        plan = _plan(
            seeded_conn, rollup._GAP_NORMALIZED_SQL, ("us", "2026-03-15", "2026-03-15")
        )
        assert "SEARCH market_observations_normalized" in plan
        assert "observed_at>?" in plan
        assert "observed_at<?" in plan

    def test_date_wrapped_control_seeks_neither_end(self, seeded_conn):
        control = rollup._GAP_NORMALIZED_SQL.replace(
            _GAP_RANGE_PREDICATE, _GAP_DATE_PREDICATE
        )
        assert control != rollup._GAP_NORMALIZED_SQL, (
            "range predicate not found; keep _GAP_RANGE_PREDICATE in sync"
        )
        plan = _plan(seeded_conn, control, ("us", "2026-03-15"))
        assert "idx_obs_norm_realm_outlier_time" in plan
        assert "observed_at>?" not in plan
        assert "observed_at<?" not in plan

    def test_range_probes_are_single_seeks(self, seeded_conn):
        for sql in (rollup._RANGE_MIN_SQL, rollup._RANGE_MAX_SQL):
            plan = _plan(seeded_conn, sql, ("us",))
            assert "SEARCH market_observations_normalized" in plan
            assert "idx_obs_norm_realm_outlier_time" in plan
            assert "realm_slug=? AND is_outlier=?" in plan


class TestBackfillBounds:
    def test_bounded_call_writes_only_the_named_date(self, seeded_conn):
        result = rollup.backfill_rollups(
            seeded_conn, "us", start="2026-03-16", end="2026-03-16"
        )
        assert _states(result.written) == [("2026-03-16", "behind")]
        assert result.skipped == ()
        for table in _ROLLUP_TABLES:
            assert _rollup_dates(seeded_conn, table) == ["2026-03-16"]

    def test_datetime_bounds_write_the_date_they_fall_on(self, seeded_conn):
        result = rollup.backfill_rollups(
            seeded_conn, "us",
            start=datetime(2026, 3, 16, 5, 30), end=datetime(2026, 3, 16, 22, 0),
        )
        assert [gap.obs_date for gap in result.written] == ["2026-03-16"]
        assert _total(seeded_conn, "daily_rollup_item", "2026-03-16") == 3

    def test_one_explicit_bound_derives_the_other(self, seeded_conn):
        late = rollup.backfill_rollups(seeded_conn, "us", start="2026-03-16")
        assert [gap.obs_date for gap in late.written] == ["2026-03-16"]
        early = rollup.backfill_rollups(seeded_conn, "us", end="2026-03-15")
        assert [gap.obs_date for gap in early.written] == ["2026-03-15"]

    def test_derived_range_that_misses_the_data_is_empty(self, seeded_conn):
        past_the_end = rollup.backfill_rollups(seeded_conn, "us", start="2026-04-01")
        before_the_start = rollup.backfill_rollups(seeded_conn, "us", end="2026-03-01")
        for result in (past_the_end, before_the_start):
            assert (result.written, result.skipped) == ((), ())
            assert (result.archetype_rows, result.item_rows) == (0, 0)
        assert _rollup_dates(seeded_conn, "daily_rollup_item") == []

    def test_reversed_explicit_bounds_raise(self, seeded_conn):
        with pytest.raises(ValueError, match="after"):
            rollup.backfill_rollups(
                seeded_conn, "us", start="2026-03-16", end="2026-03-15"
            )

    def test_bounded_call_runs_no_range_probe(self, seeded_conn):
        statements = _traced(
            seeded_conn,
            lambda: rollup.backfill_rollups(
                seeded_conn, "us", start="2026-03-15", end="2026-03-16"
            ),
        )
        assert _rollup_writes(statements), "nothing was written, so the trace proves nothing"
        probes = [
            sql for sql in statements
            if "MIN(observed_at)" in sql or "MAX(observed_at)" in sql
        ]
        assert probes == []

    def test_unbounded_call_probes_each_end_in_its_own_statement(self, seeded_conn):
        """One aggregate per statement is what makes each probe a single seek."""
        statements = _traced(
            seeded_conn, lambda: backfill_rollups(seeded_conn, "us")
        )
        mins = [sql for sql in statements if "MIN(observed_at)" in sql]
        maxes = [sql for sql in statements if "MAX(observed_at)" in sql]
        assert (len(mins), len(maxes)) == (1, 1)
        assert mins[0] != maxes[0]


class TestBackfillNeverShrinks:
    """Never write a rollup that lowers a date's count."""

    def _prune_part_of_the_first_day(self, conn):
        """Roll both dates up, then leave 03-15 with two rows of item 100."""
        backfill_rollups(conn, "us")
        _delete_normalized(conn, 1, 4, 5)

    def test_full_day_rollup_survives_a_partial_prune(self, seeded_conn):
        self._prune_part_of_the_first_day(seeded_conn)

        result = backfill_rollups(seeded_conn, "us")

        # Survival first: item 200 lost every row and item 100 one of three.
        assert _total(seeded_conn, "daily_rollup_item", "2026-03-15") == 5
        assert _total(seeded_conn, "daily_rollup_archetype", "2026-03-15") == 5
        assert _states(result.skipped) == [("2026-03-15", "would shrink")]
        assert _states(result.written) == [("2026-03-16", "level")]

    def test_date_with_no_source_rows_is_skipped(self, seeded_conn):
        backfill_rollups(seeded_conn, "us")
        _delete_normalized(seeded_conn, 1, 2, 3, 4, 5)

        result = rollup.backfill_rollups(
            seeded_conn, "us", start="2026-03-15", end="2026-03-16"
        )

        assert _total(seeded_conn, "daily_rollup_item", "2026-03-15") == 5
        assert _states(result.skipped) == [("2026-03-15", "no source rows")]
        assert _states(result.written) == [("2026-03-16", "level")]

    def test_progress_reaches_the_total_when_a_date_is_skipped(self, seeded_conn):
        self._prune_part_of_the_first_day(seeded_conn)
        progress = []

        result = backfill_rollups(
            seeded_conn, "us", batch_days=1,
            progress_callback=lambda done, total: progress.append((done, total)),
        )

        assert progress == [(1, 2), (2, 2)]
        assert len(result.skipped) == 1


class TestBackfillOnlyBehind:
    def _one_level_one_behind(self, conn):
        """03-15 rolled up and stamped old; 03-16 left with no rollup."""
        upsert_rollups_for_date(conn, "us", "2026-03-15")
        _stamp_rollups(conn, "2026-03-15")

    def test_only_behind_leaves_a_level_date_alone(self, seeded_conn):
        self._one_level_one_behind(seeded_conn)

        result = rollup.backfill_rollups(seeded_conn, "us", only_behind=True)

        assert _stamps(seeded_conn, "2026-03-15") == {_SENTINEL}
        assert _states(result.skipped) == [("2026-03-15", "level")]
        assert _states(result.written) == [("2026-03-16", "behind")]
        assert _total(seeded_conn, "daily_rollup_item", "2026-03-16") == 3

    def test_default_still_rewrites_a_level_date(self, seeded_conn):
        self._one_level_one_behind(seeded_conn)

        result = backfill_rollups(seeded_conn, "us")

        assert _SENTINEL not in _stamps(seeded_conn, "2026-03-15")
        assert _states(result.written) == [
            ("2026-03-15", "level"), ("2026-03-16", "behind"),
        ]
        assert result.skipped == ()


class TestBackfillArguments:
    def test_batch_days_below_one_raises(self, conn):
        """On an empty database, because a zero batch used to loop forever on data."""
        with pytest.raises(ValueError, match="batch_days"):
            backfill_rollups(conn, "us", batch_days=0)

    def test_empty_realm_returns_an_empty_result(self, conn):
        result = backfill_rollups(conn, "nonexistent")
        assert (result.archetype_rows, result.item_rows) == (0, 0)
        assert (result.written, result.skipped) == ((), ())


class TestItemUpsertIsLast:
    """The gap is read against the item rollup alone.

    That is sound only while the item upsert is the last write for a date:
    a date whose item rollup is level then has an archetype rollup written
    from the same rows.
    """

    def test_upsert_rollups_for_date_writes_the_item_rollup_last(self, seeded_conn):
        statements = _traced(
            seeded_conn,
            lambda: upsert_rollups_for_date(seeded_conn, "us", "2026-03-15"),
        )
        assert _rollup_writes(statements) == ["archetype", "item"]

    def test_backfill_writes_the_item_rollup_last_for_each_date(self, seeded_conn):
        statements = _traced(
            seeded_conn, lambda: backfill_rollups(seeded_conn, "us")
        )
        assert _rollup_writes(statements) == ["archetype", "item"] * 2


class TestBackfillTransaction:
    def test_no_writer_gets_between_the_gap_read_and_the_upsert(self, seeded_db):
        """A prune landing after the gap read would lower the count unseen.

        The second connection tries to delete a normalized row as each
        archetype upsert starts, which is after that date's gap read. With
        batch_days=1 every date opens its own transaction, so each attempt
        meets the lock the gap read was taken under, or meets none.
        """
        conn = _open(seeded_db)
        conn.execute("PRAGMA journal_mode = WAL;")
        other = sqlite3.connect(seeded_db, timeout=0)
        attempts: list[str] = []

        def on_statement(sql: str) -> None:
            if "INSERT INTO daily_rollup_archetype" not in sql:
                return
            try:
                other.execute(
                    "DELETE FROM market_observations_normalized WHERE obs_id = 1"
                )
                other.commit()
                attempts.append("deleted")
            except sqlite3.OperationalError as exc:
                other.rollback()
                attempts.append(str(exc))

        assert not conn.in_transaction
        conn.set_trace_callback(on_statement)
        try:
            backfill_rollups(conn, "us", batch_days=1)
        finally:
            conn.set_trace_callback(None)
            other.close()
            conn.close()

        assert len(attempts) == 2, attempts
        assert all("locked" in attempt for attempt in attempts), attempts

    def test_runs_inside_a_transaction_the_caller_already_holds(self, seeded_conn):
        """BEGIN inside a transaction raises, so the caller's own is kept."""
        seeded_conn.execute("UPDATE items SET notes = 'pending' WHERE item_id = 100")
        assert seeded_conn.in_transaction

        result = backfill_rollups(seeded_conn, "us")

        assert [gap.obs_date for gap in result.written] == ["2026-03-15", "2026-03-16"]
        assert not seeded_conn.in_transaction
        notes = seeded_conn.execute(
            "SELECT notes FROM items WHERE item_id = 100"
        ).fetchone()[0]
        assert notes == "pending"

    def test_failed_batch_is_rolled_back_and_frees_the_lock(self, seeded_db, monkeypatch):
        """A raising upsert must not leave a batch half written or the lock held.

        The item statement is swapped for one that cannot prepare, so the
        batch fails after its archetype upsert has already run. A caller that
        keeps its connection open would otherwise hold the write lock, with
        the archetype rows pending, until it closed.
        """
        monkeypatch.setattr(
            rollup, "_UPSERT_ITEM_SQL", "INSERT INTO no_such_table VALUES (?, ?, ?)"
        )
        conn = _open(seeded_db)
        conn.execute("PRAGMA journal_mode = WAL;")
        other = sqlite3.connect(seeded_db, timeout=0)
        try:
            with pytest.raises(sqlite3.OperationalError, match="no_such_table"):
                backfill_rollups(conn, "us")

            assert not conn.in_transaction
            assert _rollup_dates(conn, "daily_rollup_archetype") == []
            # The write lock is free again: another connection writes at once.
            other.execute("UPDATE items SET notes = 'after' WHERE item_id = 100")
            other.commit()
        finally:
            other.close()
            conn.close()

    def test_failed_batch_leaves_a_callers_transaction_to_the_caller(
        self, seeded_conn, monkeypatch
    ):
        """A rollback here would throw away what the caller wrote before the call."""
        monkeypatch.setattr(
            rollup, "_UPSERT_ITEM_SQL", "INSERT INTO no_such_table VALUES (?, ?, ?)"
        )
        seeded_conn.execute("UPDATE items SET notes = 'pending' WHERE item_id = 100")

        with pytest.raises(sqlite3.OperationalError, match="no_such_table"):
            backfill_rollups(seeded_conn, "us")

        assert seeded_conn.in_transaction
        notes = seeded_conn.execute(
            "SELECT notes FROM items WHERE item_id = 100"
        ).fetchone()[0]
        assert notes == "pending"


def _invoke(db: Path, *args: str):
    return CliRunner().invoke(
        app, ["backfill-rollups", "--db-path", str(db), "--realm", "us", *args]
    )


def _table_line(output: str, obs_date: str) -> str:
    """The one table row for a date. Table rows start with the date."""
    lines = [line for line in output.splitlines() if line.strip().startswith(obs_date)]
    assert len(lines) == 1, f"expected one table row for {obs_date}:\n{output}"
    return lines[0]


def _item_rollup_dates(db: Path) -> list[str]:
    c = _open(db)
    try:
        return _rollup_dates(c, "daily_rollup_item")
    finally:
        c.close()


class TestBackfillRollupsCli:
    def test_zero_batch_days_is_rejected(self, empty_db):
        result = _invoke(empty_db, "--batch-days", "0")
        assert result.exit_code == 1, result.output
        assert "--batch-days must be at least 1" in result.output

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            (("--from-date", "2026-13-01"), "--from-date must be YYYY-MM-DD"),
            (("--to-date", "20260316"), "--to-date must be YYYY-MM-DD"),
            (
                ("--from-date", "2026-03-16", "--to-date", "2026-03-15"),
                "--from-date must not be after --to-date",
            ),
        ],
    )
    def test_bad_dates_are_rejected(self, seeded_db, args, message):
        result = _invoke(seeded_db, *args)
        assert result.exit_code == 1, result.output
        assert message in result.output
        assert _item_rollup_dates(seeded_db) == []

    def test_bounded_run_writes_exactly_the_named_date(self, seeded_db):
        result = _invoke(seeded_db, "--from-date", "2026-03-16", "--to-date", "2026-03-16")
        assert result.exit_code == 0, result.output
        assert "written" in _table_line(result.output, "2026-03-16")
        assert _item_rollup_dates(seeded_db) == ["2026-03-16"]

    def test_dry_run_prints_the_gap_table_and_writes_nothing(self, seeded_db):
        result = _invoke(seeded_db, "--dry-run")
        assert result.exit_code == 0, result.output
        # Checked before the output, so a dry run that writes fails on the write
        # and not on what it printed. Both dates are behind, so a run that wrote
        # would have left rows here.
        assert _item_rollup_dates(seeded_db) == []
        assert "behind" in _table_line(result.output, "2026-03-15")
        assert "behind" in _table_line(result.output, "2026-03-16")
        assert "Source rows: 8" in result.output
        assert "[DRY RUN] No data written." in result.output

    def test_bounded_dry_run_prints_the_table_on_an_empty_database(self, empty_db):
        result = _invoke(
            empty_db, "--dry-run", "--from-date", "2026-11-01", "--to-date", "2026-11-03"
        )
        assert result.exit_code == 0, result.output
        for day in ("2026-11-01", "2026-11-02", "2026-11-03"):
            assert "no source rows" in _table_line(result.output, day)
        assert _item_rollup_dates(empty_db) == []

    def test_bounded_dry_run_leaves_the_rollups_of_pruned_dates_alone(self, seeded_db):
        c = _open(seeded_db)
        backfill_rollups(c, "us")
        _stamp_rollups(c, "2026-03-15")
        _stamp_rollups(c, "2026-03-16")
        c.execute("DELETE FROM market_observations_normalized")
        c.commit()
        before = _all_rollup_rows(c)
        c.close()
        assert all(before.values()), "the fixture left a rollup table empty"

        result = _invoke(
            seeded_db, "--dry-run", "--from-date", "2026-03-15", "--to-date", "2026-03-16"
        )

        assert result.exit_code == 0, result.output
        for day in ("2026-03-15", "2026-03-16"):
            assert "no source rows" in _table_line(result.output, day)
        c = _open(seeded_db)
        try:
            assert _all_rollup_rows(c) == before
        finally:
            c.close()

    def test_bounded_run_never_probes_the_range(self, seeded_db, monkeypatch):
        def _probe_ran(*args, **kwargs):
            raise RuntimeError("the range probe ran")

        monkeypatch.setattr(rollup, "normalized_date_range", _probe_ran, raising=False)

        # Positive control: an unbounded run needs the probe, so the patch bites.
        unbounded = _invoke(seeded_db, "--dry-run")
        assert isinstance(unbounded.exception, RuntimeError), unbounded.output

        bounds = ("--from-date", "2026-03-15", "--to-date", "2026-03-16")
        dry = _invoke(seeded_db, "--dry-run", *bounds)
        assert dry.exit_code == 0, dry.output
        assert "behind" in _table_line(dry.output, "2026-03-15")
        real = _invoke(seeded_db, *bounds)
        assert real.exit_code == 0, real.output
        assert _item_rollup_dates(seeded_db) == ["2026-03-15", "2026-03-16"]

    def test_from_date_past_the_newest_row_warns_and_exits_zero(self, seeded_db):
        result = _invoke(seeded_db, "--from-date", "2026-04-01")
        assert result.exit_code == 0, result.output
        assert "[WARN]" in result.output
        assert _item_rollup_dates(seeded_db) == []

    def test_real_run_marks_each_date_written_or_skipped(self, seeded_db):
        c = _open(seeded_db)
        backfill_rollups(c, "us")
        _delete_normalized(c, 1, 4, 5)
        c.close()

        result = _invoke(seeded_db)

        assert result.exit_code == 0, result.output
        first_day = _table_line(result.output, "2026-03-15")
        assert "would shrink" in first_day
        assert "skipped" in first_day
        assert "written" in _table_line(result.output, "2026-03-16")
        c = _open(seeded_db)
        try:
            assert _total(c, "daily_rollup_item", "2026-03-15") == 5
        finally:
            c.close()

    def test_only_behind_flag_leaves_a_level_date_alone(self, seeded_db):
        c = _open(seeded_db)
        upsert_rollups_for_date(c, "us", "2026-03-15")
        _stamp_rollups(c, "2026-03-15")
        c.close()

        result = _invoke(seeded_db, "--only-behind")

        assert result.exit_code == 0, result.output
        first_day = _table_line(result.output, "2026-03-15")
        assert "level" in first_day
        assert "skipped" in first_day
        assert "written" in _table_line(result.output, "2026-03-16")
        c = _open(seeded_db)
        try:
            assert _stamps(c, "2026-03-15") == {_SENTINEL}
            assert _total(c, "daily_rollup_item", "2026-03-16") == 3
        finally:
            c.close()
