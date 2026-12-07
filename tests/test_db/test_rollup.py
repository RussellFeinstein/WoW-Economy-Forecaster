"""Tests for wow_forecaster.db.rollup — pre-aggregated rollup tables."""

from __future__ import annotations

import sqlite3

import pytest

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
