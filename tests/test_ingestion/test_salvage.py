"""Tests for ``salvage-observations`` (issue #178).

The command copies raw hours out of a damaged database file into a rebuilt
one, normalizes each UTC date as of itself, and rolls it up. The file it reads
has damage on record, so most of this file is about what happens when a row,
an hour or a count is not what it should be.

Every test runs on real files (see ``salvage_helpers``). The module under test
is imported inside ``_mod()`` so this file collects before the module exists.
In each test the assertion it exists for comes first after the act.
"""

from __future__ import annotations

import importlib
import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.test_ingestion.salvage_helpers import (
    ITEMS,
    RAW_INSERT,
    add_capture,
    add_damaged_row,
    add_history,
    add_ledger,
    add_rows,
    config_for,
    copied_values,
    day,
    delete_rows,
    end_state,
    gap_state,
    garble_index_root_page,
    garble_table_root_page,
    hour_key,
    hours_held,
    journal_mode,
    make_pair,
    misfile_index_entry,
    normalized,
    raw_rows,
    rollup_rows,
    run_rows,
    side_files,
    slice_bounds,
    stamp,
    unprocessed_count,
)

STAGE = "salvage_observations"


def _mod():
    return importlib.import_module("wow_forecaster.pipeline.salvage_stage")


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    return make_pair(tmp_path)


def _salvage(pair: tuple[Path, Path], **kwargs):
    """Run the salvage over the fixture date unless a range is given."""
    source, target = pair
    kwargs.setdefault("since", day(0))
    kwargs.setdefault("until", day(1))
    return _mod().salvage_observations(
        config_for(target), from_db=str(source), db_path=str(target), **kwargs
    )


def _hours(result) -> dict:
    return {hour.hour: hour for date_result in result.dates for hour in date_result.hours}


def _outcomes(result) -> dict[str, str]:
    return {key: hour.outcome for key, hour in _hours(result).items()}


# ── Which hours copy ──────────────────────────────────────────────────────────

class TestWhichHoursCopy:
    def test_only_missing_hours_inside_the_range_copy(self, pair):
        source, target = pair
        add_capture(source, hour_key(-1, 10), [100.0, 101.0])
        add_capture(source, hour_key(0, 3), [100.0, 101.0])
        add_capture(source, hour_key(0, 5), [100.0, 101.0, 102.0])
        add_capture(source, hour_key(0, 7), [100.0, 101.0])
        add_capture(source, hour_key(1, 2), [100.0, 101.0])
        # The target captured hour 05 for itself, with a different row count.
        add_rows(target, hour_key(0, 5), [100.0])

        result = _salvage(pair)

        assert hours_held(target) == {
            hour_key(0, 3): 2, hour_key(0, 5): 1, hour_key(0, 7): 2,
        }
        assert list(_hours(result)) == [hour_key(0, 3), hour_key(0, 7)]

    def test_dates_are_taken_oldest_first(self, pair):
        source, target = pair
        for offset in (2, 0, 1):
            add_capture(source, hour_key(offset, 4), [100.0, 101.0])

        result = _salvage(pair, until=day(3))

        assert [d.obs_date for d in result.dates] == [
            day(0).isoformat(), day(1).isoformat(), day(2).isoformat(),
        ]
        assert sorted(hours_held(target)) == [hour_key(n, 4) for n in (0, 1, 2)]

    def test_since_defaults_to_the_oldest_source_row(self, pair):
        source, target = pair
        add_capture(source, hour_key(-2, 4), [100.0, 101.0])
        add_capture(source, hour_key(0, 4), [100.0, 101.0])

        _mod().salvage_observations(
            config_for(target), from_db=str(source), until=day(1), db_path=str(target)
        )

        assert sorted(hours_held(target)) == [hour_key(-2, 4), hour_key(0, 4)]


class TestCopyHour:
    def test_copied_rows_are_unprocessed_with_new_ids_and_the_same_values(self, pair):
        source, target = pair
        mod = _mod()
        key = hour_key(0, 5)
        source_ids = add_capture(source, key, [100.0, 101.0, 102.0], processed=1)
        # One row already in the target, so its ids cannot line up with the source's.
        add_rows(target, hour_key(0, 2), [55.0])

        src = mod.open_source(source)
        tgt = sqlite3.connect(str(target))
        try:
            columns = mod.raw_columns(tgt)
            checker = mod.RowChecker(columns, set(ITEMS))
            copied = mod.copy_hour(src, tgt, columns, checker, *slice_bounds(key))
        finally:
            src.close()
            tgt.close()

        rows = raw_rows(target, key)
        assert [row["is_processed"] for row in rows] == [0, 0, 0]
        assert [row["obs_id"] for row in rows] == [2, 3, 4]
        assert source_ids == [1, 2, 3]
        assert [copied_values(row) for row in rows] == [
            copied_values(row) for row in raw_rows(source, key)
        ]
        assert copied.rows_copied == 3


# ── What a date ends as ───────────────────────────────────────────────────────

class TestADateEnds:
    def test_a_salvaged_date_ends_level(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_capture(source, hour_key(0, 6), [100.0, 102.0])

        result = _salvage(pair)

        assert gap_state(target) == "level"
        assert result.dates[0].gap_states == {"us": "level"}
        assert unprocessed_count(target) == 0
        assert result.exit_code == 0

    def test_a_stray_hour_leaves_a_full_day_rollup_alone(self, pair):
        source, target = pair
        # Ten rows over hours 00 to 09, rolled up; then the pruner got as far
        # as hour 01, so only hour 00's row is left under a ten-row rollup.
        ids = add_history(target, 0, [100.0] * 10, keep_rows=True)
        conn = sqlite3.connect(str(target))
        delete_rows(conn, ids[1:])
        conn.close()
        add_capture(source, hour_key(0, 12), [100.0, 101.0])
        before = rollup_rows(target)

        result = _salvage(pair)

        assert rollup_rows(target) == before
        assert result.dates[0].gap_states == {"us": "would shrink"}
        assert hours_held(target)[hour_key(0, 12)] == 2


class TestSkippedDates:
    def test_a_rolled_up_date_with_no_raw_rows_is_skipped(self, pair):
        source, target = pair
        add_history(target, 0, [100.0] * 6)
        add_capture(source, hour_key(0, 5), [100.0, 101.0, 102.0])

        result = _salvage(pair)

        assert hours_held(target) == {}
        date_result = result.dates[0]
        assert date_result.skipped is True
        assert (date_result.rollup_rows, date_result.captured_rows) == (6, 3)
        assert result.exit_code == 0

    def test_a_rollup_on_another_realm_does_not_skip_the_date(self, pair):
        source, target = pair
        add_history(target, 0, [100.0] * 6, realm="eu")
        add_capture(source, hour_key(0, 5), [100.0, 101.0])

        result = _salvage(pair)

        assert hours_held(target) == {hour_key(0, 5): 2}
        assert result.dates[0].skipped is False

    def test_a_rolled_up_date_the_ledger_has_no_capture_for_is_skipped(self, pair):
        """Nothing on record means nothing to salvage and nothing to hold the rollup against."""
        source, target = pair
        add_history(target, 0, [100.0] * 6)
        add_capture(source, hour_key(1, 5), [100.0, 101.0])     # the source starts a day later

        result = _salvage(pair, until=day(2))

        day_zero = [d for d in result.dates if d.obs_date == day(0).isoformat()]
        assert [(d.skipped, d.thin_rollup) for d in day_zero] == [(True, None)]
        assert sorted(hours_held(target)) == [hour_key(1, 5)]


class TestThinRollups:
    """One stray rollup row is the shape of #165, not a date already salvaged."""

    @pytest.mark.parametrize(
        ("rollup", "captured", "skipped"),
        [(2, 200, True), (1, 101, False)],
        ids=["exactly a hundredth is a salvaged date", "one row under it is not"],
    )
    def test_the_line_is_a_hundredth_of_the_rows_on_record(
        self, pair, rollup, captured, skipped
    ):
        source, target = pair
        add_history(target, 0, [100.0] * rollup)
        add_capture(source, hour_key(0, 5), [100.0 + n / 100 for n in range(captured)])

        result = _salvage(pair)

        assert result.dates[0].skipped is skipped
        assert bool(hours_held(target)) is not skipped

    def test_one_stray_rollup_row_does_not_skip_the_date(self, pair):
        source, target = pair
        add_history(target, 0, [100.0])            # a rollup of one row and no raw rows
        key = hour_key(0, 5)
        add_capture(source, key, [100.0 + n / 100 for n in range(200)])

        result = _salvage(pair)

        assert hours_held(target) == {key: 200}
        date_result = result.dates[0]
        assert date_result.skipped is False
        assert date_result.thin_rollup == (1, 200)
        assert gap_state(target) == "level"

    def test_a_date_with_no_counted_hour_is_not_skipped(self, pair):
        """With no count on record there is nothing to hold the rollup against."""
        source, target = pair
        add_history(target, 0, [100.0] * 6)
        key = hour_key(0, 5)
        add_capture(source, key, [100.0, 101.0], status="started", count=0)

        result = _salvage(pair)

        assert hours_held(target) == {key: 2}
        assert result.dates[0].skipped is False


# ── The row check ─────────────────────────────────────────────────────────────

_INTACT = {
    "item_id": 1001,
    "realm_slug": "us",
    "faction": "neutral",
    "observed_at": "2026-03-15T05:16:23.123456+00:00",
    "source": "blizzard_api",
    "min_buyout_raw": 1_000_000,
    "market_value_raw": None,
    "historical_value_raw": None,
    "quantity_listed": 5,
    "num_auctions": 1,
    "raw_json": '{"id":1}',
    "ingested_at": "2026-03-15T05:16:25Z",
}
_HOUR = ("2026-03-15T05:00:00", "2026-03-15T06:00:00")

_DAMAGE = [
    ({"raw_json": b"\xff"}, "wrong type"),
    ({"faction": b"ne"}, "wrong type"),
    ({"item_id": "1001"}, "wrong type"),
    ({"min_buyout_raw": 5.5}, "wrong type"),
    ({"observed_at": 20260315}, "wrong type"),
    ({"realm_slug": None}, "missing value"),
    ({"item_id": None}, "missing value"),
    ({"ingested_at": None}, "missing value"),
    ({"faction": "neutrah"}, "unknown faction"),
    ({"source": "blizzard_aqi"}, "unknown source"),
    ({"min_buyout_raw": -1}, "negative value"),
    ({"market_value_raw": -1}, "negative value"),
    ({"historical_value_raw": -1}, "negative value"),
    ({"quantity_listed": -5}, "negative value"),
    ({"num_auctions": -1}, "negative value"),
    ({"observed_at": "2026-03-15T05:1x:00+00:00"}, "unparseable date"),
    ({"observed_at": "2026-03-15T09:16:23+00:00"}, "date outside the hour"),
    ({"observed_at": "2027-03-15T05:16:23+00:00"}, "date outside the hour"),
    ({"observed_at": "2026-03-15T05:16:23+08:00"}, "date not in UTC"),
    ({"observed_at": "2026-03-15T05:16:23.123456-00:30"}, "date not in UTC"),
    ({"item_id": 9999}, "unknown item"),
]


class TestRowCheck:
    @pytest.fixture
    def check(self, pair):
        """``check(**overrides)`` returns the reason an altered intact row is refused."""
        mod = _mod()
        conn = sqlite3.connect(str(pair[1]))
        try:
            columns = mod.raw_columns(conn)
        finally:
            conn.close()
        checker = mod.RowChecker(columns, set(ITEMS))

        def run(**overrides):
            values = {**_INTACT, **overrides}
            row = tuple(values[column.name] for column in columns)
            return checker.reason(row, *_HOUR)

        return run

    def test_an_intact_row_passes(self, check):
        assert check() is None

    @pytest.mark.parametrize(("override", "reason"), _DAMAGE)
    def test_each_kind_of_damage_is_named(self, check, override, reason):
        assert check(**override) == reason

    def test_nullable_columns_may_be_null(self, check):
        assert check(
            min_buyout_raw=None, quantity_listed=None, num_auctions=None, raw_json=None
        ) is None

    @pytest.mark.parametrize(
        "moment",
        [
            "2026-03-15T05:16:23.123456+00:00",
            "2026-03-15T05:16:23Z",
            "2026-03-15T05:16:23",
            "2026-03-15T05:16:23-00:00",
        ],
    )
    def test_a_utc_date_passes_in_every_shape_it_is_stored_in(self, check, moment):
        assert check(observed_at=moment) is None

    def test_a_date_refused_once_is_refused_again(self, check):
        """The check remembers the last date it passed, never one it refused.

        Every row of a capture carries one timestamp, so the last one that
        parsed is not parsed again. Remembered a line too early, a date with a
        bad offset would be refused on its first row and passed on its second.
        """
        bad = "2026-03-15T05:16:23+08:00"
        assert [check(observed_at=bad), check(observed_at=bad)] == ["date not in UTC"] * 2

    def test_the_copied_columns_are_every_column_but_two(self, pair):
        conn = sqlite3.connect(str(pair[1]))
        try:
            names = [column.name for column in _mod().raw_columns(conn)]
            every = [row[1] for row in conn.execute(
                "PRAGMA table_info(market_observations_raw);"
            )]
        finally:
            conn.close()
        assert names == [name for name in every if name not in ("obs_id", "is_processed")]
        assert len(names) == 12

    @pytest.mark.parametrize(
        "override",
        [
            {"faction": "neutrah"},
            {"source": "blizzard_aqi"},
            {"min_buyout_raw": -1},
            {"quantity_listed": -5},
        ],
    )
    def test_the_model_refuses_what_the_check_calls_model_damage(self, override):
        """Every stored row was written through this model, so these changed on disk."""
        from pydantic import ValidationError

        from wow_forecaster.models.market import RawMarketObservation

        values = {k: v for k, v in {**_INTACT, **override}.items() if k != "ingested_at"}
        with pytest.raises(ValidationError):
            RawMarketObservation(**values)


class TestDamagedRows:
    def test_each_damaged_row_is_rejected_and_the_run_completes(self, pair):
        source, target = pair
        key = hour_key(0, 5)
        moment = stamp(key)
        add_ledger(source, key, count=10)
        add_rows(source, key, [100.0, 101.0, 102.0, 103.0])
        conn = sqlite3.connect(str(source))
        good = (1001, "us", "neutral", moment, "blizzard_api", 1_000_000, 5, 1, "{}", moment, 0)

        def insert(**changes):
            names = (
                "item_id", "realm_slug", "faction", "observed_at", "source",
                "min_buyout_raw", "quantity_listed", "num_auctions", "raw_json",
                "ingested_at", "is_processed",
            )
            values = dict(zip(names, good, strict=True))
            values.update(changes)
            conn.execute(RAW_INSERT, tuple(values[name] for name in names))

        insert(faction=b"ne")                                 # a BLOB where text belongs
        insert(min_buyout_raw=-5)
        insert(faction="neutrah")
        insert(observed_at=f"{key}:1x:00+00:00")              # inside the hour, unparseable
        insert(item_id=9999)                                  # not in the target's registry
        conn.execute(                                         # one byte that is not UTF-8
            RAW_INSERT.replace("?, ?, ?);", "CAST(? AS TEXT), ?, ?);"),
            (1001, "us", "neutral", moment, "blizzard_api", 1_000_000, 5, 1,
             bytes([255]), moment, 0),
        )
        conn.commit()
        conn.close()

        result = _salvage(pair)

        assert result.stopped is None
        hour = _hours(result)[key]
        assert hour.rejected == {
            "wrong type": 2,
            "negative value": 1,
            "unknown faction": 1,
            "unparseable date": 1,
            "unknown item": 1,
        }
        assert hours_held(target) == {key: 4}
        assert len(normalized(target)) == 4
        assert (hour.outcome, hour.rows_read, hour.reference) == ("short", 10, 10)
        assert result.exit_code == 1

    def test_a_row_the_index_files_under_another_hour_keeps_no_wrong_date(self, pair):
        source, target = pair
        five, nine = hour_key(0, 5), hour_key(0, 9)
        ids = add_capture(source, five, [100.0, 101.0, 102.0])
        add_capture(source, nine, [100.0, 101.0])
        misfile_index_entry(source, ids[0], stamp(nine))

        result = _salvage(pair)

        held = hours_held(target)
        hours = _hours(result)
        # Every row copied while reading hour 09 carries an hour-09 date, and
        # the misfiled row did not arrive under hour 05's date by that route.
        assert held.get(nine, 0) == hours[nine].rows_copied
        assert held.get(five, 0) == 2
        assert hours[nine].rows_read == 3
        assert hours[nine].rows_copied + sum(hours[nine].rejected.values()) == 3
        assert hours[five].outcome == "mismatch"
        assert result.exit_code == 1

    def test_a_date_with_another_offset_leaves_the_day_before_alone(self, pair):
        """05:16+08:00 sorts inside hour 05 as text and is 21:16 the day before.

        The rollup groups by ``DATE(observed_at)``, which converts to UTC, so
        a row like that would be written over its item's rollup row for the
        day before. One bit turns ``+00:00`` into ``+08:00``.
        """
        source, target = pair
        add_history(target, -1, [100.0, 100.0, 100.0])
        before = rollup_rows(target)
        key = hour_key(0, 5)
        add_ledger(source, key, count=3)
        add_rows(source, key, [100.0, 100.0])
        add_damaged_row(source, key, observed_at=f"{key}:16:23.123456+08:00")

        result = _salvage(pair)

        day_before = [row for row in rollup_rows(target) if day(-1).isoformat() in row]
        assert day_before == before
        assert _hours(result)[key].rejected == {"date not in UTC": 1}
        assert hours_held(target) == {key: 2}


class TestDamageInTheNewFile:
    """This box can damage a row on its way in, and normalize names no row.

    The hour is already held, so a rerun cannot recopy it: without a way past
    the row, every rerun stops at the same date.
    """

    @pytest.mark.parametrize(
        ("damage", "reason"),
        [
            ({"faction": "neutrah"}, "unknown faction"),
            ({"undecodable": "faction"}, "wrong type"),
            ({"min_buyout_raw": -5}, "negative value"),
        ],
    )
    def test_a_row_damaged_in_the_new_file_is_dropped_and_the_run_goes_on(
        self, pair, damage, reason
    ):
        source, target = pair
        key = hour_key(0, 5)
        add_capture(source, key, [100.0, 101.0])
        add_rows(target, key, [100.0, 101.0])       # the hour as an earlier run copied it
        add_damaged_row(target, key, **damage)      # and one row that changed afterwards

        result = _salvage(pair)

        assert result.stopped is None
        assert result.dates[0].dropped == {reason: 1}
        assert result.dates[0].rows_normalized == 2
        assert hours_held(target) == {key: 2}
        assert unprocessed_count(target) == 0
        assert gap_state(target) == "level"
        assert result.exit_code == 1

    def test_rows_the_first_attempt_got_through_are_still_counted(self, pair):
        """Normalize commits batch by batch, so it can get rows through before the bad one.

        With batches of two, the first attempt normalizes the two sound rows
        and raises on the third. The second attempt finds nothing left, and
        its own count of zero is not the date's.
        """
        source, target = pair
        key = hour_key(0, 5)
        add_capture(source, key, [100.0, 101.0])
        add_rows(target, key, [100.0, 101.0])
        add_damaged_row(target, key, faction="neutrah")

        result = _mod().salvage_observations(
            config_for(target, normalize_batch_size=2),
            from_db=str(source), since=day(0), until=day(1), db_path=str(target),
        )

        assert result.dates[0].rows_normalized == 2
        assert result.dates[0].dropped == {"unknown faction": 1}
        assert result.stopped is None

    def test_a_normalize_failure_with_sound_rows_still_stops(self, pair, monkeypatch):
        from wow_forecaster.pipeline.normalize import NormalizeStage

        source, target = pair
        key = hour_key(0, 5)
        add_capture(source, key, [100.0, 101.0])
        calls: list[object] = []

        def no_normalize(self, **kwargs):
            calls.append(kwargs.get("as_of"))
            raise RuntimeError("normalize is down")

        monkeypatch.setattr(NormalizeStage, "run", no_normalize)

        result = _salvage(pair)

        assert "normalize is down" in result.stopped
        assert hours_held(target) == {key: 2}
        assert unprocessed_count(target) == 2
        assert calls == [day(0)]


# ── Captures and counts ───────────────────────────────────────────────────────

class TestCapturesOnRecord:
    def test_rows_with_no_capture_on_record_are_listed_and_left(self, pair):
        source, target = pair
        add_rows(source, hour_key(0, 5), [100.0, 101.0])
        add_capture(source, hour_key(0, 6), [100.0, 101.0])

        result = _salvage(pair)

        assert hours_held(target) == {hour_key(0, 6): 2}
        assert _outcomes(result)[hour_key(0, 5)] == "no capture"
        assert result.exit_code == 1

    def test_an_hour_whose_run_never_finished_is_copied_unverified(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0], status="started", count=0)
        add_capture(source, hour_key(0, 6), [100.0, 101.0])

        result = _salvage(pair)

        assert hours_held(target) == {hour_key(0, 5): 2, hour_key(0, 6): 2}
        assert _outcomes(result)[hour_key(0, 5)] == "unverified"
        assert _hours(result)[hour_key(0, 5)].reference is None
        assert result.exit_code == 0


class TestCounts:
    def test_a_count_that_disagrees_is_a_mismatch(self, pair):
        source, _ = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0, 102.0], count=5)

        result = _salvage(pair)

        hour = _hours(result)[hour_key(0, 5)]
        assert hour.outcome == "mismatch"
        assert (hour.rows_read, hour.reference) == (3, 5)
        assert result.exit_code == 1

    def test_a_count_on_record_that_neither_file_holds_is_missing(self, pair):
        source, _ = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_ledger(source, hour_key(0, 7), count=4)

        result = _salvage(pair)

        assert _outcomes(result)[hour_key(0, 7)] == "missing"
        assert _hours(result)[hour_key(0, 7)].reference == 4
        assert result.exit_code == 1

    def test_hours_before_the_oldest_source_row_are_not_missing(self, pair):
        source, _ = pair
        add_ledger(source, hour_key(0, 1), count=4)
        add_capture(source, hour_key(0, 5), [100.0, 101.0])

        result = _salvage(pair)

        assert hour_key(0, 1) not in _outcomes(result)
        assert result.exit_code == 0

    def test_a_run_that_could_verify_no_hour_needs_review(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0], status="started", count=0)

        result = _salvage(pair)

        assert result.hours_compared == 0
        assert result.exit_code == 1
        assert hours_held(target) == {hour_key(0, 5): 2}

    def test_the_summary_counts_the_hours_compared(self, pair):
        source, _ = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_capture(source, hour_key(0, 6), [100.0, 101.0])
        add_capture(source, hour_key(0, 7), [100.0, 101.0], status="started", count=0)

        result = _salvage(pair)

        assert result.hours_compared == 2
        assert result.rows_copied == 6

    def test_rejected_rows_in_an_unverified_hour_need_review(self, pair):
        source, target = pair
        five, six = hour_key(0, 5), hour_key(0, 6)
        add_capture(source, five, [100.0, 101.0], status="started", count=0)
        add_damaged_row(source, five, faction="neutrah")
        add_capture(source, six, [100.0, 101.0])

        result = _salvage(pair)

        hour = _hours(result)[five]
        assert hour.outcome == "short"
        assert hour.rejected == {"unknown faction": 1}
        assert hour.reference is None
        assert result.exit_code == 1
        assert hours_held(target) == {five: 2, six: 2}

    def test_an_unfinished_capture_that_neither_file_holds_is_missing(self, pair):
        """The ledger row is written with the rows, so a capture with no rows lost them."""
        source, _ = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_ledger(source, hour_key(0, 7), count=0, status="started")

        result = _salvage(pair)

        assert _outcomes(result).get(hour_key(0, 7)) == "missing"
        assert _hours(result)[hour_key(0, 7)].reference is None
        assert result.exit_code == 1

    def test_a_finished_capture_of_zero_rows_is_not_missing(self, pair):
        source, _ = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_ledger(source, hour_key(0, 7), count=0)

        result = _salvage(pair)

        assert hour_key(0, 7) not in _outcomes(result)
        assert result.exit_code == 0

    def test_a_drain_run_gives_no_count(self, pair):
        """A drain run's total covers every hour that call drained, so it is no hour's count."""
        source, target = pair
        five, six = hour_key(0, 5), hour_key(0, 6)
        add_ledger(source, five, count=50, stage="sync_snapshots")
        add_rows(source, five, [100.0, 101.0])
        add_capture(source, six, [100.0, 101.0])

        result = _salvage(pair)

        hour = _hours(result)[five]
        assert (hour.outcome, hour.reference) == ("unverified", None)
        assert hours_held(target) == {five: 2, six: 2}
        assert result.exit_code == 0

    def test_rows_of_another_source_are_left_out_of_the_comparison(self, pair):
        """The count is the ingest run's. Rows another writer put in the hour are not in it."""
        source, target = pair
        key = hour_key(0, 5)
        add_capture(source, key, [100.0, 101.0])
        add_damaged_row(source, key, source="auctionator_posting")   # valid, not the capture's

        result = _salvage(pair)

        hour = _hours(result)[key]
        assert (hour.outcome, hour.rows_read, hour.other_source_rows) == ("ok", 3, 1)
        assert hours_held(target) == {key: 3}
        assert result.exit_code == 0


class TestOldestRow:
    """When the oldest row cannot be established, ``--since`` stands in for it."""

    @staticmethod
    def _unreadable(source: Path) -> None:
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        garble_index_root_page(source, "idx_obs_raw_observed")
        conn = _mod().open_source(source)
        try:
            # The fixture's own claim, so the tests on it cannot go vacuous.
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(
                    "SELECT MIN(observed_at) FROM market_observations_raw;"
                ).fetchone()
        finally:
            conn.close()

    def test_an_unreadable_oldest_row_is_refused_without_since(self, pair):
        source, target = pair
        mod = _mod()
        self._unreadable(source)

        with pytest.raises(mod.SalvageRefusedError, match="pass --since"):
            mod.salvage_observations(
                config_for(target), from_db=str(source), until=day(1), db_path=str(target)
            )

        assert run_rows(target, STAGE) == []

    def test_since_stands_in_for_an_unreadable_oldest_row(self, pair):
        source, target = pair
        self._unreadable(source)

        result = _salvage(pair)

        outcomes = _outcomes(result)
        assert len(outcomes) == 24
        assert set(outcomes.values()) == {"raising"}
        assert result.stopped is None
        assert "--since is taken as the start" in result.start_note
        assert hours_held(target) == {}
        assert result.exit_code == 1

    def test_an_empty_source_is_refused_without_since(self, pair):
        source, target = pair
        mod = _mod()

        with pytest.raises(mod.SalvageRefusedError, match="pass --since"):
            mod.salvage_observations(
                config_for(target), from_db=str(source), until=day(1), db_path=str(target)
            )

        assert run_rows(target, STAGE) == []

    def test_since_stands_in_for_an_empty_source(self, pair):
        source, _ = pair
        add_ledger(source, hour_key(0, 7), count=4)

        result = _salvage(pair)

        assert _outcomes(result).get(hour_key(0, 7)) == "missing"
        assert "--since is taken as the start" in result.start_note
        assert result.exit_code == 1

    def test_an_allocation_failure_reading_the_oldest_row_is_unreadable_too(self):
        """SQLite reports an allocation it cannot make as MemoryError, not sqlite3.Error."""

        class Refusing:
            def execute(self, *args):
                raise MemoryError("out of memory")

        since, oldest_hour, note = _mod()._starting_point(Refusing(), day(0))

        assert (since, oldest_hour) == (day(0), f"{day(0).isoformat()}T00")
        assert "--since is taken as the start" in note


class TestStoppedRunsReport:
    """The crash path in #175 reads the unprocessed count off a stopped run."""

    @staticmethod
    def _no_normalize(monkeypatch) -> None:
        from wow_forecaster.pipeline.normalize import NormalizeStage

        def no_normalize(self, **kwargs):
            raise RuntimeError("normalize is down")

        monkeypatch.setattr(NormalizeStage, "run", no_normalize)

    def test_a_stopped_run_reports_the_rows_it_left(self, pair, monkeypatch):
        source, _ = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        self._no_normalize(monkeypatch)

        result = _salvage(pair)

        assert result.unprocessed_remaining == 2
        assert result.unprocessed_span == (day(0).isoformat(), day(0).isoformat())
        assert "normalize is down" in result.stopped

    def test_a_stop_before_the_first_date_reports_them_too(self, pair, monkeypatch):
        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_rows(target, hour_key(3, 4), [100.0])      # left by an earlier run
        monkeypatch.setattr(
            mod.SalvageObservationsStage, "_persist_run", lambda self, run: None
        )

        result = _salvage(pair)

        assert result.unprocessed_remaining == 1
        assert result.stopped is not None

    def test_a_count_that_cannot_be_read_is_not_reported_as_zero(self, pair, monkeypatch):
        source, _ = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        self._no_normalize(monkeypatch)

        def no_count(self):
            raise sqlite3.DatabaseError("database disk image is malformed")

        monkeypatch.setattr(mod.SalvageObservationsStage, "_read_leftovers", no_count)

        result = _salvage(pair)

        assert result.unprocessed_remaining is None
        assert "normalize is down" in result.stopped


# ── Failures ──────────────────────────────────────────────────────────────────

class TestSourceReadFails:
    def test_an_hour_that_raises_part_way_leaves_nothing(self, pair):
        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0 + n for n in range(5)])
        add_capture(source, hour_key(0, 6), [100.0, 101.0])
        bad_start = slice_bounds(hour_key(0, 5))[0]

        def reader(conn, columns, start, end, chunk_rows):
            chunks = mod.read_hour(conn, columns, start, end, chunk_rows)
            if start != bad_start:
                yield from chunks
                return
            yield next(chunks)
            raise sqlite3.DatabaseError("database disk image is malformed")

        result = _salvage(pair, reader=reader, chunk_rows=2)

        assert hours_held(target) == {hour_key(0, 6): 2}
        hour = _hours(result)[hour_key(0, 5)]
        assert hour.outcome == "raising"
        assert "malformed" in hour.error
        assert result.stopped is None
        assert result.exit_code == 1

    def test_a_garbled_table_page_is_a_raising_hour(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_capture(source, hour_key(0, 6), [100.0, 101.0])
        garble_table_root_page(source, "market_observations_raw")

        result = _salvage(pair)

        assert hours_held(target) == {}
        assert _outcomes(result) == {hour_key(0, 5): "raising", hour_key(0, 6): "raising"}
        assert result.stopped is None
        assert result.exit_code == 1

    def test_an_allocation_failure_reading_the_source_is_a_raising_hour(self, pair):
        """SQLite reports an impossible allocation as MemoryError, not as sqlite3.Error."""
        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_capture(source, hour_key(0, 6), [100.0, 101.0])
        bad_start = slice_bounds(hour_key(0, 5))[0]

        def reader(conn, columns, start, end, chunk_rows):
            if start == bad_start:
                raise MemoryError("out of memory")
            yield from mod.read_hour(conn, columns, start, end, chunk_rows)

        result = _salvage(pair, reader=reader)

        assert result.stopped is None
        assert _outcomes(result)[hour_key(0, 5)] == "raising"
        assert hours_held(target) == {hour_key(0, 6): 2}
        assert result.exit_code == 1

    def test_an_allocation_failure_in_the_probe_is_its_error_text(self):
        """The probe reads the damaged file too, before any row is asked for.

        It hands back the error as text, which is what makes the hour raising.
        """

        class Refusing:
            def execute(self, *args):
                raise MemoryError

        probed = _mod()._probe_source(Refusing(), *slice_bounds(hour_key(0, 5)))

        assert probed == "MemoryError"


class TestTargetFails:
    def test_a_target_error_stops_the_run(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_capture(source, hour_key(0, 7), [100.0, 101.0])
        add_capture(source, hour_key(0, 9), [100.0, 101.0])
        add_capture(source, hour_key(1, 4), [100.0, 101.0])
        start, end = slice_bounds(hour_key(0, 7))
        conn = sqlite3.connect(str(target))
        conn.execute(
            "CREATE TRIGGER fail_hour BEFORE INSERT ON market_observations_raw "
            f"WHEN NEW.observed_at >= '{start}' AND NEW.observed_at < '{end}' "
            "BEGIN SELECT RAISE(ABORT, 'simulated target failure'); END;"
        )
        conn.commit()
        conn.close()

        result = _salvage(pair, until=day(2))

        assert hours_held(target) == {hour_key(0, 5): 2}
        assert normalized(target) == []
        assert "simulated target failure" in result.stopped
        assert result.exit_code == 1
        assert [status for status, _ in run_rows(target, STAGE)] == ["failed"]


# ── Dry run and the source file ───────────────────────────────────────────────

class TestDryRun:
    def test_a_dry_run_writes_nothing(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        # A fresh lock held by someone else: a run that took the lock would wait.
        lock = target.parent / ".hourly.lock"
        lock.write_text("someone else\n", encoding="utf-8")
        before = end_state(target)
        runs_before = run_rows(target)

        result = _salvage(pair, dry_run=True)

        assert end_state(target) == before
        assert run_rows(target) == runs_before
        assert lock.read_text(encoding="utf-8") == "someone else\n"
        assert side_files(source) == []
        assert side_files(target) == []
        assert result.dry_run is True
        assert _outcomes(result) == {hour_key(0, 5): "would copy"}
        assert result.exit_code == 0

    def test_a_dry_run_that_lists_an_hour_to_review_exits_one(self, pair):
        source, target = pair
        add_rows(source, hour_key(0, 5), [100.0, 101.0])        # no capture on record
        add_capture(source, hour_key(0, 6), [100.0, 101.0])

        result = _salvage(pair, dry_run=True)

        assert result.exit_code == 1
        assert _outcomes(result) == {
            hour_key(0, 5): "no capture", hour_key(0, 6): "would copy",
        }
        assert hours_held(target) == {}

    def test_a_dry_run_that_fails_reads_as_stopped(self, pair):
        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        garble_index_root_page(target, "idx_obs_raw_observed")
        conn = sqlite3.connect(str(target))
        try:
            # The fixture's own claim: the target's hour probe cannot be read.
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(mod._HOUR_EXISTS_SQL, slice_bounds(hour_key(0, 5))).fetchone()
        finally:
            conn.close()

        result = _salvage(pair, dry_run=True)

        assert "malformed" in result.stopped
        assert result.exit_code == 1

    def test_the_source_connection_refuses_writes(self, pair):
        source, _ = pair
        add_capture(source, hour_key(0, 5), [100.0])

        conn = _mod().open_source(source)
        try:
            with pytest.raises(sqlite3.Error):
                conn.execute("DELETE FROM market_observations_raw;")
        finally:
            conn.close()

        assert hours_held(source) == {hour_key(0, 5): 1}

    def test_a_wal_source_gains_no_side_files(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        assert journal_mode(source) == "wal"
        assert side_files(source) == []

        _salvage(pair)

        assert side_files(source) == []
        assert hours_held(target) == {hour_key(0, 5): 2}

    def test_a_source_with_a_pending_wal_is_refused(self, pair):
        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        Path(str(source) + "-wal").write_bytes(bytes(32))

        with pytest.raises(mod.SalvageRefusedError, match="-wal"):
            _salvage(pair)

        assert hours_held(target) == {}
        assert run_rows(target, STAGE) == []


class TestRefusals:
    def test_the_target_as_its_own_source_is_refused(self, pair):
        _, target = pair
        mod = _mod()
        add_capture(target, hour_key(0, 5), [100.0, 101.0])

        with pytest.raises(mod.SalvageRefusedError, match="same file"):
            mod.salvage_observations(
                config_for(target), from_db=str(target), since=day(0), until=day(1),
                db_path=str(target),
            )

        assert unprocessed_count(target) == 2
        assert run_rows(target, STAGE) == []

    def test_a_source_missing_a_target_column_is_refused(self, pair):
        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        conn = sqlite3.connect(str(target))
        conn.execute("ALTER TABLE market_observations_raw ADD COLUMN extra TEXT;")
        conn.commit()
        conn.close()

        with pytest.raises(mod.SalvageRefusedError, match="extra"):
            _salvage(pair)

        assert hours_held(target) == {}
        assert run_rows(target, STAGE) == []

    def test_a_missing_source_is_refused(self, pair, tmp_path):
        _, target = pair
        mod = _mod()

        with pytest.raises(mod.SalvageRefusedError, match="does not exist"):
            mod.salvage_observations(
                config_for(target), from_db=str(tmp_path / "nowhere.db"),
                since=day(0), until=day(1), db_path=str(target),
            )

        assert run_rows(target, STAGE) == []

    @pytest.mark.parametrize(
        "instead",
        [
            [],
            ["CREATE INDEX on_another_column ON market_observations_raw(item_id);"],
            [
                "CREATE INDEX on_part_of_it ON market_observations_raw(observed_at) "
                "WHERE is_processed = 0;"
            ],
        ],
        ids=["none on it", "one on another column", "only a partial one on it"],
    )
    def test_a_source_with_no_index_on_observed_at_is_refused(self, pair, instead):
        """Without one, every hour probe would scan the whole raw table.

        The index the schema leaves behind is partial, so the first case alone
        cannot tell a check that takes any index from one that reads the
        column, or one that reads the column from one that also asks whether
        the index covers the table.
        """
        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        conn = sqlite3.connect(str(source))
        conn.execute("DROP INDEX idx_obs_raw_observed;")
        for statement in instead:
            conn.execute(statement)
        conn.commit()
        conn.close()

        with pytest.raises(mod.SalvageRefusedError, match="no index on observed_at"):
            _salvage(pair)

        assert hours_held(target) == {}
        assert run_rows(target, STAGE) == []

    def test_a_source_with_a_pending_journal_is_refused(self, pair):
        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        Path(str(source) + "-journal").write_bytes(bytes(32))

        with pytest.raises(mod.SalvageRefusedError, match="-journal"):
            _salvage(pair)

        assert hours_held(target) == {}
        assert run_rows(target, STAGE) == []


# ── Reruns, the lock, the run row ─────────────────────────────────────────────

class TestRerun:
    @staticmethod
    def _seed(source: Path) -> None:
        add_capture(source, hour_key(0, 5), [100.0, 101.0, 140.0])
        add_capture(source, hour_key(0, 6), [100.0, 102.0])
        add_capture(source, hour_key(1, 4), [100.0, 103.0])

    @pytest.mark.parametrize("stop_at", ["normalize", "rollup", "between hours"])
    def test_a_rerun_finishes_a_stopped_run(self, tmp_path, monkeypatch, stop_at):
        mod = _mod()
        control = make_pair(tmp_path / "control")
        stopped = make_pair(tmp_path / "stopped")
        self._seed(control[0])
        self._seed(stopped[0])
        _salvage(control, until=day(2))

        with monkeypatch.context() as patch:
            if stop_at == "normalize":
                from wow_forecaster.pipeline.normalize import NormalizeStage

                def no_normalize(self, **kwargs):
                    raise RuntimeError("stopped before normalize")

                patch.setattr(NormalizeStage, "run", no_normalize)
                assert _salvage(stopped, until=day(2)).stopped is not None
            elif stop_at == "rollup":
                def no_rollup(*args, **kwargs):
                    raise RuntimeError("stopped before the rollup")

                patch.setattr(mod, "backfill_rollups", no_rollup)
                assert _salvage(stopped, until=day(2)).stopped is not None
            else:
                second_hour = slice_bounds(hour_key(0, 6))[0]

                def reader(conn, columns, start, end, chunk_rows):
                    if start == second_hour:
                        raise KeyboardInterrupt
                    yield from mod.read_hour(conn, columns, start, end, chunk_rows)

                with pytest.raises(KeyboardInterrupt):
                    _salvage(stopped, until=day(2), reader=reader)
                assert not (stopped[1].parent / ".hourly.lock").exists()
        assert end_state(stopped[1]) != end_state(control[1])

        second = _salvage(stopped, until=day(2))

        assert end_state(stopped[1]) == end_state(control[1])
        assert second.stopped is None
        assert unprocessed_count(stopped[1]) == 0


class TestLock:
    def test_the_lock_is_held_per_date_and_names_the_salvage(self, pair, monkeypatch):
        from wow_forecaster.pipeline.normalize import NormalizeStage

        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_capture(source, hour_key(1, 5), [100.0, 101.0])
        lock = target.parent / ".hourly.lock"
        before_each: list[bool] = []
        texts: list[str] = []
        during_normalize: list[bool] = []
        real_lock = mod.hourly_lock
        real_run = NormalizeStage.run

        @contextmanager
        def watching(path, **kwargs):
            before_each.append(Path(path).exists())
            with real_lock(path, **kwargs):
                texts.append(Path(path).read_text(encoding="utf-8"))
                yield

        def run_and_look(self, **kwargs):
            during_normalize.append(lock.exists())
            return real_run(self, **kwargs)

        monkeypatch.setattr(mod, "hourly_lock", watching)
        monkeypatch.setattr(NormalizeStage, "run", run_and_look)

        _salvage(pair, until=day(2))

        assert before_each == [False, False]
        assert during_normalize == [True, True]
        assert [text.split(" ")[0] for text in texts] == ["salvage-observations"] * 2
        assert not lock.exists()

    def test_hourly_lock_writes_its_owner(self, tmp_path):
        from wow_forecaster.ingestion.cloud_sync import hourly_lock

        lock = tmp_path / ".hourly.lock"
        with hourly_lock(lock, owner="salvage-observations"):
            text = lock.read_text(encoding="utf-8")

        assert text.startswith("salvage-observations ")

    def test_hourly_lock_still_defaults_to_the_drain(self, tmp_path):
        from wow_forecaster.ingestion.cloud_sync import hourly_lock

        lock = tmp_path / ".hourly.lock"
        with hourly_lock(lock):
            text = lock.read_text(encoding="utf-8")

        assert text.startswith("sync-snapshots ")


class TestRunRow:
    def test_the_run_row_is_written_before_the_first_copy(self, pair):
        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        seen: list = []

        def reader(conn, columns, start, end, chunk_rows):
            seen.append(run_rows(target, STAGE))
            yield from mod.read_hour(conn, columns, start, end, chunk_rows)

        _salvage(pair, reader=reader)

        assert seen == [[("started", 0)]]
        assert run_rows(target, STAGE) == [("success", 2)]

    def test_a_run_row_with_no_id_stops_the_run_before_any_copy(self, pair, monkeypatch):
        source, target = pair
        mod = _mod()
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        monkeypatch.setattr(
            mod.SalvageObservationsStage, "_persist_run", lambda self, run: None
        )

        result = _salvage(pair)

        assert hours_held(target) == {}
        assert result.stopped is not None
        assert result.exit_code == 1


# ── Strays, limits, the report ────────────────────────────────────────────────

class TestStrays:
    def test_unprocessed_rows_on_two_dates_are_each_normalized_as_of_their_date(self, pair):
        """What a failed drain call leaves: rows on two dates, nothing to copy.

        History is 100 and 102 (mean 101, std 1). Day 0 holds two rows of 101,
        so as of day 1 the baseline is 100, 102, 101, 101 (std sqrt(0.5)) and
        103 scores 2 / sqrt(0.5). Normalized under day 0's clock it would
        score 2.0, so the score says which clock ran.
        """
        _, target = pair
        add_history(target, -2, [100.0])
        add_history(target, -1, [102.0])
        add_rows(target, hour_key(0, 5), [101.0, 101.0])
        add_rows(target, hour_key(1, 5), [103.0])

        result = _salvage(pair, until=day(2))

        scores = {row[1][:10]: row[3] for row in normalized(target)}
        assert scores[day(1).isoformat()] == pytest.approx(2.0 / math.sqrt(0.5))
        assert scores[day(0).isoformat()] == pytest.approx(0.0)
        assert (gap_state(target, 0), gap_state(target, 1)) == ("level", "level")
        assert unprocessed_count(target) == 0
        assert result.exit_code == 0

    def test_unprocessed_rows_outside_the_range_are_counted(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        add_rows(target, hour_key(5, 3), [100.0])

        result = _salvage(pair)

        assert result.unprocessed_remaining == 1
        assert result.unprocessed_span == (day(5).isoformat(), day(5).isoformat())
        assert result.exit_code == 1


class TestLimitDays:
    def test_limit_days_does_one_date_and_reports_the_rest(self, pair):
        source, target = pair
        for offset in (0, 1, 2):
            add_capture(source, hour_key(offset, 5), [100.0, 101.0])

        result = _salvage(pair, until=day(3), limit_days=1)

        assert sorted(hours_held(target)) == [hour_key(0, 5)]
        assert result.dates_remaining == 2
        assert result.exit_code == 0

    def test_limit_days_counts_the_dates_that_had_work(self, pair):
        """A date with nothing to do does not use up the limit."""
        source, target = pair
        add_capture(source, hour_key(1, 5), [100.0, 101.0])
        add_capture(source, hour_key(2, 5), [100.0, 101.0])

        result = _salvage(pair, until=day(3), limit_days=1)

        assert sorted(hours_held(target)) == [hour_key(1, 5)]
        assert result.dates_remaining == 1


class TestReport:
    def test_items_with_every_row_flagged_are_counted(self, pair):
        source, target = pair
        for offset, first, second in ((-2, 100.0, 50.0), (-1, 102.0, 52.0)):
            add_history(target, offset, [first])
            add_history(target, offset, [second], item_id=1002)
        key = hour_key(0, 5)
        add_ledger(source, key, count=4)
        add_rows(source, key, [200.0, 201.0])               # item 1001: both far out
        add_rows(source, key, [51.0, 500.0], item_id=1002)  # item 1002: one of two

        result = _salvage(pair)

        date_result = result.dates[0]
        assert date_result.fully_flagged_items == 1
        assert (date_result.outliers, date_result.non_outliers) == (3, 1)
        assert date_result.outlier_share == pytest.approx(0.75)

    def test_the_flagged_count_names_the_normalized_table_once(self, pair):
        """The count runs under the lock on every date, so its plan is pinned.

        An earlier form probed the normalized table a second time for every
        flagged row. For an item with every row flagged that is the square of
        its rows, on the dates a stale baseline flags most.
        """
        _, target = pair
        sql = _mod()._FULLY_FLAGGED_SQL
        assert sql.count("market_observations_normalized") == 1

        iso, following = day(0).isoformat(), day(1).isoformat()
        conn = sqlite3.connect(str(target))
        try:
            plan = [
                row[3]
                for row in conn.execute("EXPLAIN QUERY PLAN " + sql, ("us", iso, following, iso))
            ]
        finally:
            conn.close()
        searches = [line for line in plan if line.startswith("SEARCH")]
        assert len(searches) == 2, plan
        assert "realm_slug=? AND is_outlier=? AND observed_at>? AND observed_at<?" in searches[0]
        assert "item_id=? AND realm_slug=? AND obs_date=?" in searches[1]
        assert not any(line.startswith("SCAN") for line in plan), plan

    def test_an_item_with_many_flagged_rows_counts_once(self, pair):
        source, target = pair
        add_history(target, -2, [100.0])
        add_history(target, -1, [102.0])
        add_capture(source, hour_key(0, 5), [200.0 + n for n in range(6)])

        result = _salvage(pair)

        assert result.dates[0].fully_flagged_items == 1
        assert result.dates[0].outliers == 6

    def test_an_hour_with_every_row_rejected_still_counts_as_read(self, pair):
        source, target = pair
        key = hour_key(0, 5)
        add_ledger(source, key, count=2)
        add_rows(source, key, [100.0, 101.0], item_id=9999)

        result = _salvage(pair)

        assert (result.hours_compared, result.hours_read, result.hours_copied) == (1, 1, 0)
        assert hours_held(target) == {}

    def test_rows_on_a_realm_outside_the_config_are_counted_and_not_rolled_up(self, pair):
        source, target = pair
        key = hour_key(0, 5)
        add_ledger(source, key, count=3)
        add_rows(source, key, [100.0, 101.0])
        add_rows(source, key, [100.0], realm="eu")

        result = _salvage(pair)

        assert result.dates[0].other_realm_rows == 1
        conn = sqlite3.connect(str(target))
        realms = conn.execute("SELECT DISTINCT realm_slug FROM daily_rollup_item;").fetchall()
        conn.close()
        assert realms == [("us",)]
        assert hours_held(target) == {key: 3}
