"""CLI tests for ``salvage-observations`` (issue #178).

The stage itself is covered in ``tests/test_ingestion/test_salvage.py``. These
pin the command surface: option errors, what the operator reads, and the two
ways a run ends with exit 1. Option errors are asserted by their message,
because a command or option that does not exist also exits nonzero.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.test_ingestion.salvage_helpers import (
    add_capture,
    add_damaged_row,
    add_history,
    add_ledger,
    add_rows,
    day,
    garble_index_root_page,
    hour_key,
    hours_held,
    make_pair,
    slice_bounds,
)
from wow_forecaster.cli import app

runner = CliRunner()


def _invoke(target: Path | None, *args: str):
    env = {} if target is None else {"WOW_FORECASTER_DB_PATH": str(target)}
    return runner.invoke(app, ["salvage-observations", *args], env=env)


def _range(source: Path, days: int = 1) -> list[str]:
    return [
        "--from-db", str(source),
        "--since", day(0).isoformat(),
        "--until", day(days).isoformat(),
    ]


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    return make_pair(tmp_path)


class TestOptionErrors:
    @pytest.mark.parametrize(
        ("args", "message"),
        [
            ([], "--from-db is required"),
            (["--from-db", "old.db"], "--until is required"),
            (["--from-db", "old.db", "--until", "15-03-2026"], "--until must be YYYY-MM-DD"),
            (
                ["--from-db", "old.db", "--until", "2026-03-16", "--since", "nope"],
                "--since must be YYYY-MM-DD",
            ),
            (
                ["--from-db", "old.db", "--until", "2026-03-15", "--since", "2026-03-15"],
                "--since must be before --until",
            ),
            (
                ["--from-db", "old.db", "--until", "2026-03-16", "--limit-days", "0"],
                "--limit-days must be at least 1",
            ),
        ],
    )
    def test_each_option_error_exits_one_with_its_message(self, args, message):
        result = _invoke(None, *args)
        assert result.exit_code == 1, result.output
        assert message in result.output

    def test_a_source_that_does_not_exist_is_refused(self, pair, tmp_path):
        _, target = pair
        result = _invoke(
            target, "--from-db", str(tmp_path / "nowhere.db"), "--until", "2026-03-16"
        )
        assert result.exit_code == 1, result.output
        assert "[ERROR]" in result.output
        assert "does not exist" in result.output

    def test_a_source_with_no_rows_and_no_since_is_refused_by_name(self, pair):
        source, target = pair

        result = _invoke(target, "--from-db", str(source), "--until", day(1).isoformat())

        assert result.exit_code == 1, result.output
        assert "[ERROR]" in result.output
        assert "pass --since" in result.output


class TestRuns:
    def test_a_clean_run_prints_its_dates_and_exits_zero(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])

        result = _invoke(target, *_range(source))

        assert result.exit_code == 0, result.output
        assert hours_held(target) == {hour_key(0, 5): 2}
        line = [text for text in result.output.splitlines() if day(0).isoformat() in text]
        assert line and "level" in line[-1], result.output
        assert "| flagged, not rolled up 0 |" in line[-1], result.output
        assert "[OK] salvage-observations complete." in result.output

    def test_hours_to_review_exit_one_and_are_listed(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0, 102.0], count=5)

        result = _invoke(target, *_range(source))

        assert result.exit_code == 1, result.output
        # The whole printed line. The run's log goes to the same output and
        # says "<hour> mismatch" too, which is all this used to look for.
        assert "  Hours to read:" in result.output
        assert (
            f"    {hour_key(0, 5)} mismatch | read 3 | copied 3 | count on record 5"
            in result.output
        )
        assert "salvage-observations finished with 1 hour" in result.output
        assert "stopped" not in result.output

    def test_a_target_error_reads_as_stopped(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        start, end = slice_bounds(hour_key(0, 5))
        conn = sqlite3.connect(str(target))
        conn.execute(
            "CREATE TRIGGER fail_hour BEFORE INSERT ON market_observations_raw "
            f"WHEN NEW.observed_at >= '{start}' AND NEW.observed_at < '{end}' "
            "BEGIN SELECT RAISE(ABORT, 'simulated target failure'); END;"
        )
        conn.commit()
        conn.close()

        result = _invoke(target, *_range(source))

        assert result.exit_code == 1, result.output
        assert "salvage-observations stopped: simulated target failure" in result.output
        assert "finished with" not in result.output

    def test_a_dry_run_says_so_and_writes_nothing(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])

        result = _invoke(target, *_range(source), "--dry-run")

        assert result.exit_code == 0, result.output
        assert hours_held(target) == {}
        assert "[DRY RUN] No data written." in result.output
        assert f"{day(0).isoformat()}  would copy 1 hour" in result.output

    def test_a_dry_run_that_lists_an_hour_to_review_exits_one(self, pair):
        source, target = pair
        add_rows(source, hour_key(0, 5), [100.0, 101.0])        # no capture on record
        add_capture(source, hour_key(0, 6), [100.0, 101.0])

        result = _invoke(target, *_range(source), "--dry-run")

        assert result.exit_code == 1, result.output
        assert "dry run found 1 hour to review" in result.output
        assert "[DRY RUN] No data written." in result.output
        assert hours_held(target) == {}

    def test_the_summary_counts_the_hours_read(self, pair):
        source, target = pair
        key = hour_key(0, 5)
        add_ledger(source, key, count=2)
        add_rows(source, key, [100.0, 101.0], item_id=9999)   # every row is refused

        result = _invoke(target, *_range(source))

        assert "Hours compared   : 1 of 1 read" in result.output
        assert result.exit_code == 1, result.output

    def test_a_stopped_run_prints_the_rows_it_left(self, pair, monkeypatch):
        from wow_forecaster.pipeline.normalize import NormalizeStage

        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])

        def no_normalize(self, **kwargs):
            raise RuntimeError("normalize is down")

        monkeypatch.setattr(NormalizeStage, "run", no_normalize)

        result = _invoke(target, *_range(source))

        assert "Unprocessed left : 2 rows" in result.output
        assert "salvage-observations stopped: normalize is down" in result.output
        assert result.exit_code == 1, result.output

    def test_a_count_that_cannot_be_read_is_printed_as_not_read(self, pair, monkeypatch):
        from wow_forecaster.pipeline import salvage_stage
        from wow_forecaster.pipeline.normalize import NormalizeStage

        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])

        def no_normalize(self, **kwargs):
            raise RuntimeError("normalize is down")

        def no_count(self):
            raise sqlite3.DatabaseError("database disk image is malformed")

        monkeypatch.setattr(NormalizeStage, "run", no_normalize)
        monkeypatch.setattr(salvage_stage.SalvageObservationsStage, "_read_leftovers", no_count)

        result = _invoke(target, *_range(source))

        assert "Unprocessed left : not read" in result.output
        assert "Unprocessed left : 0" not in result.output
        assert "salvage-observations stopped: normalize is down" in result.output

    def test_a_dry_run_that_fails_reads_as_stopped(self, pair):
        source, target = pair
        add_capture(source, hour_key(0, 5), [100.0, 101.0])
        garble_index_root_page(target, "idx_obs_raw_observed")

        result = _invoke(target, *_range(source), "--dry-run")

        assert result.exit_code == 1, result.output
        assert "salvage-observations stopped: database disk image is malformed" in result.output
        assert "[DRY RUN] No data written." in result.output

    def test_a_thin_rollup_is_named_on_its_date(self, pair):
        source, target = pair
        add_history(target, 0, [100.0])
        add_capture(source, hour_key(0, 5), [100.0 + n / 100 for n in range(200)])

        result = _invoke(target, *_range(source))

        assert "not skipped: its rollup holds 1 row against 200 on record" in result.output
        assert hours_held(target) == {hour_key(0, 5): 200}

    def test_rows_dropped_after_copy_are_listed(self, pair):
        source, target = pair
        key = hour_key(0, 5)
        add_capture(source, key, [100.0, 101.0])
        add_rows(target, key, [100.0, 101.0])
        add_damaged_row(target, key, faction="neutrah")

        result = _invoke(target, *_range(source))

        assert "dropped after copy 1 (unknown faction 1)" in result.output
        assert "salvage-observations finished with 1 row dropped after copy" in result.output
        assert result.exit_code == 1, result.output

    def test_since_standing_in_is_said_under_the_range(self, pair):
        source, target = pair
        add_ledger(source, hour_key(0, 7), count=4)

        result = _invoke(target, *_range(source))

        assert "--since is taken as the start" in result.output
        assert f"    {hour_key(0, 7)} missing | count on record 4" in result.output
        assert result.exit_code == 1, result.output

    def test_limit_days_reports_the_dates_left(self, pair):
        source, target = pair
        for offset in (0, 1, 2):
            add_capture(source, hour_key(offset, 5), [100.0, 101.0])

        result = _invoke(target, *_range(source, days=3), "--limit-days", "1")

        assert result.exit_code == 0, result.output
        assert sorted(hours_held(target)) == [hour_key(0, 5)]
        assert "2 dates remain" in result.output
