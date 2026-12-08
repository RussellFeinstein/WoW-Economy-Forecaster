"""CLI tests for ``sync-snapshots`` (issue #43).

The drain itself is covered in ``tests/test_ingestion/test_cloud_sync.py``.
These tests pin the command surface: argument validation, what the operator
sees, and the exit codes downstream scheduling depends on.
"""

from __future__ import annotations

from typer.testing import CliRunner

from wow_forecaster.cli import app
from wow_forecaster.ingestion.cloud_sync import SkipCounts, SyncResult

runner = CliRunner()


def _patch_sync(monkeypatch, result: SyncResult) -> dict:
    """Replace the stage entry point; return the kwargs it was called with."""
    captured: dict = {}

    def fake_sync(config, **kwargs):
        captured.update(kwargs)
        return result

    monkeypatch.setattr(
        "wow_forecaster.pipeline.sync_stage.sync_snapshots", fake_sync
    )
    return captured


class TestArgumentHandling:
    def test_help_exits_zero(self):
        result = runner.invoke(app, ["sync-snapshots", "--help"])
        assert result.exit_code == 0, result.output
        # "Usage:" only, matching test_cli_smoke.py: rich wraps and colorizes
        # the options table, so option names are not reliably contiguous in
        # `result.output` at the CI runner's terminal width.
        assert "Usage:" in result.output

    def test_rejects_a_malformed_since_date(self):
        result = runner.invoke(app, ["sync-snapshots", "--since", "23-07-2026"])
        assert result.exit_code == 1
        assert "--since must be YYYY-MM-DD" in result.output

    def test_parses_a_valid_since_date(self, monkeypatch):
        captured = _patch_sync(monkeypatch, SyncResult(dry_run=True))
        result = runner.invoke(app, ["sync-snapshots", "--since", "2026-07-20", "--dry-run"])
        assert result.exit_code == 0
        assert captured["since"].date().isoformat() == "2026-07-20"

    def test_passes_limit_through(self, monkeypatch):
        captured = _patch_sync(monkeypatch, SyncResult(dry_run=True))
        runner.invoke(app, ["sync-snapshots", "--limit", "0", "--dry-run"])
        assert captured["limit"] == 0


class TestMissingCredentials:
    def test_exits_one_and_names_the_missing_variables(self, monkeypatch, tmp_path):
        from wow_forecaster.ingestion.cloud_sync import REQUIRED_ENV

        # load_config() re-reads the repo's real .env mid-invocation, which
        # would refill the deleted variables on a machine with credentials and
        # then hit the real bucket from a unit test (issue #97).
        monkeypatch.setattr(
            "wow_forecaster.config.load_dotenv", lambda *args, **kwargs: None
        )
        for name in REQUIRED_ENV:
            monkeypatch.delenv(name, raising=False)
        # This is the one test in the file that does not stub the stage, so the
        # real SyncSnapshotsStage runs and PipelineStage.run() persists its
        # failure.  Without the db_path override that row lands in the
        # production database (issue #113).  The file needs no schema:
        # _persist_run() logs and swallows persistence errors.
        result = runner.invoke(
            app,
            ["sync-snapshots", "--dry-run"],
            env={"WOW_FORECASTER_DB_PATH": str(tmp_path / "unused.db")},
        )
        assert result.exit_code == 1
        assert "SNAPSHOT_S3_ENDPOINT" in result.output


class TestOutput:
    def test_dry_run_says_nothing_was_written(self, monkeypatch):
        _patch_sync(
            monkeypatch,
            SyncResult(listed=5, selected=2, dry_run=True, skips=SkipCounts(hour_covered=3)),
        )
        result = runner.invoke(app, ["sync-snapshots", "--dry-run"])
        assert result.exit_code == 0
        assert "nothing was written" in result.output
        assert "hour_covered=3" in result.output

    def test_success_reports_counts(self, monkeypatch):
        _patch_sync(
            monkeypatch,
            SyncResult(
                listed=4,
                selected=2,
                ingested=2,
                observations_inserted=500_000,
                normalized_rows=500_000,
                dates_touched=["2026-07-23"],
            ),
        )
        result = runner.invoke(app, ["sync-snapshots"])
        assert result.exit_code == 0
        assert "500,000" in result.output
        assert "2026-07-23" in result.output
        assert "[OK] sync-snapshots complete." in result.output

    def test_reports_unknown_items_when_any_were_skipped(self, monkeypatch):
        _patch_sync(
            monkeypatch,
            SyncResult(ingested=1, observations_inserted=10, items_skipped_fk=7),
        )
        result = runner.invoke(app, ["sync-snapshots"])
        assert "Unknown items" in result.output
        assert "bootstrap-items" in result.output

    def test_reports_a_capped_run_rather_than_looking_complete(self, monkeypatch):
        _patch_sync(
            monkeypatch,
            SyncResult(
                ingested=96,
                observations_inserted=1,
                truncated=True,
                skips=SkipCounts(over_limit=12),
            ),
        )
        result = runner.invoke(app, ["sync-snapshots"])
        assert result.exit_code == 0
        assert "12 more objects waiting" in result.output

    # Issue #179.  Each line is matched whole: a date alone is in several lines.

    def test_ingested_and_rolled_up_dates_have_their_own_lines(self, monkeypatch):
        _patch_sync(
            monkeypatch,
            SyncResult(
                ingested=2,
                observations_inserted=10,
                normalized_rows=10,
                dates_touched=["2026-07-22", "2026-07-23"],
                dates_rolled_up=["2026-07-23"],
                dates_not_rolled_up=[("us", "2026-07-22", "would shrink", 5, 105)],
            ),
        )
        result = runner.invoke(app, ["sync-snapshots"])
        lines = result.output.splitlines()
        assert "  Dates rolled up  : 2026-07-23" in lines
        assert "  Dates ingested   : 2026-07-22, 2026-07-23" in lines
        assert (
            "  Not rolled up    : 2026-07-22 (us) would shrink, "
            "5 normalized against 105 rolled up"
        ) in lines
        # A date left alone is reported, not failed.
        assert result.exit_code == 0
        assert "[OK] sync-snapshots complete." in lines

    def test_ingested_dates_with_nothing_rolled_up_print_no_rolled_up_line(
        self, monkeypatch
    ):
        _patch_sync(
            monkeypatch,
            SyncResult(ingested=1, observations_inserted=5, dates_touched=["2026-07-23"]),
        )
        result = runner.invoke(app, ["sync-snapshots"])
        assert "Dates rolled up" not in result.output
        assert "  Dates ingested   : 2026-07-23" in result.output.splitlines()
        assert result.exit_code == 0

    def test_a_failed_normalize_prints_what_is_waiting_and_no_rolled_up_dates(
        self, monkeypatch
    ):
        _patch_sync(
            monkeypatch,
            SyncResult(
                ingested=1,
                observations_inserted=5,
                normalized_rows=2,
                dates_touched=["2026-07-23"],
                failures=[("normalize", "boom")],
                rows_waiting=1234,
                rows_waiting_dates=["2026-07-22", "2026-07-23"],
            ),
        )
        result = runner.invoke(app, ["sync-snapshots"])
        lines = result.output.splitlines()
        assert "Dates rolled up" not in result.output
        assert "  Dates ingested   : 2026-07-23" in lines
        assert (
            "  Not normalized   : 1,234 raw rows waiting, 2026-07-22 to 2026-07-23"
        ) in lines
        assert result.exit_code == 1

    def test_a_waiting_count_that_could_not_be_read_is_printed_as_not_read(
        self, monkeypatch
    ):
        _patch_sync(
            monkeypatch,
            SyncResult(failures=[("normalize", "boom")], rows_waiting=None),
        )
        result = runner.invoke(app, ["sync-snapshots"])
        assert "  Not normalized   : not read" in result.output.splitlines()
        assert result.exit_code == 1

    def test_a_call_held_back_by_waiting_rows_says_it_ingested_nothing(self, monkeypatch):
        _patch_sync(
            monkeypatch,
            SyncResult(
                selected=24,
                ingest_skipped=True,
                failures=[("normalize", "boom")],
                rows_waiting=7,
                rows_waiting_dates=["2026-07-22"],
            ),
        )
        result = runner.invoke(app, ["sync-snapshots"])
        lines = result.output.splitlines()
        assert (
            "  Ingest           : skipped, rows an earlier call left could not be normalized"
        ) in lines
        assert "  Not normalized   : 7 raw rows waiting, 2026-07-22 to 2026-07-22" in lines
        assert result.exit_code == 1

    def test_a_realm_outside_the_config_is_named(self, monkeypatch):
        _patch_sync(
            monkeypatch,
            SyncResult(ingested=1, observations_inserted=5, other_realms=["eu"]),
        )
        result = runner.invoke(app, ["sync-snapshots"])
        assert (
            "  Other realms     : eu (ingested, not rolled up: not in the config)"
        ) in result.output.splitlines()
        assert result.exit_code == 0

    def test_dry_run_lists_what_a_real_run_would_roll_up_and_normalize(self, monkeypatch):
        _patch_sync(
            monkeypatch,
            SyncResult(
                listed=3,
                selected=1,
                dry_run=True,
                dates_would_roll_up=["2026-07-22", "2026-07-23"],
                dates_not_rolled_up=[("us", "2026-07-21", "would shrink", 5, 105)],
                rows_waiting=1234,
                rows_waiting_dates=["2026-07-22", "2026-07-23"],
            ),
        )
        result = runner.invoke(app, ["sync-snapshots", "--dry-run"])
        lines = result.output.splitlines()
        assert "  Would roll up    : 2026-07-22, 2026-07-23" in lines
        assert (
            "  Not rolled up    : 2026-07-21 (us) would shrink, "
            "5 normalized against 105 rolled up"
        ) in lines
        assert (
            "  Not normalized   : 1,234 raw rows waiting, 2026-07-22 to 2026-07-23"
        ) in lines
        assert result.exit_code == 0

    def test_dry_run_with_nothing_owed_prints_none_of_the_lines(self, monkeypatch):
        _patch_sync(monkeypatch, SyncResult(listed=3, selected=0, dry_run=True))
        result = runner.invoke(app, ["sync-snapshots", "--dry-run"])
        assert "Would roll up" not in result.output
        assert "Not rolled up" not in result.output
        assert "Not normalized" not in result.output
        assert result.exit_code == 0


class TestFailureExitCode:
    def test_exits_one_when_any_object_failed(self, monkeypatch):
        _patch_sync(
            monkeypatch,
            SyncResult(
                ingested=1,
                observations_inserted=10,
                failures=[("blizzard_api/2026/07/23/x.json.gz", "not valid gzip")],
            ),
        )
        result = runner.invoke(app, ["sync-snapshots"])
        assert result.exit_code == 1
        assert "not valid gzip" in result.output
        assert "retried on the next run" in result.output

    def test_exits_one_when_the_stage_raises(self, monkeypatch):
        def boom(config, **kwargs):
            raise RuntimeError("bucket unreachable")

        monkeypatch.setattr(
            "wow_forecaster.pipeline.sync_stage.sync_snapshots", boom
        )
        result = runner.invoke(app, ["sync-snapshots"])
        assert result.exit_code == 1
        assert "bucket unreachable" in result.output
