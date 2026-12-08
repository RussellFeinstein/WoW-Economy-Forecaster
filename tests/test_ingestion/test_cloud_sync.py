"""Tests for the cloud snapshot catch-up path (issue #43).

Covers the pure selection rules in ``wow_forecaster.ingestion.cloud_sync``, the
S3 access helpers, the write lock, and an end-to-end drain through
``SyncSnapshotsStage`` into rollup rows.

Date anchors are pinned at a fixed midday UTC value rather than derived from the
wall clock: half-day offsets from a wall-clock anchor land on the previous UTC
date whenever the suite runs before noon, which has produced phantom-gap flakes
in this repo before.
"""

from __future__ import annotations

import gzip
import inspect
import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from wow_forecaster.config import (
    AppConfig,
    CloudSyncConfig,
    DatabaseConfig,
    DataConfig,
    PipelineConfig,
)
from wow_forecaster.db.schema import apply_schema
from wow_forecaster.ingestion import cloud_fetch, cloud_sync
from wow_forecaster.ingestion.cloud_sync import (
    hourly_lock,
    local_path_for_key,
    select_objects_to_ingest,
)

# Midday anchor: hour arithmetic below never crosses a UTC date boundary by accident.
NOW = datetime(2026, 7, 23, 12, 0, 0)
RAW_DIR = "data/raw"
RETENTION_CUTOFF = NOW - timedelta(days=30)


def _key(moment: datetime, region: str = "us") -> str:
    """Build a bucket key the way cloud_fetch does, from a naive UTC moment."""
    return cloud_fetch.build_object_key(region, moment.replace(tzinfo=UTC))


def _at(hours_ago: float, minute: int = 16) -> datetime:
    """A capture timestamp N hours before NOW, at a given minute past the hour."""
    base = (NOW - timedelta(hours=hours_ago)).replace(minute=minute, second=0, microsecond=0)
    return base


def _select(keys, **overrides):
    kwargs = {
        "raw_dir": RAW_DIR,
        "already_ingested": set(),
        "hours_covered": set(),
        "retention_cutoff": RETENTION_CUTOFF,
        "max_objects": None,
    }
    kwargs.update(overrides)
    return select_objects_to_ingest(keys, **kwargs)


# ── Key and path mapping ──────────────────────────────────────────────────────


class TestLocalPathForKey:
    def test_inverts_build_object_key(self):
        moment = datetime(2026, 7, 23, 4, 16, 5)
        key = _key(moment)
        expected = Path(RAW_DIR) / "snapshots" / "blizzard_api" / "2026" / "07" / "23" / (
            "commodities_us_20260723T041605Z.json"
        )
        assert local_path_for_key(RAW_DIR, key) == expected

    def test_matches_build_snapshot_path_exactly(self):
        """The catch-up path must write where the live path would have written."""
        from wow_forecaster.ingestion.snapshot import build_snapshot_path

        moment = datetime(2026, 7, 23, 4, 16, 5)
        live = build_snapshot_path(
            RAW_DIR, "blizzard_api", "commodities_us", moment.replace(tzinfo=UTC)
        )
        assert local_path_for_key(RAW_DIR, _key(moment)) == live

    def test_key_without_gz_suffix_is_handled(self):
        key = "blizzard_api/2026/07/23/commodities_us_20260723T041605Z.json"
        assert local_path_for_key(RAW_DIR, key).name.endswith(".json")


# ── Selection rules ───────────────────────────────────────────────────────────


class TestSelectObjectsToIngest:
    def test_empty_input_selects_nothing(self):
        selected, skips = _select([])
        assert selected == []
        assert skips.total() == 0

    def test_returns_oldest_first(self):
        keys = [_key(_at(1)), _key(_at(5)), _key(_at(3))]
        selected, _ = _select(keys)
        assert [o.captured_at for o in selected] == [
            _at(5), _at(3), _at(1),
        ]

    def test_unparseable_keys_are_ignored(self):
        keys = [_key(_at(1)), "blizzard_api/2026/07/23/not-a-snapshot.txt"]
        selected, skips = _select(keys)
        assert len(selected) == 1
        assert skips.unparseable_key == 1

    def test_drops_captures_beyond_the_retention_cutoff(self):
        old = NOW - timedelta(days=31)
        keys = [_key(old), _key(_at(1))]
        selected, skips = _select(keys)
        assert [o.captured_at for o in selected] == [_at(1)]
        assert skips.beyond_retention == 1

    def test_skips_objects_already_ingested(self):
        fresh, done = _at(1), _at(2)
        keys = [_key(fresh), _key(done)]
        already = {str(local_path_for_key(RAW_DIR, _key(done)))}
        selected, skips = _select(keys, already_ingested=already)
        assert [o.captured_at for o in selected] == [fresh]
        assert skips.already_ingested == 1

    def test_skips_hours_already_covered_locally(self):
        """The desktop and the cloud fetch the same AH snapshot; one per hour."""
        covered_hour = _at(2).replace(minute=0)
        keys = [_key(_at(1)), _key(_at(2))]
        selected, skips = _select(keys, hours_covered={covered_hour})
        assert [o.captured_at for o in selected] == [_at(1)]
        assert skips.hour_covered == 1

    def test_keeps_only_the_earliest_object_per_hour(self):
        """The bucket holds :06, :16 and :46 captures; one hour means one row."""
        keys = [
            _key(_at(1, minute=46)),
            _key(_at(1, minute=6)),
            _key(_at(1, minute=16)),
        ]
        selected, skips = _select(keys)
        assert len(selected) == 1
        assert selected[0].captured_at.minute == 6
        assert skips.duplicate_hour == 2

    def test_duplicate_collapse_is_order_independent(self):
        forward = [_key(_at(1, minute=6)), _key(_at(1, minute=46))]
        reverse = list(reversed(forward))
        assert _select(forward)[0][0].key == _select(reverse)[0][0].key

    def test_truncates_to_max_objects_and_reports_the_remainder(self):
        keys = [_key(_at(h)) for h in range(1, 6)]
        selected, skips = _select(keys, max_objects=2)
        assert len(selected) == 2
        assert skips.over_limit == 3
        # Oldest first, so the cap takes the oldest two and leaves the rest for
        # the next run rather than dropping the tail of the backlog.
        assert [o.captured_at for o in selected] == [_at(5), _at(4)]

    def test_max_objects_none_means_no_cap(self):
        keys = [_key(_at(h)) for h in range(1, 6)]
        selected, skips = _select(keys, max_objects=None)
        assert len(selected) == 5
        assert skips.over_limit == 0

    def test_filters_compose(self):
        old = NOW - timedelta(days=31)
        done = _at(2)
        covered = _at(3)
        keys = [
            _key(old),
            _key(done),
            _key(covered),
            _key(_at(1, minute=16)),
            _key(_at(1, minute=46)),
        ]
        selected, skips = _select(
            keys,
            already_ingested={str(local_path_for_key(RAW_DIR, _key(done)))},
            hours_covered={covered.replace(minute=0)},
        )
        assert [o.captured_at for o in selected] == [_at(1, minute=16)]
        assert (skips.beyond_retention, skips.already_ingested) == (1, 1)
        assert (skips.hour_covered, skips.duplicate_hour) == (1, 1)

    def test_captured_at_is_naive_for_database_comparison(self):
        selected, _ = _select([_key(_at(1))])
        assert selected[0].captured_at.tzinfo is None


class TestSkipCounts:
    def test_summary_omits_zero_reasons(self):
        _, skips = _select([_key(_at(1))])
        assert skips.summary() == "none"

    def test_summary_lists_only_nonzero_reasons(self):
        _, skips = _select([_key(NOW - timedelta(days=31))])
        assert skips.summary() == "beyond_retention=1"


# ── S3 helpers ────────────────────────────────────────────────────────────────


class StubS3:
    """Serves canned list and get results; records what was asked for."""

    def __init__(self, objects: dict[str, bytes] | None = None, pages: int = 1) -> None:
        self.objects = dict(objects or {})
        self.pages = pages
        self.list_prefixes: list[str] = []
        self.get_keys: list[str] = []
        self._page_state: dict[str, int] = {}

    def list_objects_v2(self, **kwargs) -> dict:
        prefix = kwargs["Prefix"]
        self.list_prefixes.append(prefix)
        matches = sorted(k for k in self.objects if k.startswith(prefix))
        if self.pages == 1:
            return {"Contents": [{"Key": k} for k in matches]} if matches else {}
        # Split matches across `pages` responses to exercise pagination.
        page = self._page_state.get(prefix, 0)
        chunk = matches[page::self.pages]
        self._page_state[prefix] = page + 1
        truncated = page + 1 < self.pages
        resp: dict = {"Contents": [{"Key": k} for k in chunk]}
        if truncated:
            resp["IsTruncated"] = True
            resp["NextContinuationToken"] = f"token-{page}"
        return resp

    def get_object(self, **kwargs) -> dict:
        key = kwargs["Key"]
        self.get_keys.append(key)
        if key not in self.objects:
            raise KeyError(key)
        return {"Body": _Body(self.objects[key])}


class _Body:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


def _envelope_bytes(records: list[dict], *, gzipped: bool = True) -> bytes:
    envelope = {
        "_meta": {"source": "blizzard_api", "fetcher": "cloud", "written_at": "x"},
        "data": records,
    }
    raw = json.dumps(envelope, indent=2).encode("utf-8")
    return gzip.compress(raw) if gzipped else raw


def _record(item_id: int, unit_price: int = 1_000, realm: str = "us") -> dict:
    return {
        "item_id": item_id,
        "realm_slug": realm,
        "buyout": 0,
        "bid": 0,
        "unit_price": unit_price,
        "quantity": 5,
        "time_left": "VERY_LONG",
    }


class TestListObjectsSince:
    def test_walks_one_prefix_per_day_inclusive(self):
        stub = StubS3()
        cloud_sync.list_objects_since(
            stub, "bucket", NOW - timedelta(days=2), NOW
        )
        assert stub.list_prefixes == [
            "blizzard_api/2026/07/21/",
            "blizzard_api/2026/07/22/",
            "blizzard_api/2026/07/23/",
        ]

    def test_spans_a_month_boundary(self):
        stub = StubS3()
        start = datetime(2026, 6, 29, 12, 0)
        end = datetime(2026, 7, 1, 12, 0)
        cloud_sync.list_objects_since(stub, "bucket", start, end)
        assert stub.list_prefixes == [
            "blizzard_api/2026/06/29/",
            "blizzard_api/2026/06/30/",
            "blizzard_api/2026/07/01/",
        ]

    def test_returns_every_key_under_the_prefixes(self):
        keys = [_key(_at(1)), _key(_at(26))]
        stub = StubS3({k: b"" for k in keys})
        found = cloud_sync.list_objects_since(stub, "bucket", NOW - timedelta(days=2), NOW)
        assert sorted(found) == sorted(keys)

    def test_follows_pagination_to_the_end(self):
        """A truncated listing would read exactly like a quiet day."""
        keys = [_key(_at(h)) for h in range(1, 7)]
        stub = StubS3({k: b"" for k in keys}, pages=3)
        found = cloud_sync.list_objects_since(stub, "bucket", NOW, NOW)
        assert sorted(found) == sorted(keys)


class TestDownloadSnapshot:
    def test_returns_envelope_and_raw_bytes(self):
        key = _key(_at(1))
        raw = _envelope_bytes([_record(1)], gzipped=False)
        stub = StubS3({key: gzip.compress(raw)})
        envelope, returned = cloud_sync.download_snapshot(stub, "bucket", key)
        assert envelope["data"] == [_record(1)]
        assert returned == raw

    def test_rejects_bad_gzip(self):
        key = _key(_at(1))
        stub = StubS3({key: b"not gzip at all"})
        with pytest.raises(ValueError, match="not valid gzip"):
            cloud_sync.download_snapshot(stub, "bucket", key)

    def test_rejects_bad_json(self):
        key = _key(_at(1))
        stub = StubS3({key: gzip.compress(b"{not json")})
        with pytest.raises(ValueError, match="not valid JSON"):
            cloud_sync.download_snapshot(stub, "bucket", key)

    def test_rejects_envelope_without_data_section(self):
        key = _key(_at(1))
        stub = StubS3({key: gzip.compress(json.dumps({"_meta": {}}).encode())})
        with pytest.raises(ValueError, match="missing the 'data' envelope"):
            cloud_sync.download_snapshot(stub, "bucket", key)

    def test_rejects_data_that_is_not_a_list(self):
        key = _key(_at(1))
        payload = json.dumps({"_meta": {}, "data": {"nope": 1}}).encode()
        stub = StubS3({key: gzip.compress(payload)})
        with pytest.raises(ValueError, match="'data' is not a list"):
            cloud_sync.download_snapshot(stub, "bucket", key)


class TestResolveS3Env:
    def test_names_every_missing_variable(self, monkeypatch):
        for name in cloud_sync.REQUIRED_ENV:
            monkeypatch.delenv(name, raising=False)
        with pytest.raises(RuntimeError) as exc:
            cloud_sync.resolve_s3_env()
        for name in cloud_sync.REQUIRED_ENV:
            assert name in str(exc.value)

    def test_returns_values_with_default_region(self, monkeypatch):
        for name in cloud_sync.REQUIRED_ENV:
            monkeypatch.setenv(name, f"value-for-{name}")
        monkeypatch.delenv("SNAPSHOT_S3_REGION", raising=False)
        env = cloud_sync.resolve_s3_env()
        assert env["region"] == "auto"
        assert env["bucket"] == "value-for-SNAPSHOT_S3_BUCKET"


# ── Write lock ────────────────────────────────────────────────────────────────


class TestHourlyLock:
    def test_creates_and_removes_the_lock(self, tmp_path):
        lock = tmp_path / ".hourly.lock"
        with hourly_lock(lock):
            assert lock.exists()
        assert not lock.exists()

    def test_creates_the_parent_directory(self, tmp_path):
        lock = tmp_path / "db" / ".hourly.lock"
        with hourly_lock(lock):
            assert lock.exists()

    def test_takes_over_a_stale_lock(self, tmp_path):
        lock = tmp_path / ".hourly.lock"
        lock.write_text("leaked by a crashed run")
        old = time.time() - (200 * 60)
        import os

        os.utime(lock, (old, old))
        with hourly_lock(lock, stale_minutes=180, wait_seconds=0):
            assert lock.exists()
        assert not lock.exists()

    def test_fails_loudly_when_held_by_a_live_run(self, tmp_path):
        """A quiet skip would leave a whole night unrecovered."""
        lock = tmp_path / ".hourly.lock"
        lock.write_text("hourly run in progress")
        with pytest.raises(TimeoutError, match="held by another run"):
            with hourly_lock(lock, wait_seconds=0, poll_seconds=0):
                pass
        # The other run's lock survives: we never took it, so we never drop it.
        assert lock.exists()

    def test_releases_the_lock_when_the_body_raises(self, tmp_path):
        lock = tmp_path / ".hourly.lock"
        with pytest.raises(RuntimeError):
            with hourly_lock(lock):
                raise RuntimeError("boom")
        assert not lock.exists()


# ── End-to-end drain ──────────────────────────────────────────────────────────


def _make_db(tmp_path: Path, item_ids: list[int]) -> str:
    db_file = str(tmp_path / "sync.db")
    conn = sqlite3.connect(db_file)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        apply_schema(conn)
        conn.execute(
            "INSERT OR IGNORE INTO item_categories (slug, display_name, archetype_tag) "
            "VALUES ('test.cat', 'Test', 'test');"
        )
        cat_id = conn.execute(
            "SELECT category_id FROM item_categories WHERE slug='test.cat';"
        ).fetchone()[0]
        for item_id in item_ids:
            conn.execute(
                "INSERT OR IGNORE INTO items "
                "(item_id, name, category_id, expansion_slug, quality) "
                "VALUES (?, ?, ?, 'midnight', 'common');",
                (item_id, f"Item {item_id}", cat_id),
            )
        conn.commit()
    finally:
        conn.close()
    return db_file


def _make_config(
    tmp_path: Path, db_file: str, *, normalize_batch_size: int = 100, **cloud_overrides
) -> AppConfig:
    return AppConfig(
        database=DatabaseConfig(db_path=db_file),
        data=DataConfig(
            raw_dir=str(tmp_path / "raw"),
            processed_dir=str(tmp_path / "processed"),
        ),
        pipeline=PipelineConfig(normalize_batch_size=normalize_batch_size),
        cloud_sync=CloudSyncConfig(**cloud_overrides),
    )


ENV = {
    "endpoint": "https://example.r2.cloudflarestorage.com",
    "bucket": "test-bucket",
    "access_key": "unused-in-tests",
    "secret_key": "unused-in-tests",
    "region": "auto",
}


def _run_sync(config, stub, db_file, **kwargs):
    from wow_forecaster.pipeline.sync_stage import sync_snapshots

    return sync_snapshots(
        config, db_path=db_file, now=NOW, s3=stub, env=ENV, **kwargs
    )


class TestSyncSnapshotsStage:
    @pytest.fixture
    def two_objects(self, tmp_path):
        db_file = _make_db(tmp_path, [190_001, 190_002])
        config = _make_config(tmp_path, db_file)
        first, second = _at(3), _at(2)
        stub = StubS3({
            _key(first): _envelope_bytes([_record(190_001), _record(190_002, 2_000)]),
            _key(second): _envelope_bytes([_record(190_001, 1_500)]),
        })
        return config, stub, db_file, (first, second)

    def test_ingests_both_objects_through_to_rollup_rows(self, two_objects):
        config, stub, db_file, (first, second) = two_objects
        result = _run_sync(config, stub, db_file)

        assert result.ingested == 2
        assert result.observations_inserted == 3
        assert result.failures == []
        assert result.normalized_rows == 3

        conn = sqlite3.connect(db_file)
        try:
            conn.row_factory = sqlite3.Row
            raw = conn.execute(
                "SELECT COUNT(*) AS n FROM market_observations_raw;"
            ).fetchone()["n"]
            norm = conn.execute(
                "SELECT COUNT(*) AS n FROM market_observations_normalized;"
            ).fetchone()["n"]
            rollup = conn.execute(
                "SELECT COUNT(*) AS n FROM daily_rollup_item;"
            ).fetchone()["n"]
        finally:
            conn.close()

        assert (raw, norm) == (3, 3)
        assert rollup > 0
        assert result.dates_touched == [first.date().isoformat()]

    def test_writes_snapshots_where_the_live_path_would_have(self, two_objects):
        config, stub, db_file, (first, _) = two_objects
        _run_sync(config, stub, db_file)
        expected = local_path_for_key(config.data.raw_dir, _key(first))
        assert expected.exists()
        # Written verbatim: the cloud _meta block survives, so provenance shows
        # the snapshot came from the cloud fetcher rather than a live fetch.
        envelope = json.loads(expected.read_text(encoding="utf-8"))
        assert envelope["_meta"]["fetcher"] == "cloud"

    def test_records_the_bucket_key_as_the_endpoint(self, two_objects):
        config, stub, db_file, (first, _) = two_objects
        _run_sync(config, stub, db_file)
        conn = sqlite3.connect(db_file)
        try:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT endpoint, snapshot_path, record_count FROM ingestion_snapshots "
                "ORDER BY fetched_at LIMIT 1;"
            ).fetchone()
        finally:
            conn.close()
        assert row["endpoint"] == f"r2://test-bucket/{_key(first)}"
        assert row["snapshot_path"].endswith(".json")
        assert row["record_count"] == 2

    def test_second_run_is_a_no_op(self, two_objects):
        config, stub, db_file, _ = two_objects
        _run_sync(config, stub, db_file)
        again = _run_sync(config, stub, db_file)

        assert again.ingested == 0
        assert again.observations_inserted == 0
        assert again.skips.total() == 2

        conn = sqlite3.connect(db_file)
        try:
            n = conn.execute(
                "SELECT COUNT(*) AS n FROM market_observations_raw;"
            ).fetchone()[0]
        finally:
            conn.close()
        assert n == 3

    def test_dry_run_writes_nothing(self, two_objects):
        config, stub, db_file, _ = two_objects
        result = _run_sync(config, stub, db_file, dry_run=True)

        assert result.dry_run is True
        assert result.selected == 2
        assert result.ingested == 0
        assert stub.get_keys == []

        conn = sqlite3.connect(db_file)
        try:
            n = conn.execute(
                "SELECT COUNT(*) AS n FROM market_observations_raw;"
            ).fetchone()[0]
        finally:
            conn.close()
        assert n == 0

    def test_one_corrupt_object_does_not_abandon_the_rest(self, tmp_path):
        db_file = _make_db(tmp_path, [190_001])
        config = _make_config(tmp_path, db_file)
        good, bad = _at(3), _at(2)
        stub = StubS3({
            _key(good): _envelope_bytes([_record(190_001)]),
            _key(bad): b"corrupt, not gzip",
        })
        result = _run_sync(config, stub, db_file)

        assert result.ingested == 1
        assert result.observations_inserted == 1
        assert len(result.failures) == 1
        assert result.failures[0][0] == _key(bad)

    def test_a_failed_object_is_retried_on_the_next_run(self, tmp_path):
        db_file = _make_db(tmp_path, [190_001])
        config = _make_config(tmp_path, db_file)
        broken = _at(2)
        stub = StubS3({_key(broken): b"corrupt, not gzip"})
        assert _run_sync(config, stub, db_file).failures

        # Repaired in the bucket; the next run must pick it up rather than treat
        # it as already ingested.
        stub.objects[_key(broken)] = _envelope_bytes([_record(190_001)])
        result = _run_sync(config, stub, db_file)
        assert result.ingested == 1
        assert result.observations_inserted == 1

    def test_skips_an_hour_the_local_pipeline_already_covered(self, tmp_path):
        db_file = _make_db(tmp_path, [190_001])
        config = _make_config(tmp_path, db_file)
        covered = _at(2)
        conn = sqlite3.connect(db_file)
        try:
            conn.execute(
                "INSERT INTO market_observations_raw "
                "(item_id, realm_slug, faction, observed_at, source) "
                "VALUES (190001, 'us', 'neutral', ?, 'blizzard_api');",
                (covered.replace(minute=16, second=30).isoformat(),),
            )
            conn.commit()
        finally:
            conn.close()

        stub = StubS3({_key(covered): _envelope_bytes([_record(190_001)])})
        result = _run_sync(config, stub, db_file)

        assert result.ingested == 0
        assert result.skips.hour_covered == 1

    def test_respects_the_configured_object_cap(self, tmp_path):
        db_file = _make_db(tmp_path, [190_001])
        config = _make_config(tmp_path, db_file, max_objects_per_run=1)
        stub = StubS3({
            _key(_at(3)): _envelope_bytes([_record(190_001)]),
            _key(_at(2)): _envelope_bytes([_record(190_001)]),
        })
        result = _run_sync(config, stub, db_file)

        assert result.ingested == 1
        assert result.truncated is True
        assert result.skips.over_limit == 1

    def test_limit_zero_overrides_the_cap(self, tmp_path):
        db_file = _make_db(tmp_path, [190_001])
        config = _make_config(tmp_path, db_file, max_objects_per_run=1)
        stub = StubS3({
            _key(_at(3)): _envelope_bytes([_record(190_001)]),
            _key(_at(2)): _envelope_bytes([_record(190_001)]),
        })
        result = _run_sync(config, stub, db_file, limit=0)

        assert result.ingested == 2
        assert result.truncated is False

    def test_since_is_clamped_to_the_retention_window(self, tmp_path):
        """Objects the pruner would delete on the next run are never ingested."""
        db_file = _make_db(tmp_path, [190_001])
        config = _make_config(tmp_path, db_file)
        ancient = NOW - timedelta(days=40)
        stub = StubS3({_key(ancient): _envelope_bytes([_record(190_001)])})
        result = _run_sync(config, stub, db_file, since=NOW - timedelta(days=45))

        assert result.ingested == 0
        # Clamped, so the ancient day prefix is never even listed.
        assert f"{ancient.strftime('%Y/%m/%d')}" not in " ".join(stub.list_prefixes)

    def test_unknown_items_are_counted_not_silently_dropped(self, tmp_path):
        db_file = _make_db(tmp_path, [190_001])
        config = _make_config(tmp_path, db_file)
        stub = StubS3({
            _key(_at(2)): _envelope_bytes([_record(190_001), _record(999_999)]),
        })
        result = _run_sync(config, stub, db_file)

        assert result.observations_inserted == 1
        assert result.items_skipped_fk == 1

    def test_records_a_run_metadata_row(self, two_objects):
        config, stub, db_file, _ = two_objects
        _run_sync(config, stub, db_file)
        conn = sqlite3.connect(db_file)
        try:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT pipeline_stage, status FROM run_metadata "
                "WHERE pipeline_stage = 'sync_snapshots';"
            ).fetchone()
        finally:
            conn.close()
        assert row is not None
        assert row["status"] == "success"

    def test_empty_bucket_is_a_clean_no_op(self, tmp_path):
        db_file = _make_db(tmp_path, [190_001])
        config = _make_config(tmp_path, db_file)
        result = _run_sync(config, StubS3(), db_file)

        assert (result.listed, result.selected, result.ingested) == (0, 0, 0)
        assert result.failures == []


# ── Naive-UTC clock normalization (issue #95) ─────────────────────────────────


class TestNaiveUtcClockNormalization:
    """Regressions for issue #95.

    Every other test in this file injects a naive ``now``, but the real default
    clock is the aware ``time_utils.utcnow()``, and the first run against the
    real bucket crashed before reaching S3.  These tests run the stage with the
    clock shapes production actually sees, so they use the wall clock on
    purpose; assertions stay date-boundary-proof (a one-hour-old capture inside
    a one-day window, nothing keyed to a specific UTC date).
    """

    def _sync(self, tmp_path, **kwargs):
        from wow_forecaster.pipeline.sync_stage import sync_snapshots

        db_file = _make_db(tmp_path, [190_001])
        config = _make_config(tmp_path, db_file)
        capture = (datetime.now(tz=UTC) - timedelta(hours=1)).replace(
            minute=16, second=0, microsecond=0, tzinfo=None
        )
        stub = StubS3({_key(capture): _envelope_bytes([_record(190_001)])})
        return sync_snapshots(
            config, db_path=db_file, s3=stub, env=ENV, dry_run=True, **kwargs
        )

    def test_default_clock_selects_with_no_since(self, tmp_path):
        """now=None resolves to the aware utcnow(); selection used to raise."""
        result = self._sync(tmp_path)
        assert result.selected == 1

    def test_default_clock_accepts_a_naive_cli_since(self, tmp_path):
        """The CLI parses --since as naive; max() against the cutoff used to raise."""
        since = datetime.now(tz=UTC).replace(tzinfo=None) - timedelta(days=1)
        result = self._sync(tmp_path, since=since)
        assert result.selected == 1

    def test_aware_since_is_normalized_to_naive_utc(self, tmp_path):
        since = datetime.now(tz=UTC) - timedelta(days=1)
        result = self._sync(tmp_path, since=since)
        assert result.selected == 1


# ── Dates owed a rollup (issue #179) ──────────────────────────────────────────

TODAY = NOW.date().isoformat()
YESTERDAY = (NOW - timedelta(days=1)).date().isoformat()

# A failure is a trigger, so the real statement fails inside the real stage and
# is rolled back the way a production failure would be.  Dropped before the
# next call.
_REFUSE_NORMALIZE = (
    "CREATE TRIGGER refuse_normalize BEFORE INSERT ON market_observations_normalized "
    "BEGIN SELECT RAISE(ABORT, 'normalize refused by the test'); END;"
)
_REFUSE_ROLLUP = (
    "CREATE TRIGGER refuse_rollup BEFORE INSERT ON daily_rollup_item "
    "BEGIN SELECT RAISE(ABORT, 'rollup refused by the test'); END;"
)
_UNPROCESSED = "SELECT COUNT(*) FROM market_observations_raw WHERE is_processed = 0;"
_NORMALIZED = "SELECT COUNT(*) FROM market_observations_normalized;"


def _sql(db_file: str, statement: str, params: tuple = ()) -> list[tuple]:
    conn = sqlite3.connect(db_file)
    try:
        rows = conn.execute(statement, params).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def _counts(db_file: str, obs_date: str, realm: str = "us") -> tuple[int, int]:
    """(normalized rows that count, rows the item rollup holds) for one date.

    Read with its own two statements and not through ``rollup_gap``, so these
    tests do not lean on the function the drain decides with.  Equal and above
    zero is a level date; a second number of zero is a date never rolled up.
    """
    normalized = _sql(
        db_file,
        "SELECT COUNT(*) FROM market_observations_normalized "
        "WHERE is_outlier = 0 AND realm_slug = ? AND substr(observed_at, 1, 10) = ?;",
        (realm, obs_date),
    )[0][0]
    rolled_up = _sql(
        db_file,
        "SELECT COALESCE(SUM(obs_count), 0) FROM daily_rollup_item "
        "WHERE realm_slug = ? AND obs_date = ?;",
        (realm, obs_date),
    )[0][0]
    return normalized, rolled_up


def _killed(self) -> bool:
    raise RuntimeError("killed after ingest")


@pytest.fixture
def drain(tmp_path):
    """The real stage on a stub bucket: ``add`` captures, then ``run`` a call."""
    db_file = _make_db(tmp_path, [190_001])
    stub = StubS3()
    handle = SimpleNamespace(db=db_file, stub=stub)

    def configure(**overrides):
        handle.config = _make_config(tmp_path, db_file, **overrides)

    def add(*moments, realm="us", item_id=190_001):
        for moment in moments:
            stub.objects[_key(moment)] = _envelope_bytes(
                [_record(item_id, realm=realm)]
            )

    def run(**kwargs):
        return _run_sync(handle.config, stub, db_file, **kwargs)

    handle.configure, handle.add, handle.run = configure, add, run
    configure()
    return handle


class TestOwedRollups:
    """A drain call rolls up every date it owes, not only the dates it ingested.

    Each capture holds one record of one item at one price, so every count
    below is a count of captures.  The stage normalizes against the wall
    clock, whose 30-day window is nowhere near these July dates, so each call
    screens on batch statistics and flags nothing.
    """

    def _leave_behind(self, drain, *moments, **run_kwargs):
        """Ingest and normalize these captures while the rollup is refused."""
        drain.add(*moments)
        _sql(drain.db, _REFUSE_ROLLUP)
        result = drain.run(**run_kwargs)
        _sql(drain.db, "DROP TRIGGER refuse_rollup;")
        assert [name for name, _ in result.failures] == ["rollup"]
        return result

    def _die_after_ingest(self, drain, monkeypatch, *moments, **run_kwargs):
        """Run a call that is killed between its ingest and its normalize."""
        from wow_forecaster.pipeline.sync_stage import SyncSnapshotsStage

        drain.add(*moments)
        with monkeypatch.context() as patch:
            patch.setattr(SyncSnapshotsStage, "_normalize", _killed)
            with pytest.raises(RuntimeError, match="killed after ingest"):
                drain.run(**run_kwargs)
        assert _sql(drain.db, _UNPROCESSED) == [(len(moments),)]
        assert _sql(drain.db, _NORMALIZED) == [(0,)]

    # ── A failed call is finished by the next one ─────────────────────────────

    def test_a_failed_normalize_writes_no_rollup_and_the_next_call_finishes(self, drain):
        self._leave_behind(drain, _at(27))
        assert _counts(drain.db, YESTERDAY) == (1, 0)

        drain.add(_at(3))
        _sql(drain.db, _REFUSE_NORMALIZE)
        failed = drain.run()
        _sql(drain.db, "DROP TRIGGER refuse_normalize;")

        # Nothing is written after a failure: yesterday was owed and stays owed.
        assert _counts(drain.db, YESTERDAY) == (1, 0)
        assert [name for name, _ in failed.failures] == ["normalize"]

        finished = drain.run()

        assert (_counts(drain.db, YESTERDAY), _counts(drain.db, TODAY)) == ((1, 1), (1, 1))
        assert finished.selected == 0
        assert finished.failures == []
        assert finished.normalized_rows == 1
        assert finished.dates_rolled_up == [YESTERDAY, TODAY]

    def test_a_failed_rollup_is_finished_by_the_next_call(self, drain):
        self._leave_behind(drain, _at(3))
        assert _counts(drain.db, TODAY) == (1, 0)

        again = drain.run()

        assert _counts(drain.db, TODAY) == (1, 1)
        assert again.selected == 0
        assert again.failures == []
        assert again.dates_rolled_up == [TODAY]

    def test_a_call_that_died_after_ingest_is_finished_by_the_next(self, drain, monkeypatch):
        self._die_after_ingest(drain, monkeypatch, _at(27), _at(3))

        finished = drain.run()

        assert (_counts(drain.db, YESTERDAY), _counts(drain.db, TODAY)) == ((1, 1), (1, 1))
        assert finished.selected == 0
        assert finished.normalized_rows == 2
        assert finished.dates_rolled_up == [YESTERDAY, TODAY]

    def test_objects_that_all_fail_do_not_stop_an_owed_date_being_rolled_up(self, drain):
        self._leave_behind(drain, _at(27))
        broken = _key(_at(3))
        drain.stub.objects[broken] = b"corrupt, not gzip"

        result = drain.run()

        assert _counts(drain.db, YESTERDAY) == (1, 1)
        assert result.ingested == 0
        assert [name for name, _ in result.failures] == [broken]
        assert result.dates_rolled_up == [YESTERDAY]

    # ── What is written, and what is left alone ───────────────────────────────

    def test_a_level_date_is_not_rewritten(self, drain):
        drain.add(_at(3))
        drain.run()
        assert _counts(drain.db, TODAY) == (1, 1)
        # The gap check reads obs_count alone, so this marks the row without
        # moving its state.  A rewrite would put the real minimum back.
        _sql(
            drain.db,
            "UPDATE daily_rollup_item SET price_min = -777.0 WHERE obs_date = ?;",
            (TODAY,),
        )

        again = drain.run()

        marked = _sql(
            drain.db, "SELECT price_min FROM daily_rollup_item WHERE obs_date = ?;", (TODAY,)
        )
        assert marked == [(-777.0,)]
        assert again.dates_rolled_up == []
        assert again.dates_not_rolled_up == []

    def _make_yesterday_shrink(self, drain):
        """Roll yesterday up, then raise its rollup above its normalized rows."""
        drain.add(_at(27))
        drain.run()
        _sql(
            drain.db,
            "UPDATE daily_rollup_item SET obs_count = obs_count + 100 WHERE obs_date = ?;",
            (YESTERDAY,),
        )
        assert _counts(drain.db, YESTERDAY) == (1, 101)

    def test_a_date_that_would_shrink_is_left_alone_and_reported_when_ingested_for(
        self, drain
    ):
        self._make_yesterday_shrink(drain)
        drain.add(_at(26))

        result = drain.run()

        assert _counts(drain.db, YESTERDAY) == (2, 101)
        assert result.ingested == 1
        assert result.failures == []
        assert result.dates_not_rolled_up == [("us", YESTERDAY, "would shrink", 2, 101)]
        assert result.dates_rolled_up == []

    def test_a_date_that_would_shrink_is_reported_on_every_call(self, drain):
        # Reversed after a read of the built branch.  The first version said
        # such a date is reported only when the call ingested for it, on the
        # premise that the oldest retained date reads this way every day.  It
        # does not: the pruner's cutoff is a calendar date and that date is
        # kept whole, and the drain's range starts on it.  So a date in range
        # that would shrink is never routine, and a call that died after its
        # ingest must not be what hides it.
        self._make_yesterday_shrink(drain)
        drain.add(_at(3))

        result = drain.run()

        assert _counts(drain.db, YESTERDAY) == (1, 101)
        assert _counts(drain.db, TODAY) == (1, 1)
        assert result.dates_not_rolled_up == [("us", YESTERDAY, "would shrink", 1, 101)]
        assert result.dates_rolled_up == [TODAY]
        assert result.failures == []

    def test_a_date_with_rows_that_none_count_is_reported_when_the_call_put_them_there(
        self, drain
    ):
        # The item is not in the registry, so the object is ingested and adds
        # no row.  Empty dates in the range are ordinary and stay unreported;
        # one this call touched is not.
        drain.add(_at(3), item_id=999_999)

        result = drain.run()

        assert result.ingested == 1
        assert result.observations_inserted == 0
        assert result.dates_not_rolled_up == [("us", TODAY, "no source rows", 0, 0)]
        assert result.dates_rolled_up == []

    def test_a_level_date_the_call_touched_is_not_reported(self, drain):
        drain.add(_at(3))
        drain.run()
        assert _counts(drain.db, TODAY) == (1, 1)
        drain.add(_at(2), item_id=999_999)

        result = drain.run()

        assert result.ingested == 1
        assert result.dates_not_rolled_up == []
        assert result.dates_rolled_up == []

    def test_a_realm_outside_the_config_is_ingested_and_not_rolled_up(self, drain):
        # Reversed after the same read.  The first version rolled up any realm
        # the call had ingested, so a realm string that is one character from
        # valid would become a durable rollup row (the shape of #165), and a
        # later call, which no longer knows that realm, would not.  The salvage
        # writes rollups for the config realms only, for the same reason.
        assert list(drain.config.realms.defaults) == ["us"]
        self._leave_behind(drain, _at(27))
        drain.add(_at(3), realm="eu")

        result = drain.run()

        assert _counts(drain.db, YESTERDAY, realm="us") == (1, 1)
        assert _counts(drain.db, TODAY, realm="eu") == (1, 0)
        assert result.other_realms == ["eu"]
        assert result.dates_rolled_up == [YESTERDAY]
        assert result.failures == []

    def test_a_call_that_ingests_also_finishes_an_older_owed_date(self, drain):
        self._leave_behind(drain, _at(27))
        drain.add(_at(3))

        result = drain.run()

        assert (_counts(drain.db, YESTERDAY), _counts(drain.db, TODAY)) == ((1, 1), (1, 1))
        assert result.ingested == 1
        assert result.dates_rolled_up == [YESTERDAY, TODAY]
        # The config realm is the realm, not another one.
        assert result.other_realms == []

    def test_a_date_that_gains_rows_is_rolled_up_again(self, drain):
        drain.add(_at(27))
        drain.run()
        assert _counts(drain.db, YESTERDAY) == (1, 1)
        drain.add(_at(26))

        result = drain.run()

        assert _counts(drain.db, YESTERDAY) == (2, 2)
        assert result.dates_rolled_up == [YESTERDAY]

    def test_a_rollup_that_fails_part_way_still_reports_the_dates_it_wrote(self, drain):
        self._leave_behind(drain, _at(27), _at(3))
        _sql(
            drain.db,
            "CREATE TRIGGER refuse_today BEFORE INSERT ON daily_rollup_item "
            f"WHEN NEW.obs_date = '{TODAY}' "
            "BEGIN SELECT RAISE(ABORT, 'rollup refused by the test'); END;",
        )

        result = drain.run()

        assert (_counts(drain.db, YESTERDAY), _counts(drain.db, TODAY)) == ((1, 1), (1, 0))
        assert result.dates_rolled_up == [YESTERDAY]
        assert [name for name, _ in result.failures] == ["rollup"]

    # ── Rows an earlier call left go first ────────────────────────────────────

    def test_rows_that_cannot_be_normalized_stop_the_call_before_it_ingests(
        self, drain, monkeypatch
    ):
        self._die_after_ingest(drain, monkeypatch, _at(27))
        drain.add(_at(3))
        downloads = list(drain.stub.get_keys)
        _sql(drain.db, _REFUSE_NORMALIZE)

        stuck = drain.run()

        # A rerun that ingested first would add a chunk of raw rows each time
        # the same row failed, with nothing ever rolled up.
        assert drain.stub.get_keys == downloads
        assert _sql(drain.db, _UNPROCESSED) == [(1,)]
        assert stuck.ingested == 0
        assert stuck.ingest_skipped is True
        assert [name for name, _ in stuck.failures] == ["normalize"]
        assert (stuck.rows_waiting, stuck.rows_waiting_dates) == (1, [YESTERDAY])

        _sql(drain.db, "DROP TRIGGER refuse_normalize;")
        finished = drain.run()

        assert (_counts(drain.db, YESTERDAY), _counts(drain.db, TODAY)) == ((1, 1), (1, 1))
        assert finished.ingest_skipped is False
        assert finished.ingested == 1
        assert finished.normalized_rows == 2
        assert finished.dates_rolled_up == [YESTERDAY, TODAY]

    def test_a_stuck_call_with_nothing_selected_does_not_say_it_skipped_an_ingest(
        self, drain, monkeypatch
    ):
        self._die_after_ingest(drain, monkeypatch, _at(27))
        _sql(drain.db, _REFUSE_NORMALIZE)

        stuck = drain.run()  # nothing new in the bucket

        assert stuck.selected == 0
        assert stuck.ingest_skipped is False
        assert (stuck.rows_waiting, stuck.rows_waiting_dates) == (1, [YESTERDAY])
        assert [name for name, _ in stuck.failures] == ["normalize"]

    def test_a_waiting_count_that_cannot_be_read_is_none_and_not_zero(
        self, drain, monkeypatch
    ):
        from wow_forecaster.pipeline.sync_stage import SyncSnapshotsStage

        def unreadable(self):
            raise sqlite3.OperationalError("disk I/O error")

        stage = SyncSnapshotsStage(config=drain.config, db_path=drain.db)
        monkeypatch.setattr(SyncSnapshotsStage, "_waiting_by_date", unreadable)

        stage._note_waiting()

        # Zero would say the rows were taken.
        assert stage.result.rows_waiting is None
        assert stage.result.rows_waiting_dates == []

    def test_a_normalize_that_fails_after_a_batch_reports_the_rows_it_did_take(self, drain):
        drain.configure(normalize_batch_size=1)
        drain.add(_at(3), _at(2))
        _sql(
            drain.db,
            "CREATE TRIGGER refuse_second BEFORE INSERT ON market_observations_normalized "
            "WHEN NEW.obs_id = 2 "
            "BEGIN SELECT RAISE(ABORT, 'normalize refused by the test'); END;",
        )

        failed = drain.run()

        assert _sql(drain.db, _NORMALIZED) == [(1,)]
        assert failed.normalized_rows == 1
        assert (failed.rows_waiting, failed.rows_waiting_dates) == (1, [TODAY])
        assert [name for name, _ in failed.failures] == ["normalize"]
        assert _counts(drain.db, TODAY) == (1, 0)

        _sql(drain.db, "DROP TRIGGER refuse_second;")
        finished = drain.run()

        assert _counts(drain.db, TODAY) == (2, 2)
        assert finished.normalized_rows == 1
        assert finished.dates_rolled_up == [TODAY]

    def test_rows_left_on_a_date_older_than_since_are_rolled_up_too(self, drain, monkeypatch):
        # A call normalizes every row that is waiting, whatever its date.  It
        # has to roll those dates up as well, or it leaves them with rows and
        # no rollup and says nothing.
        older = _at(99)
        assert older.date().isoformat() == "2026-07-19"
        self._die_after_ingest(drain, monkeypatch, older, since=NOW - timedelta(days=5))

        result = drain.run()

        assert _counts(drain.db, "2026-07-19") == (1, 1)
        assert result.normalized_rows == 1
        assert result.dates_rolled_up == ["2026-07-19"]

    def test_rows_waiting_are_finished_even_when_since_is_after_today(
        self, drain, monkeypatch
    ):
        self._die_after_ingest(drain, monkeypatch, _at(27), _at(3))

        result = drain.run(since=NOW + timedelta(days=1))

        assert (_counts(drain.db, YESTERDAY), _counts(drain.db, TODAY)) == ((1, 1), (1, 1))
        assert result.failures == []
        assert result.dates_rolled_up == [YESTERDAY, TODAY]

    def test_an_explicit_since_reaches_back_past_the_default(self, drain):
        older = _at(99)
        self._leave_behind(drain, older, since=NOW - timedelta(days=5))
        assert _counts(drain.db, "2026-07-19") == (1, 0)

        result = drain.run(since=NOW - timedelta(days=5))

        assert _counts(drain.db, "2026-07-19") == (1, 1)
        assert result.dates_rolled_up == ["2026-07-19"]

    # ── The range ─────────────────────────────────────────────────────────────

    def test_the_range_runs_from_the_date_of_since_through_today(self, drain):
        # The default since is three days back, 2026-07-20 at 12:00.  One
        # capture is later on that date and one is on the day before.  (A
        # capture earlier on that date would be ingested twice by the second
        # call, which is issue #181 and not this test's subject.)
        day_before, since_date = _at(99), _at(71)
        assert day_before.date().isoformat() == "2026-07-19"
        assert since_date.isoformat() == "2026-07-20T13:16:00"
        self._leave_behind(
            drain, day_before, since_date, _at(3), since=NOW - timedelta(days=5)
        )

        result = drain.run()

        assert _counts(drain.db, "2026-07-20") == (1, 1)
        assert _counts(drain.db, TODAY) == (1, 1)
        assert _counts(drain.db, "2026-07-19") == (1, 0)
        assert result.dates_rolled_up == ["2026-07-20", TODAY]
        assert result.dates_not_rolled_up == []

    @pytest.mark.parametrize("dry_run", [False, True], ids=["real run", "dry run"])
    def test_a_since_after_today_is_a_clean_no_op(self, drain, dry_run):
        self._leave_behind(drain, _at(3))

        result = drain.run(since=NOW + timedelta(days=1), dry_run=dry_run)

        assert result.failures == []
        assert _counts(drain.db, TODAY) == (1, 0)

    def test_only_a_date_that_is_behind_takes_the_write_lock(self, drain, monkeypatch):
        # Changed after a read of the built branch.  The first version handed
        # the whole range to backfill_rollups with one date to a transaction.
        # That function counts every date under BEGIN IMMEDIATE, behind or
        # not, and its transactions follow one another with no gap another
        # writer can use, so the write lock was in effect held for the range.
        # Now the range is read with no lock and backfill_rollups is called
        # for a behind date alone, where it reads the gap again and writes.
        from wow_forecaster.db import rollup

        drain.add(_at(27))
        drain.run()
        self._leave_behind(drain, _at(3))
        assert (_counts(drain.db, YESTERDAY), _counts(drain.db, TODAY)) == ((1, 1), (1, 0))

        real = rollup.backfill_rollups
        lock = Path(drain.db).parent / ".hourly.lock"
        calls: list[tuple[bool, dict]] = []

        def spy(*args, **kwargs):
            bound = inspect.signature(real).bind(*args, **kwargs)
            calls.append((lock.exists(), dict(bound.arguments)))
            return real(*args, **kwargs)

        monkeypatch.setattr(rollup, "backfill_rollups", spy)

        result = drain.run()  # nothing new in the bucket, so nothing is selected

        assert [str(arguments["start"]) for _, arguments in calls] == [TODAY]
        held, arguments = calls[0]
        assert held is True
        assert str(arguments["end"]) == TODAY
        assert arguments["only_behind"] is True
        assert arguments["realm_slug"] == "us"
        assert not lock.exists()
        assert result.selected == 0
        assert result.dates_rolled_up == [TODAY]

    # ── What the result says ──────────────────────────────────────────────────

    def test_after_a_failed_normalize_the_ingested_dates_are_not_called_rolled_up(
        self, drain
    ):
        drain.add(_at(3))
        _sql(drain.db, _REFUSE_NORMALIZE)

        result = drain.run()

        assert result.dates_touched == [TODAY]
        assert [name for name, _ in result.failures] == ["normalize"]
        assert result.dates_rolled_up == []

    def test_a_dry_run_writes_no_rollup_and_lists_what_a_real_run_would_roll_up(
        self, drain
    ):
        level_date = _at(51)
        assert level_date.date().isoformat() == "2026-07-21"
        drain.add(level_date)
        drain.run()
        self._leave_behind(drain, _at(27))
        drain.add(_at(3))
        downloads = list(drain.stub.get_keys)
        rollup_rows = _sql(drain.db, "SELECT COUNT(*) FROM daily_rollup_item;")

        result = drain.run(dry_run=True)

        assert _sql(drain.db, "SELECT COUNT(*) FROM daily_rollup_item;") == rollup_rows
        assert drain.stub.get_keys == downloads
        assert result.selected == 1
        # The level date is in range and holds rows.  It is not owed anything.
        assert result.dates_would_roll_up == [YESTERDAY, TODAY]
        assert result.dates_rolled_up == []
        assert result.rows_waiting == 0

    def test_a_dry_run_after_a_dead_call_lists_the_rows_waiting(self, drain, monkeypatch):
        self._die_after_ingest(drain, monkeypatch, _at(27), _at(3))

        result = drain.run(dry_run=True)

        assert _sql(drain.db, _UNPROCESSED) == [(2,)]
        assert _sql(drain.db, _NORMALIZED) == [(0,)]
        assert result.selected == 0
        assert (result.rows_waiting, result.rows_waiting_dates) == (2, [YESTERDAY, TODAY])
        # Nothing is behind yet, since nothing is normalized.  The dates are
        # owed all the same, and a real run rolls them up.
        assert result.dates_would_roll_up == [YESTERDAY, TODAY]

    def test_a_dry_run_lists_rows_waiting_beside_objects_it_selected(
        self, drain, monkeypatch
    ):
        self._die_after_ingest(drain, monkeypatch, _at(27))
        drain.add(_at(3))

        result = drain.run(dry_run=True)

        assert result.selected == 1
        assert (result.rows_waiting, result.rows_waiting_dates) == (1, [YESTERDAY])
        assert result.dates_would_roll_up == [YESTERDAY, TODAY]

    def test_a_dry_run_names_a_date_that_would_shrink(self, drain):
        self._make_yesterday_shrink(drain)

        result = drain.run(dry_run=True)

        assert result.dates_not_rolled_up == [("us", YESTERDAY, "would shrink", 1, 101)]
        assert result.dates_would_roll_up == []
        assert _counts(drain.db, YESTERDAY) == (1, 101)

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("2026-07-22", True),
            ("2o26-07-22", False),
            ("20260722", False),
            ("2026-W30-1", False),
            ("2026-7-22", False),
            ("2026-07-22T09", False),
            ("", False),
            (None, False),
        ],
    )
    def test_only_a_full_iso_date_is_taken_for_a_date(self, text, expected):
        from wow_forecaster.pipeline.sync_stage import _is_iso_date

        assert _is_iso_date(text) is expected

    def test_a_waiting_row_with_a_damaged_date_is_counted_and_not_looked_up(self, drain):
        # The key is not a date, so asking the rollup about it would raise.
        _sql(
            drain.db,
            "INSERT INTO market_observations_raw "
            "(item_id, realm_slug, faction, observed_at, source) "
            "VALUES (190001, 'us', 'neutral', '2o26-07-22T09:16:00', 'blizzard_api');",
        )

        result = drain.run(dry_run=True)

        assert (result.rows_waiting, result.rows_waiting_dates) == (1, ["2o26-07-22"])
        assert result.dates_would_roll_up == []

    def test_a_dry_run_does_not_wait_for_the_lock(self, drain):
        # A wait of zero makes a call that wants the lock fail at once.
        drain.configure(lock_wait_seconds=0.0)
        drain.add(_at(3))
        lock = Path(drain.db).parent / ".hourly.lock"
        lock.write_text("run-hourly held by the test\n", encoding="utf-8")

        result = drain.run(dry_run=True)

        assert result.selected == 1
        assert lock.read_text(encoding="utf-8") == "run-hourly held by the test\n"
        with pytest.raises(TimeoutError):
            drain.run()


# ── The run a ledger row belongs to (issue #180) ──────────────────────────────

_SYNC_RUNS = (
    "SELECT run_id, status, rows_processed FROM run_metadata "
    "WHERE pipeline_stage = 'sync_snapshots' ORDER BY run_id;"
)
_LEDGER_RUNS = (
    "SELECT run_id FROM ingestion_snapshots "
    "WHERE endpoint LIKE 'r2://%' ORDER BY snapshot_id;"
)
_LEDGER_ROWS = "SELECT COUNT(*) FROM ingestion_snapshots;"
# For each finished call: its own count, and the raw rows in the hours its
# ledger rows name.  The two agree only when the ledger rows carry the run.
_ROWS_BEHIND_EACH_RUN = """
SELECT r.rows_processed,
       (SELECT COUNT(*) FROM market_observations_raw AS o
         WHERE substr(o.observed_at, 1, 13) IN (
               SELECT substr(s.fetched_at, 1, 13) FROM ingestion_snapshots AS s
                WHERE s.run_id = r.run_id))
FROM run_metadata AS r
WHERE r.pipeline_stage = 'sync_snapshots' AND r.status = 'success'
ORDER BY r.run_id;
"""


def _die_in_normalize(drain, monkeypatch, error: BaseException, *moments) -> None:
    """Run a call whose normalize raises ``error`` once its ingest is committed."""
    from wow_forecaster.pipeline.sync_stage import SyncSnapshotsStage

    def die(self) -> bool:
        raise error

    drain.add(*moments)
    with monkeypatch.context() as patch:
        patch.setattr(SyncSnapshotsStage, "_normalize", die)
        with pytest.raises(type(error)):
            drain.run()


class TestLedgerRunId:
    """Every ledger row a drain call writes names the run that wrote it.

    The run row used to be inserted only after the stage returned, so the
    stage wrote every ledger row with no run id.  It is now written first,
    inside the lock, and a call that cannot write it ingests nothing.
    """

    def test_every_ledger_row_carries_the_id_of_the_call_that_wrote_it(self, drain):
        drain.add(_at(3), _at(2))
        drain.run()
        drain.add(_at(1))
        drain.run()

        runs = [run_id for run_id, _, _ in _sql(drain.db, _SYNC_RUNS)]
        ledger = [run_id for (run_id,) in _sql(drain.db, _LEDGER_RUNS)]
        assert ledger == [runs[0], runs[0], runs[1]]
        assert len(set(runs)) == 2

    def test_a_clean_call_leaves_one_run_row_holding_its_count(self, drain):
        # Green before the fix as well: the early write must not add a row.
        drain.add(_at(3), _at(2))
        drain.run()

        runs = _sql(drain.db, _SYNC_RUNS)
        assert [(status, rows) for _, status, rows in runs] == [("success", 2)]

    def test_a_finished_calls_count_matches_the_rows_behind_its_ledger_rows(self, drain):
        drain.add(_at(3), _at(2))
        drain.run()
        drain.add(_at(1))
        drain.run()

        assert _sql(drain.db, _ROWS_BEHIND_EACH_RUN) == [(2, 2), (1, 1)]

    def test_a_call_whose_normalize_fails_still_marks_what_it_ingested(self, drain):
        drain.add(_at(3))
        _sql(drain.db, _REFUSE_NORMALIZE)
        failed = drain.run()
        _sql(drain.db, "DROP TRIGGER refuse_normalize;")

        ((run_id, _, _),) = _sql(drain.db, _SYNC_RUNS)
        assert _sql(drain.db, _LEDGER_RUNS) == [(run_id,)]
        assert [name for name, _ in failed.failures] == ["normalize"]

    def test_a_call_that_raises_after_its_ingest_leaves_a_failed_run_behind_its_rows(
        self, drain, monkeypatch
    ):
        _die_in_normalize(
            drain, monkeypatch, RuntimeError("killed after ingest"), _at(3), _at(2)
        )

        ((run_id, status, _),) = _sql(drain.db, _SYNC_RUNS)
        assert _sql(drain.db, _LEDGER_RUNS) == [(run_id,), (run_id,)]
        assert status == "failed"

    def test_a_killed_call_leaves_a_started_run_behind_its_rows(self, drain, monkeypatch):
        # KeyboardInterrupt is not an Exception, so the stage wrapper never
        # gets to write the run row at the end: this is the row a process
        # that died leaves.  The unwind removes the lock file, which a real
        # kill does not; nothing here is about the lock.
        _die_in_normalize(drain, monkeypatch, KeyboardInterrupt(), _at(3), _at(2))

        runs = _sql(drain.db, _SYNC_RUNS)
        assert [(status, rows) for _, status, rows in runs] == [("started", 0)]
        assert _sql(drain.db, _LEDGER_RUNS) == [(runs[0][0],), (runs[0][0],)]

    def test_objects_around_a_failed_one_still_carry_the_id(self, drain):
        drain.add(_at(3), _at(1))
        drain.stub.objects[_key(_at(2))] = b"corrupt, not gzip"
        result = drain.run()

        ((run_id, _, _),) = _sql(drain.db, _SYNC_RUNS)
        assert _sql(drain.db, _LEDGER_RUNS) == [(run_id,), (run_id,)]
        assert [key for key, _ in result.failures] == [_key(_at(2))]

    def test_the_run_row_is_written_first_and_inside_the_lock(self, drain, monkeypatch):
        from wow_forecaster.pipeline.sync_stage import SyncSnapshotsStage

        # One row an earlier call left and one new object, so the call has
        # both kinds of work ahead of it when the run row goes in.
        _die_in_normalize(drain, monkeypatch, RuntimeError("killed after ingest"), _at(3))
        drain.add(_at(2))
        already = len(drain.stub.get_keys)

        lock = Path(drain.db).parent / ".hourly.lock"
        events: list[tuple[str, bool, int]] = []
        real_persist = SyncSnapshotsStage._persist_run
        real_select = SyncSnapshotsStage._select
        real_normalize = SyncSnapshotsStage._normalize

        def note(name: str) -> None:
            events.append((name, lock.exists(), len(drain.stub.get_keys) - already))

        def persist(self, run):
            note("run row")
            return real_persist(self, run)

        def select(self, *args, **kwargs):
            note("select")
            return real_select(self, *args, **kwargs)

        def normalize(self):
            note("normalize")
            return real_normalize(self)

        monkeypatch.setattr(SyncSnapshotsStage, "_persist_run", persist)
        monkeypatch.setattr(SyncSnapshotsStage, "_select", select)
        monkeypatch.setattr(SyncSnapshotsStage, "_normalize", normalize)
        drain.run()

        # The first write is under the lock, ahead of the coverage read, with
        # nothing normalized and nothing downloaded.  The second is the stage
        # wrapper's, after the lock is gone, so "under the lock every time"
        # would be wrong.
        assert events == [
            ("run row", True, 0),
            ("select", True, 0),
            ("normalize", True, 0),
            ("normalize", True, 1),
            ("run row", False, 1),
        ]

    def test_a_call_with_nothing_to_do_still_writes_its_run_row_inside_the_lock(
        self, drain, monkeypatch
    ):
        from wow_forecaster.pipeline.sync_stage import SyncSnapshotsStage

        lock = Path(drain.db).parent / ".hourly.lock"
        written_under_lock: list[bool] = []
        real_persist = SyncSnapshotsStage._persist_run

        def persist(self, run):
            written_under_lock.append(lock.exists())
            return real_persist(self, run)

        monkeypatch.setattr(SyncSnapshotsStage, "_persist_run", persist)
        drain.run()

        # Not only a call with work: a call killed while it was still looking
        # leaves a row too.
        assert written_under_lock == [True, False]

    def test_a_call_that_cannot_write_its_run_row_ingests_nothing(
        self, drain, monkeypatch, caplog
    ):
        from wow_forecaster.db.repositories.forecast_repo import RunMetadataRepository

        _die_in_normalize(drain, monkeypatch, RuntimeError("killed after ingest"), _at(3))
        drain.add(_at(2))
        downloaded = list(drain.stub.get_keys)
        lock = Path(drain.db).parent / ".hourly.lock"

        def refuse(self, run):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(RunMetadataRepository, "insert_run", refuse)
        with caplog.at_level("ERROR"):
            with pytest.raises(RuntimeError, match="run row could not be written") as raised:
                drain.run()

        assert drain.stub.get_keys == downloaded
        assert _sql(drain.db, _LEDGER_ROWS) == [(1,)]
        # The row the earlier call left is not touched either.
        assert (_sql(drain.db, _UNPROCESSED), _sql(drain.db, _NORMALIZED)) == ([(1,)], [(0,)])
        assert not lock.exists()
        # The raise cannot carry the cause, so it names the log line that
        # does, by the words that line starts with.  The log goes to stdout
        # and a file and the error to stderr, so "the line above" is no help.
        assert "Failed to persist RunMetadata" in str(raised.value)
        # Only records that start with those words count: the stage wrapper
        # logs the refusal itself, and the refusal quotes them.
        causes = [
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith("Failed to persist RunMetadata")
        ]
        assert causes
        assert "database is locked" in causes[0]

    def test_a_repair_only_call_that_cannot_write_its_run_row_touches_nothing(
        self, drain, monkeypatch
    ):
        from wow_forecaster.db.repositories.forecast_repo import RunMetadataRepository

        # Rows an earlier call left and nothing new to select: the rerun
        # after a crash.  It normalizes and rolls up, so it needs the check
        # as much as a call that ingests.
        _die_in_normalize(drain, monkeypatch, RuntimeError("killed after ingest"), _at(3))

        def refuse(self, run):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(RunMetadataRepository, "insert_run", refuse)
        with pytest.raises(RuntimeError, match="run row could not be written"):
            drain.run()

        assert (_sql(drain.db, _UNPROCESSED), _sql(drain.db, _NORMALIZED)) == ([(1,)], [(0,)])
        assert _counts(drain.db, TODAY) == (0, 0)

    def test_a_run_row_whose_commit_fails_stops_the_call(self, drain, monkeypatch):
        from wow_forecaster.db import connection

        # The insert runs and the commit does not: a write error or a full
        # disk.  The id came back from the insert, and no row is behind it.
        drain.add(_at(3))
        real_connection = connection.get_connection
        opened: list[int] = []

        @contextmanager
        def first_commit_fails(*args, **kwargs):
            opened.append(1)
            with real_connection(*args, **kwargs) as conn:
                yield conn
                if len(opened) == 1:
                    raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(connection, "get_connection", first_commit_fails)
        with pytest.raises(RuntimeError, match="run row could not be written"):
            drain.run()

        assert drain.stub.get_keys == []
        assert _sql(drain.db, _LEDGER_ROWS) == [(0,)]
        assert _sql(drain.db, "SELECT COUNT(*) FROM market_observations_raw;") == [(0,)]

    def test_a_refusal_whose_last_write_succeeds_leaves_a_row_that_says_when_it_failed(
        self, drain, monkeypatch
    ):
        from wow_forecaster.db.repositories.forecast_repo import RunMetadataRepository

        # The database clears between the early write and the wrapper's write
        # at the end, so the refused call does get a run row.  Its message
        # must not say that row could not be written.
        drain.add(_at(3))
        real_insert = RunMetadataRepository.insert_run
        attempts: list[int] = []

        def refuse_once(self, run):
            attempts.append(1)
            if len(attempts) == 1:
                raise sqlite3.OperationalError("database is locked")
            return real_insert(self, run)

        monkeypatch.setattr(RunMetadataRepository, "insert_run", refuse_once)
        with pytest.raises(RuntimeError, match="run row could not be written"):
            drain.run()

        rows = _sql(
            drain.db,
            "SELECT status, rows_processed, error_message FROM run_metadata "
            "WHERE pipeline_stage = 'sync_snapshots';",
        )
        assert [(status, count) for status, count, _ in rows] == [("failed", 0)]
        assert "at the start of the call" in rows[0][2]
        assert drain.stub.get_keys == []

    def test_a_dry_run_writes_no_ledger_row_and_one_run_row(self, drain):
        # Green before the fix as well: a dry run takes no lock and gets no
        # early row, and its one run row is still the wrapper's.
        drain.add(_at(3))
        drain.run(dry_run=True)

        assert _sql(drain.db, _LEDGER_ROWS) == [(0,)]
        runs = _sql(drain.db, _SYNC_RUNS)
        assert [(status, rows) for _, status, rows in runs] == [("success", 0)]

    def test_a_dry_run_is_not_refused_for_its_run_row(self, drain, monkeypatch):
        from wow_forecaster.db.repositories.forecast_repo import RunMetadataRepository

        # Green before the fix as well.  A dry run writes no ledger row, so
        # it needs no run row up front: the check belongs to calls that
        # write, and a dry run is what the runbook reads to decide.
        drain.add(_at(3))

        def refuse(self, run):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(RunMetadataRepository, "insert_run", refuse)
        result = drain.run(dry_run=True)

        assert result.selected == 1

    def test_a_call_with_nothing_to_do_writes_one_run_row(self, drain):
        # Green before the fix as well.
        drain.run()

        runs = _sql(drain.db, _SYNC_RUNS)
        assert [(status, rows) for _, status, rows in runs] == [("success", 0)]
