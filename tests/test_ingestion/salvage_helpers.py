"""Fixture builders shared by the salvage tests (issue #178).

Every database here is a real file built by ``apply_schema()`` plus
``run_migrations()``. The source is a WAL file closed clean, which is the
shape of the production file the salvage reads. Dates are fixed: nothing in
these fixtures depends on the wall clock.
"""

from __future__ import annotations

import itertools
import re
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from wow_forecaster.db.migrations import run_migrations
from wow_forecaster.db.rollup import rollup_gap, upsert_rollups_for_date
from wow_forecaster.db.schema import apply_schema

DAY = date(2026, 3, 15)
ITEMS = (1001, 1002)

_run_numbers = itertools.count(1)

RAW_INSERT = (
    "INSERT INTO market_observations_raw "
    "(item_id, realm_slug, faction, observed_at, source, min_buyout_raw, "
    " quantity_listed, num_auctions, raw_json, ingested_at, is_processed) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);"
)

# The twelve columns the salvage carries over, in table order.
COPIED_COLUMNS = (
    "item_id, realm_slug, faction, observed_at, source, min_buyout_raw, "
    "market_value_raw, historical_value_raw, quantity_listed, num_auctions, "
    "raw_json, ingested_at"
)


def day(offset: int = 0) -> date:
    """The fixture date, ``offset`` days on."""
    return DAY + timedelta(days=offset)


def hour_key(offset: int, hour: int) -> str:
    """``YYYY-MM-DDTHH`` for an hour of the fixture date plus ``offset`` days."""
    return f"{day(offset).isoformat()}T{hour:02d}"


def stamp(key: str) -> str:
    """The timestamp a capture in hour ``key`` writes, in the production shape."""
    return f"{key}:16:23.123456+00:00"


def slice_bounds(key: str) -> tuple[str, str]:
    """The half-open hour slice that holds ``key``."""
    start = f"{key}:00:00"
    hour = int(key[-2:])
    if hour < 23:
        return start, f"{key[:-2]}{hour + 1:02d}:00:00"
    following = date.fromisoformat(key[:10]) + timedelta(days=1)
    return start, f"{following.isoformat()}T00:00:00"


def build_db(path: Path) -> Path:
    """A migrated WAL database with two registered items, closed clean."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    apply_schema(conn)
    run_migrations(conn)
    conn.execute(
        "INSERT INTO item_categories (slug, display_name, archetype_tag) "
        "VALUES ('test.cat', 'Test', 'test.tag');"
    )
    for item_id in ITEMS:
        conn.execute(
            "INSERT INTO items (item_id, name, category_id, archetype_id, "
            "expansion_slug, quality, is_crafted, is_boe) "
            "VALUES (?, 'Test Item', 1, NULL, 'tww', 'common', 0, 0);",
            (item_id,),
        )
    conn.commit()
    conn.close()
    return path


def make_pair(root: Path) -> tuple[Path, Path]:
    """A source and a target in separate folders, so side files are checkable."""
    source = build_db(root / "old" / "damaged.db")
    target = build_db(root / "new" / "wow_forecaster.db")
    return source, target


def config_for(target: Path, *, normalize_batch_size: int | None = None):
    """An app config pointed at ``target``.

    The lock wait is zero. Nothing in these tests contends for the lock, and a
    run that wrongly takes one held by someone else then fails at once
    instead of waiting out the 900 s default. ``normalize_batch_size`` makes
    normalize commit in batches that small, for the tests that need a run to
    get part of a date through before it fails.
    """
    from wow_forecaster.config import (
        AppConfig,
        CloudSyncConfig,
        DatabaseConfig,
        PipelineConfig,
    )

    pipeline = (
        PipelineConfig()
        if normalize_batch_size is None
        else PipelineConfig(normalize_batch_size=normalize_batch_size)
    )
    return AppConfig(
        database=DatabaseConfig(db_path=str(target)),
        cloud_sync=CloudSyncConfig(lock_wait_seconds=0.0),
        pipeline=pipeline,
    )


def side_files(path: Path) -> list[str]:
    """Names of the ``-wal``, ``-shm`` or journal files beside a database."""
    return sorted(p.name for p in path.parent.glob(path.name + "-*"))


def journal_mode(path: Path) -> str:
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("PRAGMA journal_mode;").fetchone()[0]
    finally:
        conn.close()


# ── Seeding ───────────────────────────────────────────────────────────────────

def add_ledger(
    path: Path, key: str, *, count: int, status: str = "success", stage: str = "ingest"
) -> int:
    """The run row and ledger row one hourly ingest leaves for hour ``key``.

    ``status="started"`` with ``count=0`` is a run killed before it wrote its
    count: the run row is inserted at zero before the fetch.
    ``stage="sync_snapshots"`` is the ledger row a drain writes: same source,
    and a run whose count covers every hour that call drained.
    """
    conn = sqlite3.connect(str(path))
    cursor = conn.execute(
        "INSERT INTO run_metadata "
        "(run_slug, pipeline_stage, status, config_snapshot, rows_processed, started_at) "
        "VALUES (?, ?, ?, '{}', ?, ?);",
        (f"{stage}-{key}-{next(_run_numbers)}", stage, status, count, stamp(key)),
    )
    run_id = cursor.lastrowid
    conn.execute(
        "INSERT INTO ingestion_snapshots "
        "(run_id, source, endpoint, snapshot_path, content_hash, record_count, "
        " success, fetched_at) "
        "VALUES (?, 'blizzard_api', 'commodities', ?, 'hash', ?, 1, ?);",
        (run_id, f"snapshots/{key}.json", count, stamp(key)),
    )
    conn.commit()
    conn.close()
    return run_id


def add_rows(
    path: Path,
    key: str,
    prices: list[float],
    *,
    item_id: int = 1001,
    realm: str = "us",
    processed: int = 0,
) -> list[int]:
    """Raw rows observed in hour ``key``, one per price. Returns their ids."""
    conn = sqlite3.connect(str(path))
    ids = []
    for price in prices:
        cursor = conn.execute(
            RAW_INSERT,
            (
                item_id, realm, "neutral", stamp(key), "blizzard_api",
                int(price * 10_000), 5, 1, '{"id":1}', stamp(key), processed,
            ),
        )
        ids.append(cursor.lastrowid)
    conn.commit()
    conn.close()
    return ids


def add_capture(
    path: Path,
    key: str,
    prices: list[float],
    *,
    item_id: int = 1001,
    status: str = "success",
    count: int | None = None,
    processed: int = 0,
) -> list[int]:
    """One capture: its ledger and run rows, and its raw rows."""
    add_ledger(path, key, count=len(prices) if count is None else count, status=status)
    return add_rows(path, key, prices, item_id=item_id, processed=processed)


_RAW_NAMES = (
    "item_id", "realm_slug", "faction", "observed_at", "source", "min_buyout_raw",
    "quantity_listed", "num_auctions", "raw_json", "ingested_at", "is_processed",
)


def add_damaged_row(
    path: Path, key: str, *, undecodable: str | None = None, **changes
) -> int:
    """One unprocessed raw row in hour ``key`` with some values changed.

    ``changes`` replaces columns of an intact row priced at 100 gold.
    ``undecodable`` names a text column to hold one byte that is not UTF-8,
    which only a ``CAST`` can store as text.
    """
    moment = stamp(key)
    values = dict(
        zip(
            _RAW_NAMES,
            (1001, "us", "neutral", moment, "blizzard_api", 1_000_000, 5, 1,
             '{"id":1}', moment, 0),
            strict=True,
        )
    )
    values.update(changes)
    marks = ["?"] * len(_RAW_NAMES)
    if undecodable is not None:
        marks[_RAW_NAMES.index(undecodable)] = "CAST(? AS TEXT)"
        values[undecodable] = bytes([255])
    sql = RAW_INSERT[: RAW_INSERT.index("VALUES")] + f"VALUES ({', '.join(marks)});"
    conn = sqlite3.connect(str(path))
    cursor = conn.execute(sql, tuple(values[name] for name in _RAW_NAMES))
    conn.commit()
    conn.close()
    return cursor.lastrowid


def add_history(
    path: Path,
    offset: int,
    prices: list[float],
    *,
    item_id: int = 1001,
    realm: str = "us",
    keep_rows: bool = False,
) -> list[int]:
    """A past day already normalized and rolled up, one row an hour from 00.

    The rollup is built by the real upsert. With ``keep_rows`` false the
    observation rows are then deleted, which is what the pruner leaves.
    """
    conn = sqlite3.connect(str(path))
    iso = day(offset).isoformat()
    ids = []
    for number, price in enumerate(prices):
        moment = stamp(f"{iso}T{number % 24:02d}")
        cursor = conn.execute(
            RAW_INSERT,
            (
                item_id, realm, "neutral", moment, "blizzard_api",
                int(price * 10_000), 5, 1, '{"id":1}', moment, 1,
            ),
        )
        conn.execute(
            "INSERT INTO market_observations_normalized "
            "(obs_id, item_id, realm_slug, observed_at, price_gold, "
            " quantity_listed, num_auctions, is_outlier) "
            "VALUES (?, ?, ?, ?, ?, 5, 1, 0);",
            (cursor.lastrowid, item_id, realm, moment, price),
        )
        ids.append(cursor.lastrowid)
    conn.commit()
    upsert_rollups_for_date(conn, realm, iso)
    if not keep_rows:
        delete_rows(conn, ids)
    conn.close()
    return ids


def delete_rows(conn: sqlite3.Connection, ids: list[int]) -> None:
    """Delete raw rows and their normalized children, children first."""
    marks = ",".join("?" for _ in ids)
    conn.execute(
        f"DELETE FROM market_observations_normalized WHERE obs_id IN ({marks});", ids
    )
    conn.execute(f"DELETE FROM market_observations_raw WHERE obs_id IN ({marks});", ids)
    conn.commit()


# ── Reading ───────────────────────────────────────────────────────────────────

def hours_held(path: Path) -> dict[str, int]:
    """Raw row count per ``YYYY-MM-DDTHH`` hour."""
    conn = sqlite3.connect(str(path))
    try:
        return dict(
            conn.execute(
                "SELECT substr(observed_at, 1, 13), COUNT(*) "
                "FROM market_observations_raw GROUP BY 1 ORDER BY 1;"
            ).fetchall()
        )
    finally:
        conn.close()


def raw_rows(path: Path, key: str) -> list[sqlite3.Row]:
    """The raw rows of hour ``key`` in id order."""
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(
            "SELECT * FROM market_observations_raw "
            "WHERE substr(observed_at, 1, 13) = ? ORDER BY obs_id;",
            (key,),
        ).fetchall()
    finally:
        conn.close()


def copied_values(row: sqlite3.Row) -> tuple:
    """A raw row's values in the twelve copied columns."""
    return tuple(row[name.strip()] for name in COPIED_COLUMNS.split(","))


def unprocessed_count(path: Path) -> int:
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM market_observations_raw WHERE is_processed = 0;"
        ).fetchone()[0]
    finally:
        conn.close()


def normalized(path: Path) -> list[tuple]:
    """``(item_id, observed_at, price_gold, z_score, is_outlier)`` by obs_id."""
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute(
            "SELECT item_id, observed_at, price_gold, z_score, is_outlier "
            "FROM market_observations_normalized ORDER BY obs_id;"
        ).fetchall()
    finally:
        conn.close()


def gap_state(path: Path, offset: int = 0, realm: str = "us") -> str:
    conn = sqlite3.connect(str(path))
    try:
        return rollup_gap(conn, realm, day(offset), day(offset))[0].state.value
    finally:
        conn.close()


def rollup_rows(path: Path) -> list[tuple]:
    """Every item rollup row, every column, in key order."""
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute(
            "SELECT * FROM daily_rollup_item ORDER BY item_id, realm_slug, obs_date;"
        ).fetchall()
    finally:
        conn.close()


def run_rows(path: Path, stage: str | None = None) -> list[tuple]:
    """``(status, rows_processed)`` of run rows, oldest first, for one stage or all."""
    conn = sqlite3.connect(str(path))
    try:
        if stage is None:
            return conn.execute(
                "SELECT pipeline_stage, status, rows_processed "
                "FROM run_metadata ORDER BY run_id;"
            ).fetchall()
        return conn.execute(
            "SELECT status, rows_processed FROM run_metadata "
            "WHERE pipeline_stage = ? ORDER BY run_id;",
            (stage,),
        ).fetchall()
    finally:
        conn.close()


def end_state(path: Path) -> dict[str, list]:
    """What a salvage leaves behind, with ids and write times left out."""
    conn = sqlite3.connect(str(path))
    try:
        raw = conn.execute(
            f"SELECT {COPIED_COLUMNS}, is_processed FROM market_observations_raw;"
        ).fetchall()
        norm = conn.execute(
            "SELECT item_id, realm_slug, observed_at, price_gold, z_score, is_outlier "
            "FROM market_observations_normalized;"
        ).fetchall()
        rollup = conn.execute(
            "SELECT item_id, realm_slug, obs_date, obs_count, price_sum, price_sum_sq "
            "FROM daily_rollup_item;"
        ).fetchall()
    finally:
        conn.close()
    return {
        "raw": sorted(raw, key=repr),
        "normalized": sorted(norm, key=repr),
        "rollup": sorted(rollup, key=repr),
    }


# ── Damage ────────────────────────────────────────────────────────────────────

def garble_table_root_page(path: Path, table: str) -> None:
    """Overwrite the start of one table's root page with garbage."""
    _garble_root_page(path, "table", table)


def garble_index_root_page(path: Path, index: str) -> None:
    """Overwrite the start of one index's root page with garbage.

    Every read that goes through the index then raises, and reads that stay
    in the table do not.
    """
    _garble_root_page(path, "index", index)


def _garble_root_page(path: Path, kind: str, name: str) -> None:
    """Garble the root page of one table or index.

    The page is named from ``sqlite_master``, never by a byte offset into the
    file: an offset is a schema-shape dependency in disguise.
    """
    conn = sqlite3.connect(str(path))
    try:
        rootpage = conn.execute(
            "SELECT rootpage FROM sqlite_master WHERE type = ? AND name = ?;",
            (kind, name),
        ).fetchone()[0]
        page_size = conn.execute("PRAGMA page_size;").fetchone()[0]
    finally:
        conn.close()
    data = bytearray(path.read_bytes())
    offset = (rootpage - 1) * page_size
    data[offset : offset + 200] = b"\xff" * 200
    path.write_bytes(bytes(data))


def misfile_index_entry(path: Path, obs_id: int, moment: str) -> None:
    """File one raw row under another timestamp in ``idx_obs_raw_observed`` only.

    The table row keeps its own date. Same technique as ``_drop_index_entry``
    in tests/test_backup/test_durable_backup.py: a decoy built from the
    table's own CREATE text holds every row with one date changed, the real
    index is pointed at the decoy's index b-tree through ``writable_schema``,
    and the decoy leaves the schema. ``integrity_check`` then reports the
    disagreement, which is asserted here so the fixture cannot go vacuous.
    """
    table = "market_observations_raw"
    conn = sqlite3.connect(str(path))
    try:
        create = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?;", (table,)
        ).fetchone()[0]
        conn.execute(
            re.sub(rf"^CREATE TABLE (IF NOT EXISTS )?{table}\b", "CREATE TABLE _decoy", create)
        )
        columns = ",".join(row[1] for row in conn.execute(f"PRAGMA table_info({table});"))
        conn.execute(f"INSERT INTO _decoy({columns}) SELECT {columns} FROM {table};")
        conn.execute("UPDATE _decoy SET observed_at = ? WHERE obs_id = ?;", (moment, obs_id))
        conn.execute("CREATE INDEX _decoy_observed ON _decoy(observed_at);")
        conn.commit()
        decoy_root = conn.execute(
            "SELECT rootpage FROM sqlite_master WHERE name = '_decoy_observed';"
        ).fetchone()[0]
        conn.execute("PRAGMA writable_schema = ON;")
        conn.execute(
            "UPDATE sqlite_master SET rootpage = ? WHERE name = 'idx_obs_raw_observed';",
            (decoy_root,),
        )
        conn.execute("DELETE FROM sqlite_master WHERE tbl_name = '_decoy';")
        conn.execute("PRAGMA writable_schema = OFF;")
        conn.commit()
    finally:
        conn.close()
    conn = sqlite3.connect(str(path))
    try:
        messages = [row[0] for row in conn.execute(f"PRAGMA integrity_check({table});")]
    finally:
        conn.close()
    assert any("idx_obs_raw_observed" in message for message in messages), messages
