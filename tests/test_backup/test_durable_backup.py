"""Tests for the durable-table backup (wow_forecaster/backup/durable_backup.py)."""

from __future__ import annotations

import gzip
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from wow_forecaster.backup import durable_backup
from wow_forecaster.backup.durable_backup import (
    EXCLUDED_TABLES,
    build_durable_db,
    build_object_key,
    gzip_file,
    prune_local,
    run_backup,
    upload_backup,
)
from wow_forecaster.backup.verify import verify_backup_db
from wow_forecaster.config import AppConfig, BackupConfig, DatabaseConfig
from wow_forecaster.db.migrations import run_migrations
from wow_forecaster.db.schema import apply_schema


def _make_source_db(path: Path, *, n_forecasts: int = 3) -> None:
    """Create a fully-migrated source DB with FK-consistent durable + obs rows."""
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON;")
    apply_schema(con)
    run_migrations(con)  # brings recommendation_outputs to its migrated shape

    con.execute(
        "INSERT INTO item_categories(category_id,slug,display_name,archetype_tag) "
        "VALUES (1,'c','C','tag')"
    )
    con.execute(
        "INSERT INTO economic_archetypes(archetype_id,slug,display_name,category_tag) "
        "VALUES (1,'a','A','consumable')"
    )
    con.execute(
        "INSERT INTO items(item_id,name,category_id,archetype_id,expansion_slug,quality) "
        "VALUES (100,'i',1,1,'tww','rare')"
    )
    con.execute(
        "INSERT INTO model_metadata(model_id,slug,display_name,model_type) "
        "VALUES (1,'m','M','stub')"
    )
    con.execute(
        "INSERT INTO run_metadata(run_id,run_slug,pipeline_stage,config_snapshot) "
        "VALUES (1,'r','recommend','{}')"
    )
    for fid in range(1, n_forecasts + 1):
        con.execute(
            "INSERT INTO forecast_outputs(forecast_id,run_id,archetype_id,realm_slug,"
            "forecast_horizon,target_date,predicted_price_gold,confidence_lower,"
            "confidence_upper,model_slug) "
            "VALUES (?,1,1,'us','7d','2026-07-30',10,8,12,'m')",
            (fid,),
        )
    # recommendation_outputs carrying the migration-added columns (the drift guard)
    con.execute(
        "INSERT INTO recommendation_outputs(rec_id,forecast_id,action,reasoning,priority,"
        "score,score_components,category_tag,risk_level) "
        "VALUES (1,1,'buy','r',1,0.9,'{\"opp\":1}','consumable','low')"
    )
    # observation rows that must be EXCLUDED from the copy
    con.execute(
        "INSERT INTO market_observations_raw(obs_id,item_id,realm_slug,observed_at,source) "
        "VALUES (1,100,'us','2026-07-23T00:00:00Z','blizzard_api')"
    )
    con.execute(
        "INSERT INTO market_observations_normalized(norm_id,obs_id,item_id,realm_slug,"
        "observed_at,price_gold) VALUES (1,1,100,'us','2026-07-23T00:00:00Z',10.0)"
    )
    con.commit()
    con.close()


def _app_config(db_path: Path, out_dir: Path, keep: int = 7) -> AppConfig:
    return AppConfig(
        database=DatabaseConfig(db_path=str(db_path)),
        backup=BackupConfig(output_dir=str(out_dir), keep_local=keep),
    )


# ── build_durable_db ────────────────────────────────────────────────────────────


def test_excluded_tables_present_but_empty(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    out = tmp_path / "durable.db"
    result = build_durable_db(src, out)

    b = sqlite3.connect(str(out))
    try:
        for name in EXCLUDED_TABLES:
            # schema present (drop-in restore) but no rows copied
            assert b.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?", (name,)
            ).fetchone()[0] == 1
            assert b.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] == 0
            assert result.tables_copied[name] == 0
    finally:
        b.close()


def test_migrated_recommendation_columns_roundtrip(tmp_path: Path) -> None:
    """The core drift guard: migration-added columns must survive SELECT *."""
    src = tmp_path / "src.db"
    _make_source_db(src)
    out = tmp_path / "durable.db"
    build_durable_db(src, out)

    b = sqlite3.connect(str(out))
    b.row_factory = sqlite3.Row
    try:
        row = b.execute(
            "SELECT score, score_components, category_tag, risk_level "
            "FROM recommendation_outputs WHERE rec_id=1"
        ).fetchone()
        assert row["score"] == 0.9
        assert row["risk_level"] == "low"
        assert row["category_tag"] == "consumable"
        assert row["score_components"] == '{"opp":1}'
    finally:
        b.close()


def test_durable_tables_copied_row_for_row(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src, n_forecasts=5)
    out = tmp_path / "durable.db"
    result = build_durable_db(src, out)

    assert result.tables_copied["forecast_outputs"] == 5
    assert result.tables_copied["recommendation_outputs"] == 1
    assert result.tables_copied["items"] == 1

    b = sqlite3.connect(str(out))
    try:
        assert b.execute("SELECT COUNT(*) FROM forecast_outputs").fetchone()[0] == 5
    finally:
        b.close()


def test_backup_opens_valid_with_clean_fk_check(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    out = tmp_path / "durable.db"
    build_durable_db(src, out)

    b = sqlite3.connect(str(out))
    try:
        assert b.execute("PRAGMA foreign_key_check").fetchall() == []
        assert b.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        # schema_versions is copied, so a restore knows which migrations ran
        assert b.execute("SELECT COUNT(*) FROM schema_versions").fetchone()[0] >= 1
    finally:
        b.close()


def test_build_overwrites_existing_output(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    out = tmp_path / "durable.db"
    out.write_bytes(b"stale")  # pre-existing junk
    build_durable_db(src, out)
    b = sqlite3.connect(str(out))
    try:
        assert b.execute("SELECT COUNT(*) FROM forecast_outputs").fetchone()[0] == 3
    finally:
        b.close()


# ── Row-by-row copy over a damaged source (#176) ─────────────────────────────────
#
# On 2026-10-12 the production UNIQUE index on daily_rollup_item lost entries,
# and the upsert then wrote a second row for one key. A plain
# ``INSERT INTO main.t SELECT * FROM src.t`` runs as SQLite's transfer, which
# copies the index b-tree entry for entry, so every backup carried the damage.
# These fixtures rebuild that state on a small file.


def _add_rollups(path: Path, n: int = 5) -> None:
    """Insert ``n`` rollup rows, items 101..100+n, rowids 1..n."""
    con = sqlite3.connect(str(path))
    try:
        for i in range(1, n + 1):
            con.execute(
                "INSERT INTO daily_rollup_item(item_id, realm_slug, obs_date, obs_count, "
                "updated_at) VALUES (?, 'us', '2026-10-11', ?, '2026-10-12T06:17:15Z')",
                (100 + i, i),
            )
        con.commit()
    finally:
        con.close()


def _drop_index_entry(path: Path, rowid: int, table: str = "daily_rollup_item") -> None:
    """Leave the table's UNIQUE index without the entry for one row.

    Builds a decoy from the table's own CREATE text, fills it with every row
    except ``rowid`` (same rowids), points the table's autoindex at the decoy's
    index b-tree and takes the decoy out of the schema. ``integrity_check`` then
    reports the row missing from the index, which is the production symptom.
    """
    con = sqlite3.connect(str(path))
    try:
        create = con.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()[0]
        decoy = re.sub(rf"^CREATE TABLE (IF NOT EXISTS )?{table}\b", "CREATE TABLE _decoy", create)
        con.execute(decoy)
        cols = ",".join(r[1] for r in con.execute(f"PRAGMA table_info({table})"))
        con.execute(
            f"INSERT INTO _decoy(rowid,{cols}) SELECT rowid,{cols} FROM {table} WHERE rowid != ?",
            (rowid,),
        )
        con.commit()
        decoy_root = con.execute(
            "SELECT rootpage FROM sqlite_master WHERE name='sqlite_autoindex__decoy_1'"
        ).fetchone()[0]
        con.execute("PRAGMA writable_schema = ON")
        con.execute(
            "UPDATE sqlite_master SET rootpage = ? WHERE name = ?",
            (decoy_root, f"sqlite_autoindex_{table}_1"),
        )
        con.execute("DELETE FROM sqlite_master WHERE tbl_name = '_decoy'")
        con.execute("PRAGMA writable_schema = OFF")
        con.commit()
    finally:
        con.close()
    con = sqlite3.connect(str(path))
    try:
        messages = [r[0] for r in con.execute(f"PRAGMA integrity_check({table})")]
    finally:
        con.close()
    assert f"row {rowid} missing from index sqlite_autoindex_{table}_1" in messages


def _add_duplicate(path: Path, item_id: int = 103) -> int:
    """Write a second row for ``item_id``'s key, as the upsert did; return its rowid.

    Only possible once the index has lost the first row's entry.
    """
    con = sqlite3.connect(str(path))
    try:
        cur = con.execute(
            "INSERT INTO daily_rollup_item(item_id, realm_slug, obs_date, obs_count, "
            "updated_at) VALUES (?, 'us', '2026-10-11', ?, '2026-10-12T23:17:07Z')",
            (item_id, item_id - 100),
        )
        con.commit()
        return int(cur.lastrowid)
    finally:
        con.close()


def _corrupt_index_root_page(db: Path, index: str) -> None:
    """Overwrite the start of one index's root page, named from sqlite_master."""
    con = sqlite3.connect(str(db))
    try:
        rootpage = con.execute(
            "SELECT rootpage FROM sqlite_master WHERE type='index' AND name=?", (index,)
        ).fetchone()[0]
        page_size = con.execute("PRAGMA page_size").fetchone()[0]
    finally:
        con.close()
    data = bytearray(db.read_bytes())
    offset = (rootpage - 1) * page_size
    data[offset : offset + 256] = b"\xff" * 256
    db.write_bytes(bytes(data))


def _output_integrity(out: Path) -> list[str]:
    """integrity_check of the output file alone (nothing attached)."""
    con = sqlite3.connect(str(out))
    try:
        return [r[0] for r in con.execute("PRAGMA integrity_check")]
    finally:
        con.close()


def test_garbled_unique_index_root_page_still_builds(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    _add_rollups(src)
    _corrupt_index_root_page(src, "sqlite_autoindex_daily_rollup_item_1")
    out = tmp_path / "durable.db"

    result = build_durable_db(src, out)

    assert result.tables_copied["daily_rollup_item"] == 5
    verdict = verify_backup_db(out, min_row_tables=("daily_rollup_item",))
    assert verdict.ok, verdict.failure_lines()


def test_index_missing_an_entry_gives_a_clean_copy(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    _add_rollups(src)
    _drop_index_entry(src, rowid=3)
    out = tmp_path / "durable.db"

    build_durable_db(src, out)

    assert _output_integrity(out) == ["ok"]
    b = sqlite3.connect(str(out))
    try:
        assert b.execute("SELECT COUNT(*) FROM daily_rollup_item").fetchone()[0] == 5
        # The rebuilt index finds the row the source index lost.
        assert b.execute(
            "SELECT obs_count FROM daily_rollup_item INDEXED BY "
            "sqlite_autoindex_daily_rollup_item_1 "
            "WHERE item_id = 103 AND realm_slug = 'us' AND obs_date = '2026-10-11'"
        ).fetchall() == [(3,)]
    finally:
        b.close()


def test_plain_copy_transfers_the_index_and_the_builder_does_not(tmp_path: Path) -> None:
    """EXPLAIN pin: ``RowData`` is the transfer copying raw index and table records."""
    src = tmp_path / "src.db"
    _make_source_db(src)
    _add_rollups(src)
    con = sqlite3.connect(":memory:", isolation_level=None)
    try:
        con.execute("ATTACH DATABASE ? AS src", (str(src),))
        create = con.execute(
            "SELECT sql FROM src.sqlite_master WHERE type='table' AND name='daily_rollup_item'"
        ).fetchone()[0]
        con.execute(create)

        def opcodes(sql: str, params: tuple = ()) -> set[str]:
            return {r[1] for r in con.execute("EXPLAIN " + sql, params)}

        # The premise: the plain form is a transfer. If this stops holding, the
        # SQLite version changed the optimization and the pin needs a new signal.
        plain = 'INSERT INTO main."daily_rollup_item" SELECT * FROM src."daily_rollup_item"'
        assert "RowData" in opcodes(plain)
        for skip in ((), (3,)):
            sql, params = durable_backup.copy_statement("daily_rollup_item", skip)
            assert "RowData" not in opcodes(sql, params), sql
    finally:
        con.close()


def test_duplicate_key_fails_naming_the_table_and_leaves_no_file(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    _add_rollups(src)
    _drop_index_entry(src, rowid=3)
    _add_duplicate(src)
    out = tmp_path / "durable.db"

    with pytest.raises(RuntimeError, match=r"daily_rollup_item.*--skip-row"):
        build_durable_db(src, out)
    assert not out.exists()


def test_skip_rows_drops_the_named_row_and_keeps_the_other(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    _add_rollups(src)
    _drop_index_entry(src, rowid=3)
    dup = _add_duplicate(src)
    out = tmp_path / "durable.db"

    result = build_durable_db(src, out, skip_rows={"daily_rollup_item": {3}})

    assert result.tables_copied["daily_rollup_item"] == 5
    assert result.rows_skipped == {"daily_rollup_item": [3]}
    assert _output_integrity(out) == ["ok"]
    s = sqlite3.connect(str(src))
    b = sqlite3.connect(str(out))
    try:
        survivor = s.execute(
            "SELECT * FROM daily_rollup_item NOT INDEXED WHERE rowid = ?", (dup,)
        ).fetchone()
        kept = b.execute(
            "SELECT * FROM daily_rollup_item WHERE item_id = 103"
        ).fetchall()
        assert kept == [survivor]
        assert survivor[-1] == "2026-10-12T23:17:07Z"
    finally:
        s.close()
        b.close()


@pytest.mark.parametrize(
    ("skip", "message"),
    [
        ({"no_such_table": {1}}, "no_such_table"),
        ({"market_observations_raw": {1}}, "not copied"),
        ({"daily_rollup_item": {999}}, "999"),
    ],
    ids=["unknown-table", "excluded-table", "unmatched-rowid"],
)
def test_skip_rows_rejects_what_it_cannot_skip(
    tmp_path: Path, skip: dict[str, set[int]], message: str
) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    _add_rollups(src)
    out = tmp_path / "durable.db"

    with pytest.raises(ValueError, match=message):
        build_durable_db(src, out, skip_rows=skip)
    assert not out.exists()


def test_undamaged_source_round_trips_every_table(tmp_path: Path) -> None:
    """Same rows, same order, same INTEGER PRIMARY KEY values, clean FK check."""
    src = tmp_path / "src.db"
    _make_source_db(src, n_forecasts=4)
    _add_rollups(src)
    out = tmp_path / "durable.db"

    build_durable_db(src, out)

    s = sqlite3.connect(str(src))
    b = sqlite3.connect(str(out))
    try:
        tables = [
            r[0]
            for r in s.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        assert "daily_rollup_item" in tables
        for name in tables:
            if name in EXCLUDED_TABLES:
                continue
            want = s.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall()
            got = b.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall()
            assert got == want, name
        assert b.execute(
            "SELECT forecast_id FROM forecast_outputs ORDER BY forecast_id"
        ).fetchall() == [(1,), (2,), (3,), (4,)]
        assert b.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        s.close()
        b.close()
    assert _output_integrity(out) == ["ok"]


# ── gzip / key / prune ──────────────────────────────────────────────────────────


def test_gzip_file_roundtrips(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    out = tmp_path / "durable.db"
    build_durable_db(src, out)
    original = out.read_bytes()

    gz_path, raw, gz = gzip_file(out)
    assert gz_path == out.with_suffix(".db.gz")
    assert raw == len(original)
    assert gz < raw
    assert gzip.decompress(gz_path.read_bytes()) == original


def test_build_object_key_is_utc_and_prefixed() -> None:
    key = build_object_key(datetime(2026, 7, 23, 18, 30, 5, tzinfo=UTC))
    assert key == "db_backups/2026/07/23/durable_20260723T183005Z.db.gz"


def test_build_object_key_converts_to_utc() -> None:
    from datetime import timedelta, timezone

    # 23:30 at +02:00 is 21:30 UTC the same day
    local = datetime(2026, 7, 23, 23, 30, 0, tzinfo=timezone(timedelta(hours=2)))
    assert build_object_key(local) == "db_backups/2026/07/23/durable_20260723T213000Z.db.gz"


def test_prune_local_keeps_newest_n(tmp_path: Path) -> None:
    names = [
        "durable_20260720T070000Z.db.gz",
        "durable_20260721T070000Z.db.gz",
        "durable_20260722T070000Z.db.gz",
        "durable_20260723T070000Z.db.gz",
    ]
    for n in names:
        (tmp_path / n).write_bytes(b"x")

    deleted = prune_local(tmp_path, keep=2)
    remaining = sorted(p.name for p in tmp_path.glob("durable_*.db.gz"))
    assert remaining == names[-2:]
    assert {p.name for p in deleted} == set(names[:2])


def test_prune_local_noop_when_under_limit(tmp_path: Path) -> None:
    (tmp_path / "durable_20260723T070000Z.db.gz").write_bytes(b"x")
    assert prune_local(tmp_path, keep=7) == []


# ── upload ──────────────────────────────────────────────────────────────────────


class _StubS3:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def put_object(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        return {"ETag": "stub"}


def test_upload_backup_uses_client_with_expected_key_and_body(tmp_path: Path) -> None:
    gz = tmp_path / "durable.db.gz"
    gz.write_bytes(b"gzipped-bytes")
    stub = _StubS3()

    upload_backup(
        gz,
        endpoint="https://r2",
        bucket="backups",
        key="db_backups/2026/07/23/durable_x.db.gz",
        access_key="k",
        secret_key="s",
        s3_client=stub,
    )

    assert len(stub.calls) == 1
    call = stub.calls[0]
    assert call["Bucket"] == "backups"
    assert call["Key"] == "db_backups/2026/07/23/durable_x.db.gz"
    assert call["Body"] == b"gzipped-bytes"
    assert call["ContentType"] == "application/gzip"


# ── run_backup orchestration ────────────────────────────────────────────────────


def test_run_backup_no_upload_writes_gz_and_removes_db(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    out_dir = tmp_path / "backups"
    cfg = _app_config(src, out_dir)

    now = datetime(2026, 7, 23, 12, 30, 0, tzinfo=UTC)
    result = run_backup(cfg, upload=False, now=now)

    assert result.uploaded is False
    assert result.gz_path is not None and result.gz_path.exists()
    assert result.gz_path.name == "durable_20260723T123000Z.db.gz"
    # intermediate uncompressed .db is removed
    assert not (out_dir / "durable_20260723T123000Z.db").exists()
    assert result.bytes_gz > 0
    assert result.object_key == "db_backups/2026/07/23/durable_20260723T123000Z.db.gz"


def test_run_backup_uploads_with_stub_and_env(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    cfg = _app_config(src, tmp_path / "backups")
    for var in (
        "BACKUP_S3_ENDPOINT",
        "BACKUP_S3_BUCKET",
        "BACKUP_S3_ACCESS_KEY_ID",
        "BACKUP_S3_SECRET_ACCESS_KEY",
    ):
        monkeypatch.setenv(var, "value")
    stub = _StubS3()

    result = run_backup(cfg, upload=True, now=datetime(2026, 7, 23, 7, 30, 0, tzinfo=UTC),
                        s3_client=stub)

    assert result.uploaded is True
    assert len(stub.calls) == 1
    assert stub.calls[0]["Key"] == result.object_key


def test_run_backup_missing_env_raises_naming_vars(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    cfg = _app_config(src, tmp_path / "backups")
    for var in (
        "BACKUP_S3_ENDPOINT",
        "BACKUP_S3_BUCKET",
        "BACKUP_S3_ACCESS_KEY_ID",
        "BACKUP_S3_SECRET_ACCESS_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(RuntimeError) as exc:
        run_backup(cfg, upload=True, now=datetime(2026, 7, 23, 7, 30, 0, tzinfo=UTC))
    msg = str(exc.value)
    assert "BACKUP_S3_ENDPOINT" in msg
    assert "BACKUP_S3_BUCKET" in msg
    # local backup still written before the upload attempt failed
    assert list((tmp_path / "backups").glob("durable_*.db.gz"))


def test_run_backup_prunes_old_local_copies(tmp_path: Path) -> None:
    src = tmp_path / "src.db"
    _make_source_db(src)
    out_dir = tmp_path / "backups"
    out_dir.mkdir()
    for old in ("durable_20260101T000000Z.db.gz", "durable_20260102T000000Z.db.gz"):
        (out_dir / old).write_bytes(b"x")
    cfg = _app_config(src, out_dir, keep=2)

    run_backup(cfg, upload=False, now=datetime(2026, 7, 23, 7, 30, 0, tzinfo=UTC))

    remaining = sorted(p.name for p in out_dir.glob("durable_*.db.gz"))
    assert len(remaining) == 2
    assert "durable_20260723T073000Z.db.gz" in remaining
    assert "durable_20260101T000000Z.db.gz" not in remaining


# ── backup-durable-db --skip-row (#176) ──────────────────────────────────────────


def _cli_source(tmp_path: Path) -> Path:
    """A source with the 2026-10-12 shape: index entry lost, then a duplicate key."""
    src = tmp_path / "src.db"
    _make_source_db(src)
    _add_rollups(src)
    _drop_index_entry(src, rowid=3)
    _add_duplicate(src)
    return src


def test_cli_skip_row_builds_from_the_env_db_path(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from wow_forecaster.cli import app

    src = _cli_source(tmp_path)
    out_dir = tmp_path / "backups"
    result = CliRunner().invoke(
        app,
        ["backup-durable-db", "--no-upload", "--output-dir", str(out_dir),
         "--skip-row", "daily_rollup_item:3"],
        env={"WOW_FORECASTER_DB_PATH": str(src)},
    )

    assert result.exit_code == 0, result.output
    assert "daily_rollup_item:3" in result.output
    (gz,) = out_dir.glob("durable_*.db.gz")
    restored = tmp_path / "restored.db"
    restored.write_bytes(gzip.decompress(gz.read_bytes()))
    assert _output_integrity(restored) == ["ok"]
    b = sqlite3.connect(str(restored))
    try:
        assert b.execute("SELECT COUNT(*) FROM daily_rollup_item").fetchone()[0] == 5
    finally:
        b.close()


@pytest.mark.parametrize("value", ["daily_rollup_item", "daily_rollup_item:abc", ":3"])
def test_cli_rejects_a_malformed_skip_row(tmp_path: Path, value: str) -> None:
    from typer.testing import CliRunner

    from wow_forecaster.cli import app

    src = _cli_source(tmp_path)
    out_dir = tmp_path / "backups"
    result = CliRunner().invoke(
        app,
        ["backup-durable-db", "--no-upload", "--output-dir", str(out_dir),
         "--skip-row", value],
        env={"WOW_FORECASTER_DB_PATH": str(src)},
    )

    assert result.exit_code == 1, result.output
    assert "--skip-row must be TABLE:ROWID" in result.output
    assert not list(out_dir.glob("durable_*"))
