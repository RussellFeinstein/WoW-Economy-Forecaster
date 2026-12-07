"""
SalvageObservationsStage: copy raw hours out of a damaged database file.

Issue #178, the command the 2026-10-12 recovery (#175) runs. The bucket keeps
30 days; raw hours older than that survive only in the damaged production
file. This stage copies them into the rebuilt database, normalizes each UTC
date as of itself, and rolls it up.

The source is a file with damage on record, so nothing read from it is
trusted:

- **The source is opened immutable on its own connection, never attached.**
  A plain ``mode=ro`` open leaves ``-shm`` and ``-wal`` beside a WAL file;
  ``immutable=1`` leaves nothing and takes no lock. An immutable open ignores
  a pending WAL or journal, so a source with a non-empty ``-wal`` or
  ``-journal`` is refused. So is a source with no index led by
  ``observed_at``, where every hour probe would scan the table.
- **Rows are checked one at a time before they are written.** Every row in
  the table was written through ``RawMarketObservation``, so a row that model
  would refuse has changed on disk. A bad row is left out and counted under
  its reason; it does not cost its hour, and it cannot reach normalize, where
  one such row would stop every later run on the same date. A date has to be
  in UTC as well as inside its hour: the rollup groups by
  ``DATE(observed_at)``, which converts an offset, so 05:16+08:00 would be
  rolled up under the day before.
- **The same check runs on the target's rows if normalize fails on a date.**
  This machine can damage a row on its way into the new file, normalize names
  no row when it raises, and the hour is held by then, so a rerun would stop
  at the same date every time. The date's unprocessed rows are read back
  through the check, the ones that fail are deleted and counted as dropped
  after copy, and normalize runs once more.
- **An hour is copied only with a capture on record.** Ingest commits the
  ledger row and the rows in one transaction, so rows in an hour with no
  ``blizzard_api`` success row were not captured in that hour. This is what
  keeps an index entry filed under the wrong hour from becoming a rollup on a
  date nothing was captured on.
- **Only a failed read of the source skips an hour.** The hour is rolled back
  whole, so it never reads as covered with half its rows. Any error from the
  target stops the run: the recovery wants an integrity check before another
  write.
- **Counts are checked against the ledger.** The reference is
  ``rows_processed`` of the finished ingest runs that captured the hour. A
  drain run's total covers every hour that call drained, so it is no hour's
  count.

Per UTC date, oldest first, under the hourly lock for that date only: probe
the 24 hour slices on both files, copy what the target is missing, normalize
the date as of itself, and write its rollups when they are behind. A date
with no raw rows and a rollup is skipped, which is what makes a rerun after
the prune free; the rollup has to hold at least a hundredth of the rows the
ledger recorded for the date, because one stray rollup row is not a salvaged
date. A stop at any point is finished by running the same command again.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

from wow_forecaster.db.rollup import backfill_rollups, rollup_gap
from wow_forecaster.governance.pruner import hour_slices
from wow_forecaster.ingestion.cloud_sync import hourly_lock
from wow_forecaster.models.market import VALID_FACTIONS, VALID_SOURCES
from wow_forecaster.models.meta import RunMetadata
from wow_forecaster.pipeline.base import PipelineStage
from wow_forecaster.pipeline.normalize import NormalizeStage

logger = logging.getLogger(__name__)

STAGE_NAME = "salvage_observations"
LOCK_OWNER = "salvage-observations"
RAW_TABLE = "market_observations_raw"
LEDGER_SOURCE = "blizzard_api"

# The stage whose finished runs give an hour its count. A drain writes ledger
# rows under the same source, and its run's count covers many hours.
COUNTING_STAGE = "ingest"

# A date with no raw rows is taken as already salvaged only when its rollup
# holds at least one row for every this many the ledger recorded for it. The
# two cases it separates are orders of magnitude apart: a salvaged date's
# rollup holds most of its rows, and a stray rollup row holds one item's.
THIN_ROLLUP_FACTOR = 100

# Rows fetched from the source per round trip. An hour is about 250K rows with
# its JSON, so a whole hour is never held in memory at once.
DEFAULT_CHUNK_ROWS = 10_000

# Why a row was left out.
REJECT_MISSING = "missing value"
REJECT_WRONG_TYPE = "wrong type"
REJECT_FACTION = "unknown faction"
REJECT_SOURCE = "unknown source"
REJECT_NEGATIVE = "negative value"
REJECT_HOUR = "date outside the hour"
REJECT_DATE = "unparseable date"
REJECT_OFFSET = "date not in UTC"
REJECT_ITEM = "unknown item"

# What became of an hour.
OUTCOME_OK = "ok"
OUTCOME_SHORT = "short"
OUTCOME_MISMATCH = "mismatch"
OUTCOME_UNVERIFIED = "unverified"
OUTCOME_MISSING = "missing"
OUTCOME_NO_CAPTURE = "no capture"
OUTCOME_RAISING = "raising"
OUTCOME_WOULD_COPY = "would copy"

# Outcomes that make a finished run exit 1. An unverified hour is not among
# them: its run was killed before it wrote a count, so there is nothing to
# compare, and the rows are still the capture's rows.
REVIEW_OUTCOMES = frozenset({
    OUTCOME_SHORT, OUTCOME_MISMATCH, OUTCOME_MISSING, OUTCOME_NO_CAPTURE, OUTCOME_RAISING,
})

# Columns the two models hold to zero or above.
_NON_NEGATIVE_COLUMNS = (
    "min_buyout_raw", "market_value_raw", "historical_value_raw",
    "quantity_listed", "num_auctions",
)

# observed_at is compared bare so idx_obs_raw_observed seeks; the probe never
# leaves the index.
_HOUR_EXISTS_SQL = (
    f"SELECT EXISTS(SELECT 1 FROM {RAW_TABLE} "
    "WHERE observed_at >= ? AND observed_at < ?);"
)
_PENDING_ON_DATE_SQL = (
    f"SELECT EXISTS(SELECT 1 FROM {RAW_TABLE} "
    "WHERE is_processed = 0 AND observed_at >= ? AND observed_at < ?);"
)
_OLDEST_ROW_SQL = f"SELECT MIN(observed_at) FROM {RAW_TABLE};"
# Never leaves idx_obs_raw_unprocessed. Taken before and after a date is
# normalized, the difference is the rows that date's normalize got through.
_UNPROCESSED_COUNT_SQL = f"SELECT COUNT(*) FROM {RAW_TABLE} WHERE is_processed = 0;"

# One ledger row per capture. A run row is inserted with rows_processed = 0
# before the fetch, so only a run that finished carries a count worth reading.
_LEDGER_SQL = """
SELECT s.fetched_at, s.run_id, r.status, r.rows_processed, r.pipeline_stage
FROM ingestion_snapshots AS s
LEFT JOIN run_metadata AS r ON r.run_id = s.run_id
WHERE s.source = ?
  AND s.success = 1
  AND s.fetched_at >= ?
  AND s.fetched_at <  ?;
"""

_OUTLIER_COUNT_SQL = """
SELECT COUNT(*)
FROM market_observations_normalized
WHERE realm_slug  = ?
  AND is_outlier  = 1
  AND observed_at >= ?
  AND observed_at <  ?;
"""

# Items with a flagged row on the date and no rollup row for it. On a date
# whose rollup is level that is every item with all of its rows flagged: such
# an item adds nothing to the date's rollup, so its baseline never moves. The
# probe is one seek on the rollup's key for each flagged row. An earlier form
# looked for an unflagged row of the item instead, which walks the item's rows
# once for every flagged one: the square of them when all are flagged, under
# the lock, on the dates a stale baseline flags most.
_FULLY_FLAGGED_SQL = """
SELECT COUNT(DISTINCT n.item_id)
FROM market_observations_normalized AS n
WHERE n.realm_slug  = ?
  AND n.is_outlier  = 1
  AND n.observed_at >= ?
  AND n.observed_at <  ?
  AND NOT EXISTS (
        SELECT 1
        FROM daily_rollup_item AS r
        WHERE r.item_id    = n.item_id
          AND r.realm_slug = n.realm_slug
          AND r.obs_date   = ?
  );
"""


class SalvageRefusedError(Exception):
    """The salvage will not start. Raised before anything is written."""


# ── Result types ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RawColumn:
    """One copied column of the raw table, as ``PRAGMA table_info`` describes it."""

    name: str
    declared_type: str
    not_null: bool


@dataclass
class HourResult:
    """What became of one UTC hour.

    Attributes:
        hour:              ``YYYY-MM-DDTHH``.
        outcome:           One of the ``OUTCOME_*`` values.
        rows_read:         Rows the source returned for the hour.
        rows_copied:       Rows written to the target.
        rejected:          Rows left out, counted by reason.
        reference:         The ledger's count for the hour; ``None`` when a
            run that captured it never finished.
        other_source_rows: Rows read whose source is not the ledger's, which
            the reference does not count.
        other_realm_rows:  Rows copied on a realm outside the config.
        error:             The source's error text for a raising hour.
    """

    hour: str
    outcome: str = OUTCOME_OK
    rows_read: int = 0
    rows_copied: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    reference: int | None = None
    other_source_rows: int = 0
    other_realm_rows: int = 0
    error: str | None = None

    @property
    def rows_rejected(self) -> int:
        return sum(self.rejected.values())


@dataclass
class DateResult:
    """What became of one UTC date.

    ``hours`` holds only the hours that were copied or have something to say.
    Hours the target already held are counted in ``hours_held``.

    ``thin_rollup`` is set when the date had a rollup and no raw rows and was
    salvaged all the same: the rollup's rows and the rows the ledger recorded.
    ``dropped`` counts, by reason, the target's own unprocessed rows that
    failed the row check after normalize refused the date.
    """

    obs_date: str
    skipped: bool = False
    hours: list[HourResult] = field(default_factory=list)
    hours_held: int = 0
    rows_normalized: int = 0
    rollup_written: bool = False
    outliers: int = 0
    non_outliers: int = 0
    fully_flagged_items: int = 0
    gap_states: dict[str, str] = field(default_factory=dict)
    rollup_rows: int = 0
    captured_rows: int = 0
    thin_rollup: tuple[int, int] | None = None
    dropped: dict[str, int] = field(default_factory=dict)

    @property
    def hours_copied(self) -> int:
        return sum(1 for hour in self.hours if hour.rows_copied)

    @property
    def hours_read(self) -> int:
        return sum(1 for hour in self.hours if hour.rows_read)

    @property
    def rows_dropped(self) -> int:
        return sum(self.dropped.values())

    @property
    def rows_read(self) -> int:
        return sum(hour.rows_read for hour in self.hours)

    @property
    def rows_copied(self) -> int:
        return sum(hour.rows_copied for hour in self.hours)

    @property
    def rows_rejected(self) -> int:
        return sum(hour.rows_rejected for hour in self.hours)

    @property
    def other_realm_rows(self) -> int:
        return sum(hour.other_realm_rows for hour in self.hours)

    @property
    def outlier_share(self) -> float | None:
        total = self.outliers + self.non_outliers
        return self.outliers / total if total else None

    @property
    def had_work(self) -> bool:
        """True when the date cost something, which is what ``limit_days`` counts."""
        return bool(
            self.rows_copied
            or self.rows_normalized
            or self.rollup_written
            or any(hour.outcome == OUTCOME_WOULD_COPY for hour in self.hours)
        )

    @property
    def reportable(self) -> bool:
        return (
            self.skipped
            or bool(self.hours)
            or self.had_work
            or self.thin_rollup is not None
            or bool(self.dropped)
        )


@dataclass
class SalvageResult:
    """The whole run, for the CLI to print.

    Attributes:
        dates:                 Dates with something to report, oldest first.
        dates_remaining:       Calendar dates left when ``limit_days`` ended the run.
        hours_compared:        Hours read that had a count to compare with.
        unprocessed_remaining: Unprocessed raw rows in the target at the end;
            ``None`` when a stopped run could not read them.
        unprocessed_span:      First and last UTC date those rows fall on.
        start_note:            Why ``since`` stood in for the source's oldest
            row, when it had to.
        stopped:               The error that stopped the run, if one did.
    """

    dry_run: bool = False
    source: str = ""
    target: str = ""
    since: str = ""
    until: str = ""
    dates: list[DateResult] = field(default_factory=list)
    dates_remaining: int = 0
    hours_compared: int = 0
    unprocessed_remaining: int | None = 0
    unprocessed_span: tuple[str, str] | None = None
    start_note: str | None = None
    stopped: str | None = None

    @property
    def rows_copied(self) -> int:
        return sum(date_result.rows_copied for date_result in self.dates)

    @property
    def hours_copied(self) -> int:
        return sum(date_result.hours_copied for date_result in self.dates)

    @property
    def hours_read(self) -> int:
        return sum(date_result.hours_read for date_result in self.dates)

    @property
    def rows_dropped(self) -> int:
        return sum(date_result.rows_dropped for date_result in self.dates)

    @property
    def review_hours(self) -> list[HourResult]:
        return [
            hour
            for date_result in self.dates
            for hour in date_result.hours
            if hour.outcome in REVIEW_OUTCOMES
        ]

    @property
    def nothing_verified(self) -> bool:
        """Rows were copied and not one hour could be checked against a count.

        A check that compared nothing has not passed.
        """
        return self.rows_copied > 0 and self.hours_compared == 0

    @property
    def needs_review(self) -> bool:
        return bool(
            self.review_hours
            or self.unprocessed_remaining
            or self.nothing_verified
            or self.rows_dropped
        )

    @property
    def exit_code(self) -> int:
        if self.stopped is not None:
            return 1
        if self.dry_run:
            # A dry run copies nothing, so it has no counts and leaves no
            # rows behind. The hours it can already name are the same ones a
            # real run would list.
            return 1 if self.review_hours else 0
        return 1 if self.needs_review else 0


@dataclass(frozen=True)
class _Capture:
    """The ledger's record of one hour. ``reference`` is None when unfinished."""

    reference: int | None


@dataclass(frozen=True)
class _Prepared:
    """What is read once, before any date is touched."""

    since: date
    until: date
    columns: tuple[RawColumn, ...]
    captures: dict[str, _Capture]
    known_item_ids: frozenset[int]
    oldest_hour: str
    start_note: str | None = None


# ── The source file ───────────────────────────────────────────────────────────

def _decode_or_bytes(value: bytes) -> str | bytes:
    """Decode stored text, handing back the raw bytes when it is not UTF-8.

    The default decoder raises on fetch, which would cost a whole hour for one
    bad byte. Bytes in a text column fail the row check instead.
    """
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        return value


def open_source(path: str | Path) -> sqlite3.Connection:
    """Open the damaged file so that nothing about it can change.

    ``immutable=1`` on top of ``mode=ro``: no lock is taken and no ``-shm`` or
    ``-wal`` file appears beside it. ``query_only`` is a second refusal of
    writes on the same connection.
    """
    uri = "file:" + quote(Path(path).resolve().as_posix(), safe="/:") + "?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    conn.text_factory = _decode_or_bytes
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _open_read_only(path: str | Path) -> sqlite3.Connection:
    """Open the target for reading and leave nothing behind.

    An ordinary connection with ``query_only``, not a ``mode=ro`` one: a
    read-only open of a WAL file leaves its side files in place, and this one
    removes them on close. The caller checks the file exists first, because an
    ordinary connect would create it.
    """
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA query_only = ON;")
    return conn


def raw_columns(conn: sqlite3.Connection) -> list[RawColumn]:
    """The copied columns: every column of the raw table but ``obs_id`` and ``is_processed``.

    Read from the live table, not from the schema module, so a migrated
    database is copied in the shape it has.
    """
    return [
        RawColumn(name=row[1], declared_type=(row[2] or "").upper(), not_null=bool(row[3]))
        for row in conn.execute(f"PRAGMA table_info({RAW_TABLE});")
        if row[1] not in ("obs_id", "is_processed")
    ]


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def read_hour(
    source: sqlite3.Connection,
    columns: Sequence[RawColumn],
    hour_start: str,
    hour_end: str,
    chunk_rows: int,
) -> Iterator[list[tuple]]:
    """Yield one hour slice of the source in chunks of at most ``chunk_rows`` rows."""
    names = ", ".join(_quoted(column.name) for column in columns)
    cursor = source.execute(
        f"SELECT {names} FROM {RAW_TABLE} WHERE observed_at >= ? AND observed_at < ?;",
        (hour_start, hour_end),
    )
    while True:
        chunk = cursor.fetchmany(chunk_rows)
        if not chunk:
            return
        yield chunk


# ── The row check ─────────────────────────────────────────────────────────────

class RowChecker:
    """Decide whether one row read from the source may be written.

    A row passes only if every value has the type its column declares, with
    NULL only where the column allows it; ``RawMarketObservation``'s own rules
    hold (a known faction and source, no negative copper or count); its date
    falls inside the hour it was read for, parses, and is in UTC; and its item
    is in the target's registry.

    Every writer stores UTC, bare or with a zero offset. A date with any other
    offset still sorts inside its hour as text, but SQLite's ``DATE()``
    converts it, and the rollup would file the row under a neighbouring day.
    """

    _PYTHON_TYPES = {"TEXT": str, "INTEGER": int}

    def __init__(self, columns: Sequence[RawColumn], known_item_ids) -> None:
        index = {column.name: position for position, column in enumerate(columns)}
        self._typed = tuple(
            (position, self._PYTHON_TYPES.get(column.declared_type), column.not_null)
            for position, column in enumerate(columns)
        )
        self._faction = index.get("faction")
        self._source = index.get("source")
        self._observed = index.get("observed_at")
        self._item = index.get("item_id")
        self._non_negative = tuple(
            index[name] for name in _NON_NEGATIVE_COLUMNS if name in index
        )
        self._known_item_ids = known_item_ids
        # Every row of a capture carries one timestamp, so the last value that
        # parsed is nearly always the next one asked about.
        self._last_parsed: str | None = None

    def reason(self, row: Sequence, hour_start: str, hour_end: str) -> str | None:
        """Return why ``row`` is refused, or ``None`` when it may be written."""
        for position, expected, not_null in self._typed:
            value = row[position]
            if value is None:
                if not_null:
                    return REJECT_MISSING
            elif expected is not None and type(value) is not expected:
                return REJECT_WRONG_TYPE

        if self._faction is not None and row[self._faction] not in VALID_FACTIONS:
            return REJECT_FACTION
        if self._source is not None and row[self._source] not in VALID_SOURCES:
            return REJECT_SOURCE
        for position in self._non_negative:
            value = row[position]
            if value is not None and value < 0:
                return REJECT_NEGATIVE

        if self._observed is not None:
            observed = row[self._observed]
            if not hour_start <= observed < hour_end:
                return REJECT_HOUR
            if observed != self._last_parsed:
                try:
                    offset = datetime.fromisoformat(observed).utcoffset()
                except ValueError:
                    return REJECT_DATE
                # None for a bare timestamp and a zero timedelta for +00:00
                # or Z are both false.
                if offset:
                    return REJECT_OFFSET
                self._last_parsed = observed

        if self._item is not None and row[self._item] not in self._known_item_ids:
            return REJECT_ITEM
        return None


# ── One hour ──────────────────────────────────────────────────────────────────

Reader = Callable[
    [sqlite3.Connection, Sequence[RawColumn], str, str, int], Iterator[list[tuple]]
]


def copy_hour(
    source: sqlite3.Connection,
    target: sqlite3.Connection,
    columns: Sequence[RawColumn],
    checker: RowChecker,
    hour_start: str,
    hour_end: str,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    reader: Reader = read_hour,
    config_realms: frozenset[str] = frozenset(),
) -> HourResult:
    """Copy one hour slice in one transaction.

    Rows keep every copied column and get a new ``obs_id``; ``is_processed``
    is bound to 0 whatever the source held. A failed read of the source rolls
    the hour back and returns it as raising. An error from the target rolls
    back and propagates.

    ``MemoryError`` counts as a failed read. SQLite reports an allocation it
    cannot make that way, a damaged record can ask for one, and it is not a
    ``sqlite3.Error``.
    """
    names = ", ".join(_quoted(column.name) for column in columns)
    marks = ", ".join("?" for _ in columns)
    insert_sql = f"INSERT INTO {RAW_TABLE} ({names}, is_processed) VALUES ({marks}, 0);"
    positions = {column.name: position for position, column in enumerate(columns)}
    source_at = positions.get("source")
    realm_at = positions.get("realm_slug")

    hour = HourResult(hour=hour_start[:13])
    target.execute("BEGIN IMMEDIATE;")
    try:
        chunks = iter(reader(source, columns, hour_start, hour_end, chunk_rows))
        while True:
            try:
                chunk = next(chunks)
            except StopIteration:
                break
            except (sqlite3.Error, MemoryError) as exc:
                target.rollback()
                return HourResult(
                    hour=hour.hour,
                    outcome=OUTCOME_RAISING,
                    error=str(exc) or exc.__class__.__name__,
                )

            good = []
            for row in chunk:
                hour.rows_read += 1
                reason = checker.reason(row, hour_start, hour_end)
                if reason is not None:
                    hour.rejected[reason] = hour.rejected.get(reason, 0) + 1
                    continue
                if source_at is not None and row[source_at] != LEDGER_SOURCE:
                    hour.other_source_rows += 1
                if realm_at is not None and row[realm_at] not in config_realms:
                    hour.other_realm_rows += 1
                good.append(row)
            target.executemany(insert_sql, good)
            hour.rows_copied += len(good)
        target.commit()
    except BaseException:
        if target.in_transaction:
            target.rollback()
        raise
    return hour


def _judge(hour: HourResult) -> str:
    """Name a copied hour's outcome from its counts.

    Rejected rows make an hour short whether or not it has a count: an hour
    whose run never finished is not excused the rows it lost.
    """
    if hour.reference is None:
        return OUTCOME_SHORT if hour.rejected else OUTCOME_UNVERIFIED
    if hour.rows_read - hour.other_source_rows != hour.reference:
        return OUTCOME_MISMATCH
    if hour.rejected:
        return OUTCOME_SHORT
    return OUTCOME_OK


# ── Before any date ───────────────────────────────────────────────────────────

def _as_date(value: date | datetime | str, name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError(f"{name} must be YYYY-MM-DD, got {value!r}") from exc
    raise ValueError(f"{name} must be YYYY-MM-DD, got {value!r}")


def _refuse_unusable_paths(source_path: Path, target_path: Path) -> None:
    if not source_path.is_file():
        raise SalvageRefusedError(f"the source {source_path} does not exist")
    if not target_path.is_file():
        raise SalvageRefusedError(f"the target {target_path} does not exist")
    if os.path.samefile(source_path, target_path):
        raise SalvageRefusedError(
            f"the source and the target are the same file ({target_path}); "
            "the salvage would normalize and roll up inside the file it is "
            "meant only to read"
        )
    for suffix in ("-wal", "-journal"):
        side = Path(str(source_path) + suffix)
        if side.is_file() and side.stat().st_size > 0:
            raise SalvageRefusedError(
                f"{side.name} is not empty: the source was not closed clean or "
                "something has it open, and an immutable open reads the file "
                "without it"
            )


def load_captures(
    source: sqlite3.Connection, start_iso: str, end_iso: str
) -> dict[str, _Capture]:
    """Read the source's ledger for the range, one entry per captured hour.

    The reference for an hour is the sum of ``rows_processed`` over the
    distinct finished ingest runs that captured it. One run in the hour that
    never finished, or that was not an ingest run, leaves it with no
    reference at all.
    """
    per_hour: dict[str, dict[object, int | None]] = {}
    for fetched_at, run_id, status, rows, stage in source.execute(
        _LEDGER_SQL, (LEDGER_SOURCE, start_iso, end_iso)
    ):
        if type(fetched_at) is not str:
            continue
        finished = (
            run_id is not None
            and status == "success"
            and stage == COUNTING_STAGE
            and type(rows) is int
        )
        key = run_id if run_id is not None else object()
        per_hour.setdefault(fetched_at[:13], {})[key] = rows if finished else None
    return {
        hour: _Capture(
            reference=None if None in runs.values() else sum(runs.values())
        )
        for hour, runs in per_hour.items()
    }


def _prepare(
    source: sqlite3.Connection,
    target_path: Path,
    since: date | None,
    until: date,
) -> _Prepared:
    target = _open_read_only(target_path)
    try:
        columns = tuple(raw_columns(target))
        known_item_ids = frozenset(
            row[0] for row in target.execute("SELECT item_id FROM items;")
        )
    finally:
        target.close()
    if not columns:
        raise SalvageRefusedError(f"the target has no {RAW_TABLE} table")

    try:
        source_names = {row[1] for row in source.execute(f"PRAGMA table_info({RAW_TABLE});")}
        missing = [column.name for column in columns if column.name not in source_names]
        if missing:
            raise SalvageRefusedError(
                f"the source's {RAW_TABLE} has no column {', '.join(missing)}"
            )
        if not _has_observed_index(source):
            raise SalvageRefusedError(
                f"the source's {RAW_TABLE} has no index on observed_at; every hour "
                "probe would scan the whole table"
            )
        since, oldest_hour, start_note = _starting_point(source, since)
        captures = load_captures(source, since.isoformat(), until.isoformat())
    except sqlite3.Error as exc:
        raise SalvageRefusedError(f"the source could not be read: {exc}") from exc

    return _Prepared(
        since=since,
        until=until,
        columns=columns,
        captures=captures,
        known_item_ids=known_item_ids,
        oldest_hour=oldest_hour,
        start_note=start_note,
    )


def _has_observed_index(source: sqlite3.Connection) -> bool:
    """True when a whole-table index on the raw table leads with ``observed_at``.

    Read from the index list, not from a query plan: plan wording moves
    between SQLite versions, and a check that misread it would refuse a good
    source with no way past it.
    """
    indexes = source.execute(f"PRAGMA index_list({RAW_TABLE});").fetchall()
    for _, name, _, _, partial in indexes:
        if partial:
            continue
        first = source.execute(f"PRAGMA index_info({_quoted(name)});").fetchone()
        if first is not None and first[2] == "observed_at":
            return True
    return False


def _starting_point(
    source: sqlite3.Connection, since: date | None
) -> tuple[date, str, str | None]:
    """Where the range starts, the oldest hour to expect rows in, and a note.

    Both come from the source's oldest raw row. When that row cannot be
    established (the read raises, the table is empty, or its date does not
    parse), ``since`` stands in for it and the note says why; with no
    ``since`` there is nothing to start from and the run is refused.

    The read is the leftmost entry of the ``observed_at`` index, which is
    where the oldest hour sits, and the oldest hour is the one the prune has
    been failing on. If the damage there is a bad page, this read meets it
    first, so it must not be able to refuse a run that named its start.
    """
    problem = None
    oldest = None
    oldest_date = None
    try:
        oldest = source.execute(_OLDEST_ROW_SQL).fetchone()[0]
    except (sqlite3.Error, MemoryError) as exc:
        problem = f"the source's oldest row could not be read ({exc})"
    else:
        if oldest is None:
            problem = "the source holds no raw rows"
        else:
            try:
                oldest_date = date.fromisoformat(oldest[:10])
            except (TypeError, ValueError):
                problem = f"the source's oldest row has an unreadable date ({oldest!r})"

    if problem is None:
        return (since if since is not None else oldest_date), oldest[:13], None
    if since is None:
        raise SalvageRefusedError(f"{problem}, so nothing says where to start; pass --since")
    return since, f"{since.isoformat()}T00", f"{problem}; --since is taken as the start"


def _slices(current: date) -> list[tuple[str, str]]:
    """The 24 half-open hour slices of one UTC date."""
    following = current + timedelta(days=1)
    return hour_slices(f"{current.isoformat()}T00:00:00", f"{following.isoformat()}T00:00:00")


def _probe_source(source: sqlite3.Connection, start: str, end: str) -> bool | str:
    """True or False for whether the source holds the hour, or its error text."""
    try:
        return bool(source.execute(_HOUR_EXISTS_SQL, (start, end)).fetchone()[0])
    except (sqlite3.Error, MemoryError) as exc:
        return str(exc) or exc.__class__.__name__


def _captured_on(prepared: _Prepared, iso: str) -> tuple[int, int, int]:
    """What the ledger records for one date: rows, hours with a count, hours captured."""
    captures = [
        capture for hour, capture in prepared.captures.items() if hour.startswith(iso)
    ]
    counted = [capture.reference for capture in captures if capture.reference is not None]
    return sum(counted), len(counted), len(captures)


def _rollup_rows(conn: sqlite3.Connection, realms: Sequence[str], current: date) -> int:
    """Rows the item rollup holds for the date on the config realms only.

    Reading each realm's own rows keeps a corrupt rollup row on some other
    realm from counting as a rollup for this date.
    """
    return sum(rollup_gap(conn, realm, current, current)[0].rollup_rows for realm in realms)


def _absent_hour(
    prepared: _Prepared, hour: str, in_source: bool | str
) -> HourResult | None:
    """Judge an hour the target lacks without copying it. None means copy it or say nothing.

    An hour with a capture on record and rows in neither file is missing. The
    ledger row is written in the transaction that writes the rows, so the
    rows existed whether or not the run went on to record its count; only a
    finished capture of zero rows has nothing to lose. Hours before the
    source's oldest row are the prune's work and are not listed.
    """
    capture = prepared.captures.get(hour)
    if isinstance(in_source, str):
        return HourResult(hour=hour, outcome=OUTCOME_RAISING, error=in_source)
    if not in_source:
        if (
            capture is not None
            and (capture.reference is None or capture.reference > 0)
            and hour >= prepared.oldest_hour
        ):
            return HourResult(hour=hour, outcome=OUTCOME_MISSING, reference=capture.reference)
        return HourResult(hour=hour, outcome=OUTCOME_OK)
    if capture is None:
        return HourResult(hour=hour, outcome=OUTCOME_NO_CAPTURE)
    return None


# ── The stage ─────────────────────────────────────────────────────────────────

class SalvageObservationsStage(PipelineStage):
    """Copy, normalize and roll up the hours only the damaged file holds.

    Returns the number of raw rows copied. The breakdown is left on
    ``self.result`` for the CLI to report.
    """

    stage_name = STAGE_NAME

    def __init__(self, config, db_path: str | None = None) -> None:
        super().__init__(config, db_path)
        self.result = SalvageResult()

    def _execute(
        self,
        run: RunMetadata,
        *,
        source: sqlite3.Connection,
        prepared: _Prepared,
        limit_days: int | None = None,
        chunk_rows: int = DEFAULT_CHUNK_ROWS,
        reader: Reader = read_hour,
        **kwargs,
    ) -> int:
        """Salvage every date in the prepared range.

        Args:
            run:        In-progress :class:`RunMetadata` (mutable).
            source:     The damaged file, from :func:`open_source`.
            prepared:   The range, columns, ledger and registry read up front.
            limit_days: Stop after this many dates that had work.
            chunk_rows: Rows per read of the source.
            reader:     How an hour is read; injectable so a test can fail one.

        Returns:
            Number of raw rows copied.
        """
        # Written before any work, as ingest does, so a run that dies leaves a
        # row behind. _persist_run logs its own failures, hence the check.
        self._persist_run(run)
        if run.run_id is None:
            raise RuntimeError("the salvage run row could not be written; nothing was copied")

        result = self.result
        checker = RowChecker(prepared.columns, prepared.known_item_ids)
        realms = list(self.config.realms.defaults)
        lock_path = Path(self.db_path).parent / ".hourly.lock"
        worked = 0
        current = prepared.since
        while current < prepared.until:
            if limit_days is not None and worked >= limit_days:
                result.dates_remaining = (prepared.until - current).days
                break
            date_result = DateResult(obs_date=current.isoformat())
            try:
                # The lock is taken before coverage is read, as the drain does.
                with hourly_lock(
                    lock_path,
                    wait_seconds=self.config.cloud_sync.lock_wait_seconds,
                    owner=LOCK_OWNER,
                ):
                    self._salvage_date(
                        source, prepared, checker, realms, current, date_result,
                        chunk_rows, reader,
                    )
            finally:
                if date_result.reportable:
                    result.dates.append(date_result)
            if date_result.had_work:
                worked += 1
            current += timedelta(days=1)

        self._read_leftovers()
        return result.rows_copied

    def plan(self, source: sqlite3.Connection, prepared: _Prepared,
             limit_days: int | None = None) -> None:
        """Fill ``self.result`` with what a run would do, writing nothing.

        No run row, no lock, and the target on a ``query_only`` connection.
        """
        result = self.result
        realms = list(self.config.realms.defaults)
        target = _open_read_only(self.db_path)
        try:
            worked = 0
            current = prepared.since
            while current < prepared.until:
                if limit_days is not None and worked >= limit_days:
                    result.dates_remaining = (prepared.until - current).days
                    break
                date_result = DateResult(obs_date=current.isoformat())
                slices = _slices(current)
                held = [
                    bool(target.execute(_HOUR_EXISTS_SQL, bounds).fetchone()[0])
                    for bounds in slices
                ]
                date_result.hours_held = sum(held)
                if not any(held) and self._mark_skipped(
                    target, prepared, realms, current, date_result
                ):
                    result.dates.append(date_result)
                    current += timedelta(days=1)
                    continue
                for (start, end), in_target in zip(slices, held, strict=True):
                    if in_target:
                        continue
                    hour = start[:13]
                    judged = _absent_hour(prepared, hour, _probe_source(source, start, end))
                    if judged is None:
                        judged = HourResult(
                            hour=hour,
                            outcome=OUTCOME_WOULD_COPY,
                            reference=prepared.captures[hour].reference,
                        )
                    if judged.outcome != OUTCOME_OK:
                        date_result.hours.append(judged)
                if date_result.reportable:
                    result.dates.append(date_result)
                if date_result.had_work:
                    worked += 1
                current += timedelta(days=1)
        finally:
            target.close()

    # ── Steps ─────────────────────────────────────────────────────────────────

    def _salvage_date(
        self,
        source: sqlite3.Connection,
        prepared: _Prepared,
        checker: RowChecker,
        realms: list[str],
        current: date,
        date_result: DateResult,
        chunk_rows: int,
        reader: Reader,
    ) -> None:
        from wow_forecaster.db.connection import get_connection

        iso = current.isoformat()
        following = (current + timedelta(days=1)).isoformat()
        slices = _slices(current)

        with self._connect(get_connection) as conn:
            held = [
                bool(conn.execute(_HOUR_EXISTS_SQL, bounds).fetchone()[0])
                for bounds in slices
            ]
            date_result.hours_held = sum(held)
            if not any(held) and self._mark_skipped(
                conn, prepared, realms, current, date_result
            ):
                logger.info(
                    "Salvage %s skipped | rollup rows=%d captured=%d",
                    iso, date_result.rollup_rows, date_result.captured_rows,
                )
                return

            for (start, end), in_target in zip(slices, held, strict=True):
                if in_target:
                    continue
                hour = self._salvage_hour(
                    source, conn, prepared, checker, realms, start, end, chunk_rows, reader
                )
                if hour.outcome != OUTCOME_OK or hour.rows_read:
                    date_result.hours.append(hour)

            pending = conn.execute(_PENDING_ON_DATE_SQL, (iso, following)).fetchone()[0]
            unprocessed_before = (
                conn.execute(_UNPROCESSED_COUNT_SQL).fetchone()[0] if pending else 0
            )

        if pending:
            date_result.rows_normalized = self._normalize_date(
                prepared, checker, current, date_result, unprocessed_before
            )

        # A fresh connection with nothing open on it, so the rollup's
        # BEGIN IMMEDIATE is not refused behind a read left over from above.
        with self._connect(get_connection) as conn:
            for realm in realms:
                written = backfill_rollups(
                    conn, realm, start=current, end=current, only_behind=True
                )
                if written.written:
                    date_result.rollup_written = True
            if date_result.reportable:
                self._read_date_report(conn, realms, iso, following, date_result)

    def _normalize_date(
        self,
        prepared: _Prepared,
        checker: RowChecker,
        current: date,
        date_result: DateResult,
        unprocessed_before: int,
    ) -> int:
        """Normalize one date as of itself and return the rows it normalized.

        A failure here stops the run: the next date's baseline rests on this
        date's rollup. One kind is worked past first. If the date's own
        unprocessed rows include some that fail the row check, they are what
        normalize raised on or would raise on next; they are dropped and
        normalize runs once more. A second failure, or a first one with
        nothing to drop, stops the run as before.
        """
        try:
            run = NormalizeStage(config=self.config, db_path=self.db_path).run(as_of=current)
            return run.rows_processed or 0
        except Exception:
            dropped = self._drop_damaged_pending(prepared, checker, current)
            if not dropped:
                raise
            date_result.dropped = dropped
            logger.warning(
                "Salvage %s | normalize failed; dropped after copy=%d %s; normalizing again",
                current.isoformat(), sum(dropped.values()), dropped,
            )

        NormalizeStage(config=self.config, db_path=self.db_path).run(as_of=current)
        # The first attempt may have committed batches before it raised, so
        # the second one's own count is not the date's.
        return unprocessed_before - self._count_unprocessed() - sum(dropped.values())

    def _drop_damaged_pending(
        self, prepared: _Prepared, checker: RowChecker, current: date
    ) -> dict[str, int]:
        """Delete the date's unprocessed rows that fail the row check.

        Returns how many went, by reason; empty when none fail, or when the
        rows cannot be read at all, which leaves the caller's own error to
        stand. Text is decoded per value here too, since a byte that is not
        UTF-8 is one of the things normalize raises on.
        """
        from wow_forecaster.db.connection import get_connection

        iso = current.isoformat()
        following = (current + timedelta(days=1)).isoformat()
        names = ", ".join(_quoted(column.name) for column in prepared.columns)
        dropped: dict[str, int] = {}
        doomed: list[tuple[int]] = []
        try:
            with self._connect(get_connection) as conn:
                conn.text_factory = _decode_or_bytes
                cursor = conn.execute(
                    f"SELECT obs_id, {names} FROM {RAW_TABLE} "
                    "WHERE is_processed = 0 AND observed_at >= ? AND observed_at < ?;",
                    (iso, following),
                )
                for row in cursor:
                    # The bounds are the ones the rows were selected by, so
                    # the hour rule cannot fire: this asks about the values.
                    reason = checker.reason(row[1:], iso, following)
                    if reason is not None:
                        dropped[reason] = dropped.get(reason, 0) + 1
                        doomed.append((row[0],))
                if doomed:
                    conn.execute("BEGIN IMMEDIATE;")
                    conn.executemany(
                        f"DELETE FROM {RAW_TABLE} WHERE obs_id = ? AND is_processed = 0;",
                        doomed,
                    )
        except sqlite3.Error as exc:
            logger.warning(
                "Salvage %s | the unprocessed rows could not be re-checked: %s", iso, exc
            )
            return {}
        return dropped

    def _count_unprocessed(self) -> int:
        from wow_forecaster.db.connection import get_connection

        with self._connect(get_connection) as conn:
            return conn.execute(_UNPROCESSED_COUNT_SQL).fetchone()[0]

    def _mark_skipped(
        self,
        conn: sqlite3.Connection,
        prepared: _Prepared,
        realms: list[str],
        current: date,
        date_result: DateResult,
    ) -> bool:
        """Skip a date that has a rollup and no raw rows. True when skipped.

        That is a date already salvaged and since pruned, and copying it again
        would only be undone by the next prune. The rollup has to be of a size
        with what the ledger recorded: one stray rollup row on a date that was
        never salvaged would otherwise skip the whole date. With captures on
        record and no count among them there is nothing to hold the rollup
        against, and the date is not skipped.
        """
        rollup_total = _rollup_rows(conn, realms, current)
        if rollup_total == 0:
            return False
        captured, counted_hours, captured_hours = _captured_on(prepared, current.isoformat())
        if captured_hours and (
            counted_hours == 0 or rollup_total * THIN_ROLLUP_FACTOR < captured
        ):
            date_result.thin_rollup = (rollup_total, captured)
            logger.warning(
                "Salvage %s not skipped | rollup rows=%d against captured=%d",
                current.isoformat(), rollup_total, captured,
            )
            return False
        date_result.skipped = True
        date_result.rollup_rows = rollup_total
        date_result.captured_rows = captured
        return True

    def _salvage_hour(
        self,
        source: sqlite3.Connection,
        conn: sqlite3.Connection,
        prepared: _Prepared,
        checker: RowChecker,
        realms: list[str],
        start: str,
        end: str,
        chunk_rows: int,
        reader: Reader,
    ) -> HourResult:
        hour = start[:13]
        judged = _absent_hour(prepared, hour, _probe_source(source, start, end))
        if judged is not None:
            if judged.outcome != OUTCOME_OK:
                logger.warning(
                    "Salvage %s %s%s", hour, judged.outcome,
                    f": {judged.error}" if judged.error else "",
                )
            return judged

        copied = copy_hour(
            source, conn, prepared.columns, checker, start, end,
            chunk_rows=chunk_rows, reader=reader, config_realms=frozenset(realms),
        )
        if copied.outcome == OUTCOME_RAISING:
            logger.warning("Salvage %s raising: %s", hour, copied.error)
            return copied

        copied.reference = prepared.captures[hour].reference
        copied.outcome = _judge(copied)
        if copied.reference is not None:
            self.result.hours_compared += 1
        logger.info(
            "Salvage %s %s | read=%d copied=%d rejected=%d reference=%s",
            hour, copied.outcome, copied.rows_read, copied.rows_copied,
            copied.rows_rejected, copied.reference,
        )
        return copied

    def _read_date_report(
        self,
        conn: sqlite3.Connection,
        realms: list[str],
        iso: str,
        following: str,
        date_result: DateResult,
    ) -> None:
        for realm in realms:
            gap = rollup_gap(conn, realm, iso, iso)[0]
            date_result.gap_states[realm] = gap.state.value
            date_result.non_outliers += gap.normalized_rows
            date_result.outliers += conn.execute(
                _OUTLIER_COUNT_SQL, (realm, iso, following)
            ).fetchone()[0]
            date_result.fully_flagged_items += conn.execute(
                _FULLY_FLAGGED_SQL, (realm, iso, following, iso)
            ).fetchone()[0]
        logger.info(
            "Salvage %s | copied=%d normalized=%d outliers=%d of %d | "
            "fully flagged items=%d | %s",
            iso, date_result.rows_copied, date_result.rows_normalized,
            date_result.outliers, date_result.outliers + date_result.non_outliers,
            date_result.fully_flagged_items, date_result.gap_states,
        )

    def _read_leftovers(self) -> None:
        """Count the unprocessed rows left in the target and the dates they span."""
        from wow_forecaster.db.connection import get_connection

        with self._connect(get_connection) as conn:
            count = conn.execute(_UNPROCESSED_COUNT_SQL).fetchone()[0]
            self.result.unprocessed_remaining = count
            if count:
                oldest, newest = conn.execute(
                    f"SELECT MIN(observed_at), MAX(observed_at) FROM {RAW_TABLE} "
                    "WHERE is_processed = 0;"
                ).fetchone()
                self.result.unprocessed_span = (str(oldest)[:10], str(newest)[:10])

    def read_leftovers_after_stop(self) -> None:
        """Count what a stopped run left unprocessed.

        The date loop reads this itself when it completes. A run that stopped
        never got there, and zero would be a claim nothing checked: the crash
        path in #175 decides its next command on this number. If the count
        cannot be read either, it is left as ``None`` and the error that
        stopped the run stays the one reported.
        """
        try:
            self._read_leftovers()
        except sqlite3.Error as exc:
            logger.warning("Salvage | the unprocessed rows could not be counted: %s", exc)
            self.result.unprocessed_remaining = None
            self.result.unprocessed_span = None

    def _connect(self, get_connection):
        return get_connection(
            self.db_path,
            wal_mode=self.config.database.wal_mode,
            busy_timeout_ms=self.config.database.busy_timeout_ms,
        )


def salvage_observations(
    config,
    *,
    from_db: str | Path,
    until: date | str,
    since: date | str | None = None,
    dry_run: bool = False,
    limit_days: int | None = None,
    db_path: str | None = None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    reader: Reader | None = None,
) -> SalvageResult:
    """Run one salvage and return its :class:`SalvageResult`.

    The CLI entry point, mirroring ``sync_stage.sync_snapshots``.

    Args:
        config:     Loaded application config.
        from_db:    The damaged file to read.
        until:      Exclusive last UTC date.
        since:      First UTC date; the source's oldest raw row when omitted.
        dry_run:    Report what would be copied and write nothing: no run
            row, no lock, the target on a read-only connection.
        limit_days: Stop after this many dates that had work.
        db_path:    The target; the configured database when omitted.
        chunk_rows: Rows per read of the source.
        reader:     Override for how an hour is read (tests).

    Returns:
        The result. A run that stopped on an error, a dry run included, is
        returned with ``stopped`` set and is not raised, so the caller can
        still report the dates that finished and the rows left unprocessed.

    Raises:
        SalvageRefusedError: Before anything is written, when the source is
            missing, is the target, has a pending WAL or journal, lacks a
            column or an index on ``observed_at``, or has no oldest row to
            start from and ``since`` was not given.
        ValueError:     For a date that is not ``YYYY-MM-DD``.
    """
    until_date = _as_date(until, "until")
    since_date = _as_date(since, "since") if since is not None else None
    if limit_days is not None and limit_days < 1:
        raise ValueError(f"limit_days must be at least 1, got {limit_days}")

    target_path = Path(db_path or config.database.db_path)
    source_path = Path(from_db)
    _refuse_unusable_paths(source_path, target_path)

    source = open_source(source_path)
    try:
        prepared = _prepare(source, target_path, since_date, until_date)
        stage = SalvageObservationsStage(config=config, db_path=str(target_path))
        result = stage.result
        result.dry_run = dry_run
        result.source = str(source_path)
        result.target = str(target_path)
        result.since = prepared.since.isoformat()
        result.until = prepared.until.isoformat()
        result.start_note = prepared.start_note

        if dry_run:
            try:
                stage.plan(source, prepared, limit_days)
            except Exception as exc:
                # A dry run has no run row to mark; it ends the way a real
                # run does, so the caller prints one kind of failure.
                logger.error("Salvage dry run FAILED: %s", exc, exc_info=True)
                result.stopped = str(exc) or exc.__class__.__name__
            return result

        try:
            stage.run(
                source=source,
                prepared=prepared,
                limit_days=limit_days,
                chunk_rows=chunk_rows,
                reader=reader or read_hour,
            )
        except Exception as exc:
            # PipelineStage.run has already logged it and marked the run row
            # failed. KeyboardInterrupt and SystemExit are not Exceptions and
            # pass straight through.
            result.stopped = str(exc) or exc.__class__.__name__
            stage.read_leftovers_after_stop()
        return result
    finally:
        source.close()
