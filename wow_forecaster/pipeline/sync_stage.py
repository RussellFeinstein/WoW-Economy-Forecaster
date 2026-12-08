"""
SyncSnapshotsStage — drain cloud-captured snapshots into the local database.

The desktop half of issue #43.  ``cloud_fetch`` uploads an hourly commodities
snapshot to R2 from GitHub Actions; this stage lists what is there, skips
everything already covered locally, and runs the rest through the same ingest
path a live fetch uses, then normalizes and rolls up.

Why it exists: the commodities endpoint serves only the *current* snapshot, so
an hour missed while the machine slept is unrecoverable from the API.  Draining
the bucket is the only way those hours reach the database.

Design notes:

- **Object selection is pure and lives in** :mod:`wow_forecaster.ingestion.cloud_sync`.
  This module holds the database work only.
- **Idempotent.**  Re-running inserts nothing: already-ingested objects are
  filtered by local snapshot path, and hours the desktop captured itself are
  filtered by UTC hour.
- **Three-phase connections**, as in ``IngestStage``: a short read connection for
  the item FK guard, no connection held during downloads, and a short write
  connection per object.
- **Partial failure is per object.**  A corrupt or unreadable object is logged,
  recorded as a failure, and skipped; it is never marked ingested, so the next
  run retries it.  One bad object does not abandon the rest of the backlog.
- **Holds the hourly lock** for the write phase so a catch-up run and an
  overrunning hourly run never write concurrently.
- **The run row is written first, inside the lock** (issue #180), so every
  ledger row names the call that wrote it.  ``PipelineStage.run()`` writes
  that row only after ``_execute`` returns; its write at the end is now an
  update of the same row.  A call that cannot write the row raises before
  it does anything else.  A call that is killed leaves the row reading
  ``started`` with a count of zero: its ledger rows say which objects it
  committed, and only the raw table says how many rows those were.  A call
  that finished and then failed its last write reads the same, so
  ``started`` means that write did not happen, and ``success`` means the
  stage returned, not that every step in it worked.
- **Every call finishes what an earlier call left, not only its own ingest**
  (issue #179).  The ledger marks an object ingested as soon as its rows are
  in, so a call that fails or dies after that leaves rows and dates no later
  call selects anything for.  The order inside the lock is: normalize the
  rows already waiting, ingest what was selected, normalize those, then roll
  up every date from ``since`` to today, and every date the call put rows on,
  that is behind.  The write goes through ``backfill_rollups(only_behind=
  True)``, one behind date at a time.  A date that is level, would shrink or
  has no normalized rows is left alone, and one that would shrink is always
  named.
- **A normalize that fails stops the call's writes.**  If the rows already
  waiting cannot be normalized, nothing is ingested; if the new rows cannot,
  nothing is rolled up.  The cause is not known inside the call, and the next
  write belongs after someone has looked at why.  A failure that repeats (one
  row damaged after it was written) is not repaired here: the call says how
  many rows wait and on which dates.
- **Rollups are written for the config realms only.**  Rows on any other
  realm are ingested, normalized and named on the result.
- A behind date older than ``since`` that this call put no rows on is not
  looked at; ``backfill-rollups --dry-run`` shows the whole retained range.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from wow_forecaster.ingestion.cloud_sync import (
    SyncResult,
    download_snapshot,
    hourly_lock,
    list_objects_since,
    make_s3_client,
    resolve_s3_env,
    select_objects_to_ingest,
)
from wow_forecaster.models.meta import RunMetadata
from wow_forecaster.pipeline.base import PipelineStage
from wow_forecaster.pipeline.ingest import parse_blizzard_records

logger = logging.getLogger(__name__)

SOURCE = "blizzard_api"

# _persist_run logs the exception and returns, so the raise cannot carry the
# cause, and a busy database and a damaged one call for different responses.
# The log goes to stdout and the log file and this message to stderr, so it
# names the line by its words and not by where it sits.  "At the start of the
# call", because the stage wrapper tries the write again as the call ends, and
# when that succeeds this text is stored on the row it wrote.
RUN_ROW_NOT_WRITTEN = (
    "the sync run row could not be written at the start of the call, so "
    "nothing was ingested; the cause is on the log line that says "
    "'Failed to persist RunMetadata'"
)


def _is_iso_date(text: str) -> bool:
    """True for ``YYYY-MM-DD`` and nothing else.

    A waiting row's date is read out of the database as text.  One that was
    damaged out of its date is still counted as waiting, but it is not handed
    to the rollup, which would refuse the whole range on it.
    """
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except (TypeError, ValueError):
        return False
    return len(text) == 10


class SyncSnapshotsStage(PipelineStage):
    """Ingest cloud-captured snapshots that the local pipeline has not seen.

    Returns the number of raw observations inserted.  The full breakdown is left
    on ``self.result`` for the CLI to report.
    """

    stage_name = "sync_snapshots"

    def __init__(self, config, db_path: str | None = None) -> None:
        super().__init__(config, db_path)
        self.result = SyncResult()
        self._s3: Any | None = None
        self._bucket: str = ""

    def _execute(
        self,
        run: RunMetadata,
        *,
        since: datetime | None = None,
        dry_run: bool = False,
        limit: int | None = None,
        now: datetime | None = None,
        s3: Any | None = None,
        env: dict[str, str] | None = None,
        **kwargs,
    ) -> int:
        """Drain the bucket into the database.

        Args:
            run:     In-progress :class:`RunMetadata` (mutable).
            since:   Oldest capture to consider.  Defaults to
                ``cloud_sync.max_backfill_days`` before ``now``, and is always
                clamped forward to the retention cutoff.  Aware values are
                converted to naive UTC.
            dry_run: Report what would be ingested and touch nothing.
            limit:   Cap on objects ingested this run; overrides the config
                default.  ``0`` or negative means no cap.
            now:     Injectable clock for tests; aware values are converted
                to naive UTC.
            s3:      Injectable S3 client for tests.
            env:     Injectable resolved credentials for tests.

        Returns:
            Number of raw market observations inserted.
        """
        from wow_forecaster.utils.time_utils import utcnow

        cfg = self.config.cloud_sync
        result = self.result
        result.dry_run = dry_run

        # The stage runs on naive UTC end to end (the database stores naive
        # ISO strings; select_objects_to_ingest() strips key timestamps to
        # naive), but utcnow() is aware, so the default clock and any aware
        # caller input are normalized here at the boundary.
        now = now or utcnow()
        if now.tzinfo is not None:
            now = now.astimezone(UTC).replace(tzinfo=None)
        retention_cutoff = now - timedelta(
            days=self.config.retention.raw_snapshot_days
        )
        if since is None:
            since = now - timedelta(days=cfg.max_backfill_days)
        elif since.tzinfo is not None:
            since = since.astimezone(UTC).replace(tzinfo=None)
        # Never look past the retention horizon: the pruner deletes those rows
        # by observed_at on the next hourly run (API ToS section 2.r).
        since = max(since, retention_cutoff)

        max_objects = cfg.max_objects_per_run if limit is None else limit
        if max_objects is not None and max_objects <= 0:
            max_objects = None

        env = env or resolve_s3_env()
        self._bucket = env["bucket"]
        self._s3 = s3 if s3 is not None else make_s3_client(env)

        logger.info(
            "Listing cloud snapshots from %s to %s (bucket=%s)",
            since.isoformat(timespec="seconds"),
            now.isoformat(timespec="seconds"),
            self._bucket,
        )
        keys = list_objects_since(self._s3, self._bucket, since, now)
        result.listed = len(keys)

        if dry_run:
            selected = self._select(keys, since, now, retention_cutoff, max_objects)
            self._log_selection(selected, since)
            self._preview(selected, since, now)
            return 0

        # The lock is taken before coverage is read, not after: an hourly run
        # finishing in between would otherwise cover an hour this run already
        # decided to ingest.
        lock_path = self._lock_path()
        with hourly_lock(lock_path, wait_seconds=cfg.lock_wait_seconds):
            # The run row goes in first, so every ledger row this call writes
            # can name it (issue #180).  The stage wrapper writes the row only
            # after _execute returns, which left every ledger row with no run.
            # Inside the lock, so an hourly run is not holding the database.
            # The daily run's stages write without taking this lock, and
            # _persist_run logs a failure and returns: hence the check.  A
            # call with no run row would write its ledger rows with no run
            # again and say nothing.  Every call is checked, also one with
            # only an earlier call's rows to finish.
            self._persist_run(run)
            if run.run_id is None:
                raise RuntimeError(RUN_ROW_NOT_WRITTEN)

            selected = self._select(keys, since, now, retention_cutoff, max_objects)
            self._log_selection(selected, since)

            # Rows an earlier call left go first (issue #179).  The ledger marks
            # an object ingested as soon as its rows are in, so a call that
            # failed or died after that leaves rows and dates no later call
            # would select anything for.  Every call finishes them, and does it
            # before it ingests: if those rows cannot be normalized, a call
            # that ingested first would add another chunk of raw rows on every
            # rerun and never reach a rollup.
            left = self._waiting_by_date()
            realms: set[str] = set()
            dates: set[str] = set()
            ready = self._normalize() if left else True
            if not ready:
                result.ingest_skipped = bool(selected)
            elif selected:
                known_item_ids = self._load_known_item_ids()
                realms, dates = self._ingest_objects(selected, run, known_item_ids)
                if result.observations_inserted:
                    ready = self._normalize()

            if ready:
                touched = dates | {key for key, _ in left if _is_iso_date(key)}
                self._rollup(realms, touched, since, now)
            else:
                self._note_waiting()

        return result.observations_inserted

    # ── Steps ─────────────────────────────────────────────────────────────────

    def _select(self, keys, since, now, retention_cutoff, max_objects):
        """Read local coverage and pick the objects to ingest."""
        from wow_forecaster.db.connection import get_connection
        from wow_forecaster.db.repositories.ingestion_repo import (
            IngestionSnapshotRepository,
        )
        from wow_forecaster.db.repositories.market_repo import (
            MarketObservationRepository,
        )

        with self._connect(get_connection) as conn:
            already = IngestionSnapshotRepository(conn).get_ingested_paths_since(
                SOURCE, since
            )
            hours = MarketObservationRepository(conn).get_covered_hours(
                SOURCE, since, now
            )

        selected, skips = select_objects_to_ingest(
            keys,
            raw_dir=self.config.data.raw_dir,
            already_ingested=already,
            hours_covered=hours,
            retention_cutoff=retention_cutoff,
            max_objects=max_objects,
        )
        self.result.selected = len(selected)
        self.result.skips = skips
        self.result.truncated = skips.over_limit > 0
        return selected

    def _load_known_item_ids(self) -> set[int]:
        """Phase 1: short read connection for the FK guard set."""
        from wow_forecaster.db.connection import get_connection
        from wow_forecaster.db.repositories.item_repo import ItemRepository

        with self._connect(get_connection) as conn:
            known = ItemRepository(conn).get_all_item_ids()
        logger.info("SyncSnapshotsStage: %d known items in registry", len(known))
        return known

    def _ingest_objects(
        self,
        selected,
        run: RunMetadata,
        known_item_ids: set[int],
    ) -> tuple[set[str], set[str]]:
        """Download and persist each object; return realms and dates touched."""
        from wow_forecaster.db.connection import get_connection
        from wow_forecaster.db.repositories.ingestion_repo import (
            IngestionSnapshot,
            IngestionSnapshotRepository,
        )
        from wow_forecaster.db.repositories.market_repo import (
            MarketObservationRepository,
        )
        from wow_forecaster.ingestion.snapshot import compute_hash

        env_bucket = self._bucket
        realms: set[str] = set()
        dates: set[str] = set()
        result = self.result

        for obj in selected:
            try:
                # Phase 2: network, no connection held.
                envelope, raw_bytes = download_snapshot(self._s3, env_bucket, obj.key)
                records = envelope["data"]

                obj.local_path.parent.mkdir(parents=True, exist_ok=True)
                obj.local_path.write_bytes(raw_bytes)

                observations, skipped_fk = parse_blizzard_records(
                    records, obj.captured_at, known_item_ids
                )

                # Phase 3: short write connection for this object's rows.
                with self._connect(get_connection) as conn:
                    IngestionSnapshotRepository(conn).insert(
                        IngestionSnapshot(
                            snapshot_id=None,
                            run_id=run.run_id,
                            source=SOURCE,
                            endpoint=f"r2://{env_bucket}/{obj.key}",
                            snapshot_path=str(obj.local_path),
                            content_hash=compute_hash(envelope),
                            record_count=len(records),
                            success=True,
                            error_message=None,
                            fetched_at=obj.captured_at,
                        )
                    )
                    inserted = MarketObservationRepository(conn).insert_raw_batch(
                        observations
                    )
                    conn.commit()

                result.ingested += 1
                result.observations_inserted += inserted
                result.items_skipped_fk += skipped_fk
                realms.update(o.realm_slug for o in observations)
                dates.add(obj.captured_at.date().isoformat())
                logger.info(
                    "Ingested %s | %d records | inserted=%d | skipped_missing_items=%d",
                    obj.key, len(records), inserted, skipped_fk,
                )

            except Exception as exc:
                # Not recorded as ingested, so the next run retries this object.
                result.failures.append((obj.key, str(exc)))
                logger.error("Failed to ingest %s: %s", obj.key, exc, exc_info=True)

        result.dates_touched = sorted(dates)
        return realms, dates

    def _normalize(self) -> bool:
        """Run NormalizeStage over every unprocessed row.  True on success.

        The count added to the result is the rows it took, read before and
        after, and not the run's own total: a run that fails after committing
        batches has taken rows and returns nothing.
        """
        from wow_forecaster.pipeline.normalize import NormalizeStage

        before = self._count_waiting()
        try:
            NormalizeStage(config=self.config, db_path=self.db_path).run()
            succeeded = True
        except Exception as exc:
            # No rollup is written in a call whose normalize failed, and
            # nothing more is ingested: the cause is not known here, and the
            # next write belongs after someone has looked.  Recorded as a
            # failure so the CLI exits nonzero.
            self.result.failures.append(("normalize", str(exc)))
            logger.error("NormalizeStage failed: %s", exc, exc_info=True)
            succeeded = False
        after = self._count_waiting()
        if before is not None and after is not None:
            self.result.normalized_rows += before - after
            logger.info("Normalized %d observations", before - after)
        return succeeded

    def _count_waiting(self) -> int | None:
        """Raw rows normalize has not taken, or None when that cannot be read."""
        import sqlite3

        from wow_forecaster.db.connection import get_connection
        from wow_forecaster.db.repositories.market_repo import (
            MarketObservationRepository,
        )

        try:
            with self._connect(get_connection) as conn:
                return MarketObservationRepository(conn).count_unprocessed()
        except sqlite3.Error as exc:
            logger.error("Could not count unprocessed rows: %s", exc)
            return None

    def _waiting_by_date(self) -> list[tuple[str, int]]:
        """Unprocessed raw rows by the date text they carry, oldest first."""
        from wow_forecaster.db.connection import get_connection
        from wow_forecaster.db.repositories.market_repo import (
            MarketObservationRepository,
        )

        with self._connect(get_connection) as conn:
            return MarketObservationRepository(conn).get_unprocessed_dates()

    def _note_waiting(self) -> None:
        """After a failed normalize, put what is still waiting on the result.

        A count that cannot be read is recorded as None and printed as such.
        Zero would say the rows were taken.
        """
        import sqlite3

        try:
            waiting = self._waiting_by_date()
        except sqlite3.Error as exc:
            logger.error("Could not read the unprocessed rows: %s", exc)
            self.result.rows_waiting = None
            return
        self.result.rows_waiting = sum(count for _, count in waiting)
        self.result.rows_waiting_dates = [key for key, _ in waiting]

    def _rollup(
        self,
        realms: set[str],
        touched: set[str],
        since: datetime,
        now: datetime,
    ) -> None:
        """Roll up every date this call owes a rollup (issue #179).

        The dates looked at are every date from ``since`` to today, plus the
        dates this call put rows on (``touched``: the dates it ingested and
        the dates of rows an earlier call left, which may be older than
        ``since``).  Without the second part a call would normalize rows on a
        date and leave it with no rollup and no word about it.

        Each date's gap is read with no lock.  Only a date that is behind goes
        to ``backfill_rollups(only_behind=True)``, alone, which reads its gap
        again and writes under one ``BEGIN IMMEDIATE`` (issue #177).  Handing
        that function the whole range would count every date under the write
        lock, behind or not, in transactions that follow one another with no
        gap another writer can use; the daily run's stages write without
        taking the hourly lock and give up on a busy database after 30 seconds.
        One date at a time also means a failure part way leaves the dates
        already written on the result.

        Rollups are written for the config realms only.  A realm string read
        out of an object is not a reason to create a durable rollup row for
        it; rows on any other realm are ingested, normalized and named on the
        result.

        A date left unwritten is reported when it would shrink, on every call:
        no date in this range is ever part pruned (the pruner's cutoff is a
        calendar date and that date is kept whole), so a rollup above its
        normalized rows means a damaged count or lost rows.  A date with no
        rows that count is reported only when this call put rows on it, since
        an empty date in the range is ordinary.
        """
        from wow_forecaster.db.connection import get_connection
        from wow_forecaster.db.rollup import (
            RollupGapState,
            backfill_rollups,
            rollup_gap,
        )

        result = self.result
        config_realms = list(self.config.realms.defaults)
        result.other_realms = sorted(realms - set(config_realms))

        days = sorted(touched | self._days_in_range(since, now))
        written: set[str] = set()
        try:
            with self._connect(get_connection) as conn:
                for realm in config_realms:
                    for obs_date in days:
                        gap = rollup_gap(conn, realm, obs_date, obs_date)[0]
                        if gap.state is RollupGapState.BEHIND:
                            done = backfill_rollups(
                                conn, realm, start=obs_date, end=obs_date, only_behind=True
                            )
                            if done.written:
                                written.add(obs_date)
                                logger.info(
                                    "Rollup written for realm=%s date=%s", realm, obs_date
                                )
                                continue
                            # Another writer moved it between the two reads.
                            gap = done.skipped[0]
                        if self._is_reported(gap, touched):
                            result.dates_not_rolled_up.append(
                                (
                                    realm,
                                    gap.obs_date,
                                    gap.state.value,
                                    gap.normalized_rows,
                                    gap.rollup_rows,
                                )
                            )
        except Exception as exc:
            result.failures.append(("rollup", str(exc)))
            logger.error("Rollup step failed: %s", exc, exc_info=True)
        result.dates_rolled_up = sorted(written)

    @staticmethod
    def _days_in_range(since: datetime, now: datetime) -> set[str]:
        """Every UTC date from ``since`` to ``now``; none when since is later."""
        days: set[str] = set()
        day = since.date()
        while day <= now.date():
            days.add(day.isoformat())
            day += timedelta(days=1)
        return days

    @staticmethod
    def _is_reported(gap, touched: set[str]) -> bool:
        """Whether a date left unwritten belongs in the summary."""
        from wow_forecaster.db.rollup import RollupGapState

        if gap.state is RollupGapState.WOULD_SHRINK:
            return True
        return gap.state is RollupGapState.NO_SOURCE_ROWS and gap.obs_date in touched

    def _preview(self, selected, since: datetime, now: datetime) -> None:
        """Fill the result with what a real run would act on.  Reads only.

        ``dates_would_roll_up`` is the dates of the objects selected, the
        dates of raw rows still waiting for normalize, and the dates in range
        that are behind now.  The waiting rows matter after a call that died
        between ingest and normalize: its objects are on the ledger and so
        select nothing, and nothing is behind yet because nothing is
        normalized.  What normalize will flag is not knowable here, so this
        is the list of dates a real run would look at, not a count.
        """
        from wow_forecaster.db.connection import get_connection
        from wow_forecaster.db.rollup import RollupGapState, rollup_gap

        result = self.result
        waiting = self._waiting_by_date()
        result.rows_waiting = sum(count for _, count in waiting)
        result.rows_waiting_dates = [key for key, _ in waiting]

        left = {key for key, _ in waiting if _is_iso_date(key)}
        owed = {obj.captured_at.date().isoformat() for obj in selected} | left
        days = sorted(owed | self._days_in_range(since, now))
        with self._connect(get_connection) as conn:
            for realm in self.config.realms.defaults:
                for obs_date in days:
                    gap = rollup_gap(conn, realm, obs_date, obs_date)[0]
                    if gap.state is RollupGapState.BEHIND:
                        owed.add(obs_date)
                    elif gap.state is RollupGapState.WOULD_SHRINK:
                        result.dates_not_rolled_up.append(
                            (
                                realm,
                                gap.obs_date,
                                gap.state.value,
                                gap.normalized_rows,
                                gap.rollup_rows,
                            )
                        )
        result.dates_would_roll_up = sorted(owed)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _connect(self, get_connection):
        return get_connection(
            self.db_path,
            wal_mode=self.config.database.wal_mode,
            busy_timeout_ms=self.config.database.busy_timeout_ms,
        )

    def _lock_path(self):
        from pathlib import Path

        return Path(self.db_path).parent / ".hourly.lock"

    def _log_selection(self, selected, since) -> None:
        result = self.result
        logger.info(
            "Cloud snapshots: listed=%d selected=%d since=%s | skipped: %s",
            result.listed, len(selected), since.date().isoformat(),
            result.skips.summary(),
        )
        if result.truncated:
            logger.warning(
                "Capped at %d objects this run; %d more are waiting and will be "
                "picked up by the next run",
                len(selected), result.skips.over_limit,
            )


def sync_snapshots(
    config,
    *,
    since: datetime | None = None,
    dry_run: bool = False,
    limit: int | None = None,
    db_path: str | None = None,
    now: datetime | None = None,
    s3: Any | None = None,
    env: dict[str, str] | None = None,
) -> SyncResult:
    """Run one catch-up sync and return its :class:`SyncResult`.

    The CLI entry point, mirroring ``durable_backup.run_backup``.
    """
    stage = SyncSnapshotsStage(config=config, db_path=db_path)
    stage.run(since=since, dry_run=dry_run, limit=limit, now=now, s3=s3, env=env)
    return stage.result
