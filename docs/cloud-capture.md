# Cloud snapshot capture design

Status: accepted 2026-07-12. Decision record for issue [#41](https://github.com/RussellFeinstein/WoW-Economy-Forecaster/issues/41); implemented by [#42](https://github.com/RussellFeinstein/WoW-Economy-Forecaster/issues/42) (fetcher) and consumed by [#43](https://github.com/RussellFeinstein/WoW-Economy-Forecaster/issues/43) (catch-up ingestion). Part of milestone M0.5.

## Problem

The Blizzard commodities endpoint serves only the current snapshot. Any hour that is not captured is gone: there is no history API to backfill from. Capture currently runs on the desktop through Task Scheduler, so a machine that is asleep (until #40 lands), powered off, or mid-reinstall loses hours permanently. The 96-day outage documented in #1 and #2 was a software failure, but the same loss happens whenever the machine is simply not on.

This design moves hourly capture to infrastructure that is always on, at zero monthly cost, without weakening the compliance position (Blizzard API ToS 2.r: raw API data is deleted within 30 days).

## Measured sizing

Numbers from a real snapshot (`commodities_us_20260415T111711Z.json`, the last hour captured before the outage):

| Measure | Value |
|---|---|
| Raw envelope JSON | 58,942,006 bytes (56.2 MiB) |
| Records | 313,695 |
| gzip level 9 | 2,297,647 bytes (2.2 MiB), 25.7x |
| gzip level 6 | 2,444,275 bytes (2.3 MiB), 24.1x |
| Rolling 30-day window at level 9 (720 objects) | ~1.5 GiB |

The envelope is indent-formatted JSON with repeated keys, which is why gzip does so well. At ~1.5 GiB per rolling 30-day window, a 10 GB free tier holds the full window with over 6x headroom. Uncompressed (~42 GB per window) no free tier fits, so the fetcher always compresses.

**The table above is a April 2026 measurement and the market has since shrunk.** Re-measured 2026-07-29 from `ingestion_snapshots`, 74 direct-API commodity snapshots since 07-25 run **232,449 to 270,196 records, averaging 254,011**, and the objects in the bucket over the same period run 1.55 to 1.81 MiB gzipped (231 objects sampled for #42's acceptance on 07-27, median 1.68 MiB). The shrink is market-wide and shows identically on both capture paths, so it is not a capture defect. The sizing conclusions are unaffected, and so is the 50,000 sanity floor, which still sits well under the observed minimum.

## Decisions

### Runner: GitHub Actions scheduled workflow

The repo is public, so Actions minutes on standard runners are free. The job needs no state between runs, secrets live in the repository secret store, the workflow file is versioned next to the code it runs, and every run leaves a visible log. Failure notifications are built in.

Accepted caveats, with mitigations under Failure visibility below:

- Cron is best effort, and GitHub delivers only about 11 of 24 hourly firings for this repo, deterministically (measured across three days; #67). Densifying the schedule does not help: the cap is on run delivery, not on schedule expressions. The fix is an external trigger (see Trigger below), with the schedule here kept as a single :06 fallback and alarm. Duplicate snapshots within an hour coexist under timestamped keys and stay inside the lifecycle window (worst case a few objects per hour x ~1.9 MB x 30 days, comfortably inside the free tier).
- Scheduled workflows are disabled after 60 days without repository activity. GitHub emails a warning first, and `gh workflow enable "Cloud snapshot capture"` turns it back on. The repo is under active development through M6, so this is a documented recovery path rather than an expected event.
- Scheduled workflows run only from the default branch. The schedule does not fire until the workflow file lands on `main` (see Activation checklist).

Rejected:

- Supabase pg_cron + Edge Function: Supabase Storage free tier is 1 GB, below the ~1.5 GiB window even compressed, and it adds a second platform for no gain.
- Always-free VM (Oracle Cloud and similar): real cron with no keepalive concern, but it adds an account, OS patching, and credential handling on a box nobody maintains. Too much operational surface for one hourly HTTP call.

### Trigger: external Cloudflare Worker cron (added 2026-07-23, issue #83)

The runner decision above assumed GitHub's own `schedule:` cron would fire the job hourly. It does not. Measured across all runs on three consecutive days, GitHub delivered only about 11 of 24 hourly firings for this repo, in the same dead windows each day, and #67's densification to `16,36,56` changed nothing (07-22 delivered 11 runs from 72 slots). The limiter is on run delivery, not on schedule expressions, so cron density is a dead lever and the 20-distinct-hours gap guard cannot pass on GitHub cron alone.

`workflow_dispatch` runs, by contrast, are created on demand and start within about a second (every activation dispatch on 07-20 fired instantly). So the trigger moves off GitHub's schedule:

- A Cloudflare Worker cron on the account that already holds the R2 buckets POSTs `workflow_dispatch` at :16 and :46. Source and deploy steps: [../cloud-trigger/](../cloud-trigger/). It authenticates with a fine-grained PAT scoped to this repo with the Actions permission set to read and write, stored as an encrypted Worker secret (`GH_PAT`), never in the repo. The PAT is the first credential that grants control *into* GitHub rather than access *out* to a data source; a leak lets an attacker trigger this one workflow and nothing else.
- The GitHub `schedule:` is thinned to a single `:06` firing. It is both a redundant fallback and the dead-man alarm: if the Worker or its PAT dies, capture falls back to GitHub-only delivery (~11 hours a day), the gap guard drops below 20 distinct hours, and the runs go red. The guard floor stays at 20 deliberately; a floor the failure mode can satisfy would hide the failure.

Rejected: a hosted cron service (cron-job.org and similar) POSTing the dispatch directly. It needs no code, but a third-party service would store the GitHub PAT in its config, a larger blast radius than a Cloudflare Worker secret, and it adds another account. Rejected: the Worker doing the full capture itself (Blizzard fetch, gzip, R2 PUT via a native binding). It would eliminate the S3 credentials and GitHub entirely, but it reimplements the Blizzard client and the snapshot envelope in JavaScript (two implementations to keep in sync), and the ~59 MB raw payload is risky to fetch and gzip inside a free Worker's 128 MB memory and CPU-time limits. Keeping "Worker triggers, Actions captures" leaves one Python capture path and stays inside every limit.

### Storage: Cloudflare R2, private bucket

S3-compatible API (boto3 works unchanged), 10 GB-month free storage, object lifecycle rules, and no egress fees. Zero egress matters because the catch-up path (#43) downloads the backlog to the desktop; on R2 that download is free at any size and any frequency.

Backblaze B2 is the fallback: also S3-compatible with lifecycle rules and a 10 GB free tier, with free egress capped at 3x stored bytes per day (still comfortable here). The fetcher speaks the S3 API through a configurable endpoint, so switching providers is a secrets change, not a code change.

### Fetcher: reuse the package, not a parallel implementation

The workflow installs the package without dependencies (`pip install --no-deps .` plus `httpx` and `boto3`) and runs `python -m wow_forecaster.ingestion.cloud_fetch`. The module reuses `BlizzardClient.fetch_commodities()`, `build_snapshot_path()`, and `save_snapshot()`, so cloud objects carry the same envelope the local pipeline writes, by construction rather than by convention.

The import chain for those modules is stdlib-only (httpx is imported lazily inside methods), which is what makes the no-deps install work. If a future refactor adds a heavy import to that chain, the hourly workflow fails loudly and the email says why.

## Object layout and envelope

Bucket keys mirror the local snapshot layout under `data/raw/snapshots/`:

```
blizzard_api/YYYY/MM/DD/commodities_us_<YYYYMMDDTHHMMSS>Z.json.gz
```

Each object is the standard snapshot envelope, gzipped:

```json
{
  "_meta": {
    "source": "blizzard_api",
    "type": "commodities",
    "region": "us",
    "is_fixture": false,
    "run_slug": "gha_<actions_run_id>",
    "fetcher": "cloud",
    "written_at": "2026-07-12T14:16:05Z"
  },
  "data": [ { "item_id": 190396, "realm_slug": "us", "buyout": 0, "bid": 0,
              "unit_price": 1000, "quantity": 25, "time_left": "VERY_LONG" }, ... ]
}
```

`run_slug` carries the Actions run ID for provenance, and `fetcher: "cloud"` lets #43 and audits distinguish cloud objects from desktop captures. Data records have the same seven keys local ingest writes. Catch-up is therefore: download, gunzip, drop the file into the local layout, replay through the existing ingest path.

## Compliance mapping

| Requirement | Mechanism |
|---|---|
| Raw API data deleted within 30 days (ToS 2.r) | Bucket lifecycle rule deletes objects at 30 days. Deletion is infrastructure, not another scheduled job that can die silently. |
| No redistribution of raw API data | The bucket is private. Nothing raw is committed to the (public) repo. |
| Credentials never in the repo | Blizzard and R2 credentials are GitHub Actions secrets, added by hand in repo settings. The fetcher reads them from the environment and never prints values; missing variables are reported by name only. |

## Failure visibility

The outage in #1 happened because a failure path exited 0. Every failure path here is loud:

- A fetch, sanity, or upload failure exits nonzero, the run shows red, and GitHub emails the failure to the last committer of the workflow's cron line.
- A sanity check refuses snapshots with implausibly few records (default minimum 50,000 against a normal 230,000 to 270,000 as of late July 2026), so an API brownout cannot quietly store an empty hour.
- After each upload, the run lists the trailing three day-prefixes (today, yesterday, day before yesterday) and fails (exit 3, snapshot already uploaded) when the trailing 24 hours cover fewer than 20 distinct capture hours. Counting distinct hours instead of raw objects keeps the guard meaning "hours are being missed" no matter how many triggers fire per hour (the Worker's :16/:46 plus the :06 fallback; #83), where a gappy day can still hold plenty of objects. A silent cron skip therefore surfaces within an hour, on the next run that does fire. The third prefix exists so the just-after-midnight window still sees objects older than 24 hours; with two prefixes that window misread sparse days as bootstrap (#68).
- Residual blind spots, accepted: an outage of 48+ hours empties all listed prefixes and still looks like bootstrap on resume (the failed runs during it already emailed), and an Actions-platform outage stops the alerting along with the capture. Once #43 lands, the local health check (#5) adds an independent second check: newest-cloud-object age, measured from the desktop.

## Activation checklist (manual, one time)

Steps for the repo owner; none of them belong in git:

1. Create a Cloudflare R2 bucket (private, default settings), for example `wow-forecaster-snapshots`.
2. Add a lifecycle rule on the bucket: delete objects 30 days after creation.
3. Create an R2 API token scoped to that bucket with read and write access.
4. Add six repository secrets: `BLIZZARD_CLIENT_ID`, `BLIZZARD_CLIENT_SECRET`, `SNAPSHOT_S3_ENDPOINT` (the account R2 endpoint URL), `SNAPSHOT_S3_BUCKET`, `SNAPSHOT_S3_ACCESS_KEY_ID`, `SNAPSHOT_S3_SECRET_ACCESS_KEY`.
5. Done 2026-07-12: the workflow reached `main` with the #10 merge and was then disabled by hand so the schedule cannot fire before the secrets exist. After step 4, enable it: `gh workflow enable "Cloud snapshot capture"` (or the Actions tab).
6. Trigger once by hand (Actions tab, Cloud snapshot capture, Run workflow) and confirm the object appears in the bucket at a plausible size (1.5 to 2.5 MiB; 1.55 to 1.81 MiB observed in late July 2026).
7. Deploy the trigger Worker (issue #83), so capture no longer depends on GitHub's schedule. Create a fine-grained PAT scoped to this repo with the Actions permission set to read and write, and **set its expiration to none**: GitHub's creation UI defaults that dropdown to 30 days, which is how the first token expired unannounced on 2026-08-22 (the reasoning for choosing no expiration, and the rotation procedure, are in [../cloud-trigger/README.md](../cloud-trigger/README.md)). Then from [../cloud-trigger/](../cloud-trigger/): `wrangler secret put GH_PAT` (paste the PAT), `wrangler deploy`. The non-secret config is already in `wrangler.toml`. Confirm with `wrangler tail wow-forecaster-cloud-trigger` and the Actions tab that dispatch runs appear at :16 and :46.
8. Acceptance per #42/#83: a rolling 24 hours covers at least 20 distinct capture hours and the gap guard exits 0; killing the Worker or its PAT drops delivery to fallback-only and trips the guard red within a day; one forced failure (for example, temporarily rename a secret) produces the failure email; lifecycle deletion verified on a short-TTL test prefix or a manually aged object.

## Draining the bucket: `sync-snapshots` (issue #43)

Capture is only half the loop. The desktop drains what the cloud stored with `wowfc sync-snapshots`, implemented as [wow_forecaster/ingestion/cloud_sync.py](../wow_forecaster/ingestion/cloud_sync.py) (listing, download, selection) and [wow_forecaster/pipeline/sync_stage.py](../wow_forecaster/pipeline/sync_stage.py) (the database work). The split is deliberate: selection is a pure function over key names, so the ordering and deduplication rules are testable without S3 or SQLite.

Each object is downloaded, gunzipped, and written to disk **verbatim** at the path `build_snapshot_path()` would have produced, so the original `_meta` block survives and provenance records that the snapshot came from the cloud fetcher. Records then go through the same `parse_blizzard_records()` the live path uses (extracted to module level from `IngestStage` for exactly this reason), followed by normalization and the rollup of every date owed one (see "Dates owed a rollup" below).

### Local activation checklist (manual, one time)

This is the counterpart to the cloud-side checklist above, and it is what `sync-snapshots` points you at when it exits with `Missing required environment variables for cloud snapshot sync`. Steps for whoever runs the desktop; none of them belong in git:

1. Install the read dependency: `pip install -e ".[cloud]"` (boto3, from the `[cloud]` extra).
2. Create an R2 API token scoped **read-only** to the snapshots bucket. Deliberately a different token from the capture workflow's, which needs write access, and from the durable backup's `BACKUP_S3_*`, which points at an entirely different bucket. The desktop only ever reads here.
3. Add four variables to `.env` at the repo root, which is gitignored. Placeholder forms are in `.env.example`:

   ```
   SNAPSHOT_S3_ENDPOINT=https://<account>.r2.cloudflarestorage.com
   SNAPSHOT_S3_BUCKET=<the capture bucket, not the backup bucket>
   SNAPSHOT_S3_ACCESS_KEY_ID=<read-only token key>
   SNAPSHOT_S3_SECRET_ACCESS_KEY=<read-only token secret>
   ```

   `SNAPSHOT_S3_REGION` is optional and defaults to `auto`. The names are explicit rather than boto3's bare `AWS_*` because a desktop may have unrelated AWS credentials in its environment; `cloud_fetch` keeps using `AWS_*` because that is boto3's standard resolution on the Actions runner, where nothing competes for it.

4. Verify without writing anything: `wowfc sync-snapshots --dry-run`. It should list candidate objects and report what it would skip.

Until step 3 is done the command exits 1 and names every missing variable, never their values. **A green test suite is not evidence this works:** every test runs against a stub S3 client, so the first real proof is a `--dry-run` against the live bucket.

### Selection rules, and why each exists

Applied in order:

1. **Unparseable keys are ignored.** Foreign objects in the bucket are not our business.
2. **Captures older than the retention window are dropped.** `SnapshotPruner` deletes rows by `observed_at` on the next hourly run, so ingesting them would write rows destined for immediate deletion (ToS 2.r).
3. **Objects already ingested are dropped**, matched on the derived local snapshot path. This is what keeps a re-run from ingesting an object twice.
4. **UTC hours that already hold observations are dropped.** This is the load-bearing one. `fetched_at` is client-side wall clock, not the AH snapshot's own modification time, so the desktop's `:16` run and the Worker's `:16` dispatch produce two records of the *same* underlying snapshot with timestamps seconds apart, and nothing else would dedupe them.
5. **One object per UTC hour survives, the earliest.** The bucket holds two or three captures an hour; ingesting all of them would silently multiply the sample density of catch-up hours relative to every hour the desktop captured itself.
6. **Oldest first**, so rolling normalization stats and daily rollups build forward chronologically.
7. **Capped at `cloud_sync.max_objects_per_run`.** The remainder is logged and picked up next run. A capped run must never read as a complete one.

### Bounds and defaults

`max_backfill_days` defaults to 3 rather than the full retention window. On the first run after credentials are added, nothing is recorded as ingested, so an unbounded default would pull every object in the bucket (hundreds, at ~250K records each) in a single pass, on a machine with a documented history of instability under sustained multi-GB writes. Longer recoveries are an explicit `--since`, run with someone watching.

### Concurrency

The write phase holds `data/db/.hourly.lock`, the same lock `run_hourly.bat` takes. Bulk inserts here run to hundreds of thousands of rows and can exceed the 30s busy timeout, so SQLite's own serialization is not sufficient. The semantics mirror the bat with one deliberate difference: a fresh lock makes the bat skip, but makes this **wait, then fail loudly**. A skipped hourly run costs one sample; a skipped catch-up would leave a whole night unrecovered, and an exit-0 skip is precisely what hid the 96-day outage.

### Partial failure

A corrupt, truncated, or malformed object is logged, recorded as a failure, and skipped. It is never written to `ingestion_snapshots`, so the next run retries it. One bad object does not abandon the rest of the backlog, and the command exits nonzero when any object failed.

### Dates owed a rollup (issue #179)

The ledger marks an object ingested as soon as its rows are in. Through v2.17.0 a call that found nothing to select returned at once, and so did a call whose selected objects all failed, both before normalize and the rollup. A call that had ingested and then failed in normalize or in the rollup, or died between them, was therefore never finished: every later call selected nothing and returned. On a machine that crashes mid-run that is the ordinary failure, not a rare one.

Every call now runs the same steps under the lock, whether or not it ingests anything:

1. **Normalize the rows already waiting**, the ones an earlier call left.
2. **Ingest** whatever was selected, and **normalize** that.
3. **Roll up** every date that is behind, among the dates from `--since` to today and the dates the call put rows on. The write is `backfill_rollups(only_behind=True)`, called for one behind date at a time, which reads the date's gap again and writes under one `BEGIN IMMEDIATE` (issue #177). A date that is level, would shrink, or has no normalized rows is left alone.

The choices in that, and the reason for each:

- **Rows already waiting go before the ingest.** If they cannot be normalized, the call ingests nothing. A call that ingested first would add another chunk of raw rows on every rerun of the same failure, a day of hours at a time in a recovery, and never reach a rollup.
- **A normalize that fails stops the call's writes.** No rollup is written after it. The cause is not known inside the call, and the duplicate key of 2026-10-12 was an upsert into a rollup table whose index was already damaged. The summary prints `Not normalized` with the rows waiting and their dates, and the count of rows normalized is what was taken, also by a run that failed after committing batches.
- **The dates a call put rows on are rolled up even when they are older than `--since`.** Normalize takes every waiting row whatever its date, so without this a call would normalize rows on a date and leave it with no rollup and no word about it.
- **The range is read with no lock, and only a behind date takes the write lock.** `backfill_rollups` counts each date under `BEGIN IMMEDIATE`, behind or not, and its transactions follow one another with no gap another writer can use, so handing it the whole range holds the write lock for the range in effect. The daily run's stages write without taking the hourly lock and give up on a busy database after 30 seconds. (An earlier version of this page named the backup here too. The backup only reads this file, through an attached connection, and in WAL mode a reader neither blocks a writer nor waits for one.) One date at a time also means a rollup that fails part way still reports the dates it wrote.
- **Rollups are written for the config realms only.** A realm string read out of an object is not a reason to create a durable rollup row for it, which is the rule the salvage follows. Rows on another realm are ingested and normalized, and the realm is printed as `Other realms`.
- **A date that would shrink is printed on every call**, as `Not rolled up` with both counts, at exit 0. Nothing in the drain's range is ever part pruned: the pruner's cutoff is a calendar date, that date is kept whole, and the range starts on it. So a rollup above its normalized rows is never routine here; it means a damaged count or lost rows. A date with no rows that count is printed only when the call put rows on it, since an empty date in the range is ordinary.
- **`Dates ingested` and `Dates rolled up` are separate lines.** The summary used to print the ingested dates under `Dates rolled up`, including after a failed normalize.

Limits:

- **A failure that repeats is not repaired by running the command again.** One raw row damaged after it was written makes normalize raise on every call. The drain then ingests nothing and says how many rows wait and on which dates; it has no equivalent of the salvage's drop of damaged rows.
- **A behind date older than `--since` that the call put no rows on is not looked at.** The default looks back `max_backfill_days` (3). `backfill-rollups --dry-run` shows the whole retained range.
- **The drain normalizes against the wall clock**, the 30 days before now, not before the day it is draining.

`--dry-run` reports what a real run would act on: `Would roll up` lists the dates of the objects it selected, the dates of rows waiting, and the dates behind now; `Not rolled up` names any date that would shrink; and `Not normalized` gives the count and dates of raw rows waiting. The waiting rows are what show a call that died between ingest and normalize, since its objects are on the ledger and select nothing, and nothing is behind until something is normalized. A dry run takes no lock and writes no data; it does record its own run row.

### The run behind a ledger row (issue #180)

Every row the drain writes to `ingestion_snapshots` carries the id of the `sync_snapshots` run that wrote it. Through v2.17.1 none did. The stage passed `run_id=run.run_id` on every insert, but the run row is inserted by the stage wrapper after the stage returns, so the id was empty for the whole call.

The run row is now written first, inside the lock, and the write at the end updates that same row. What follows from that:

- **A call that cannot write its run row does nothing else.** That holds for a call that would ingest and for one that would only finish an earlier call's rows. The helper that writes the row logs a failure and returns, so the stage checks the id and stops with `the sync run row could not be written at the start of the call`. The cause is on the log line that says `Failed to persist RunMetadata`: the log goes to stdout and `data/logs/forecaster.log`, and the `[ERROR]` line goes to stderr, so the two are not always next to each other. `database is locked` on that line means another process had the database; nothing was written and the same command can be run again. Any other cause is a failed call, and the check the runbook asks for after one comes first.
- **The lock does not rule this out.** The hourly lock keeps out the hourly run, the salvage and another drain. The daily run's stages write without taking it, so the early write can wait on one of them and give up after 30 seconds. The write is tried again as the call ends, so against a database that stays busy the refusal takes about a minute to appear. If that second try gets through, the refused call does have a run row: it reads `failed` and carries the message above.
- **The id means the row is there.** The helper used to take the id from the insert, ahead of the commit. A commit that failed (a write error, a full disk) was rolled back and the id stayed, so a check on the id passed with no row behind it, and the ledger rows that followed either failed their foreign key or pointed at whichever run took that id next. The id is now handed over only after the commit, for every stage that uses the helper.
- **A call that is killed leaves a run row.** It reads `started` with a count of zero, and each object the call committed has a ledger row pointing at it. Before, a killed drain left no run row at all.
- **`started` and `success` say less than they seem to.** `started` means the write at the end did not happen: the call was killed, or it finished and that one write failed. `success` means the stage returned. A call that printed failures and exited 1 is recorded `success` as well, which is older than this fix. The exit code and the printed summary say whether a call was clean; the run row says which call wrote which objects.
- **The count is the rows a finished call inserted.** When it is written it equals the raw rows in the hours that call's ledger rows name. It is not kept in step afterwards: the prune removes rows and leaves the count, and a rebuild that drops ledger rows leaves the earlier run's count as it was. A killed call's row never got its count, so for its objects only the raw table says how many rows there were.

The rows written before this fix keep an empty `run_id`. There is nothing to fill them from.

## Out of scope, noted for later

- Capturing the API's `Last-Modified` response header into `_meta` would let the catch-up path dedupe on the AH snapshot's own identity rather than on the UTC hour, which is a coarser proxy. `BlizzardClient` discards headers today, and changing `observed_at` semantics would touch the whole history, so the hour rule stands.
- Per-realm (non-commodity) auctions, EU region, and news capture stay desktop-only until there is a reason to move them.
