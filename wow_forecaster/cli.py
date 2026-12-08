"""
WoW Economy Forecaster — CLI entry point.

All commands follow this pattern:
  1. Load ``AppConfig`` via ``load_config()``.
  2. Configure logging.
  3. Validate inputs.
  4. Execute action (DB init, event import, pipeline stub, etc.).
  5. Report result to stdout.

Install and run::

    pip install -e .
    wow-forecaster --help
    wow-forecaster init-db
    wow-forecaster validate-config
    wow-forecaster import-events
    wow-forecaster build-events          # seed events + impacts -> DB + Parquet
    wow-forecaster build-datasets        # requires build-events first
    wow-forecaster run-hourly-refresh
    wow-forecaster run-daily-forecast
    wow-forecaster backtest --start-date 2024-09-10 --end-date 2024-12-01
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import typer

from wow_forecaster.learning.cli import learn_app

app = typer.Typer(
    name="wow-forecaster",
    help="WoW Auction House Economy Forecaster — local-first research CLI.",
    add_completion=False,
)

# Grouped as a sub-app rather than more flat commands: this module is already
# large, and the study track is a separate concern from the pipeline. The
# learning module imports typer plus stdlib only, so registering it here costs
# nothing at startup; its loader and store are imported inside command bodies.
app.add_typer(learn_app, name="learn")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_config_or_exit(config_path: str | None = None):
    """Load AppConfig, printing a friendly error and exiting on failure."""
    from wow_forecaster.config import load_config

    try:
        cfg_path = Path(config_path) if config_path else None
        return load_config(cfg_path)
    except FileNotFoundError as exc:
        typer.echo(f"[ERROR] {exc}", err=True)
        raise typer.Exit(code=1) from None
    except Exception as exc:
        typer.echo(f"[ERROR] Config validation failed: {exc}", err=True)
        raise typer.Exit(code=1) from None


def _configure_logging(config):
    """Set up logging from config."""
    from wow_forecaster.utils.logging import configure_logging
    configure_logging(config.logging)


def _load_archetype_names(db_path: str) -> dict[int, str]:
    """Return {archetype_id: display_name} from economic_archetypes."""
    import sqlite3 as _sqlite3
    try:
        conn = _sqlite3.connect(db_path)
        rows = conn.execute(
            "SELECT archetype_id, display_name FROM economic_archetypes;"
        ).fetchall()
        conn.close()
        return {int(r[0]): r[1] for r in rows}
    except Exception:
        return {}


# ── Commands ──────────────────────────────────────────────────────────────────

@app.command("init-db")
def init_db(
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config (e.g. data/db/test.db).",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Initialize the SQLite database and apply the full schema.

    Safe to run multiple times — all DDL uses IF NOT EXISTS.
    Also runs pending schema migrations.
    """
    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.db.migrations import run_migrations
    from wow_forecaster.db.schema import ALL_TABLE_NAMES, apply_schema

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_path = db_path or config.database.db_path
    typer.echo(f"Initializing database at: {target_path}")

    with get_connection(
        target_path,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        apply_schema(conn)
        migrations_applied = run_migrations(conn)

    typer.echo(f"  Tables: {len(ALL_TABLE_NAMES)} created/verified.")
    typer.echo(f"  Migrations applied: {migrations_applied}")
    typer.echo("[OK] Database ready.")


@app.command("validate-config")
def validate_config(
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file (default: config/default.toml).",
    ),
    show_full: bool = typer.Option(
        False,
        "--full",
        help="Print full config including all fields.",
    ),
) -> None:
    """Validate the configuration file and print parsed values.

    Exits with code 1 if the config fails validation.
    """
    config = _load_config_or_exit(config_path)

    typer.echo("Configuration validated successfully.")
    typer.echo("")
    typer.echo(f"  Database path:    {config.database.db_path}")
    typer.echo(f"  Active expansion: {config.expansions.active}")
    typer.echo(f"  Transfer target:  {config.expansions.transfer_target}")
    typer.echo(f"  Default realms:   {', '.join(config.realms.defaults)}")
    typer.echo(f"  Forecast horizons:{', '.join(config.forecast.horizons)}")
    typer.echo(f"  Log level:        {config.logging.level}")
    typer.echo(f"  Debug mode:       {config.debug}")

    if show_full:
        typer.echo("")
        typer.echo("Full config (JSON):")
        typer.echo(json.dumps(config.model_dump(), indent=2, default=str))

    typer.echo("")
    typer.echo("[OK] Config valid.")


@app.command("import-events")
def import_events(
    events_file: str | None = typer.Option(
        None,
        "--file",
        "-f",
        help=(
            "Path to events file (.json or .csv). "
            "Defaults to config.data.events_seed_file."
        ),
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Validate events but do not write to the database.",
    ),
) -> None:
    """Import WoW events from a JSON or CSV file into the database.

    Accepts two file formats (detected by extension):

    \b
      .json — Array of event objects matching the WoWEvent schema.
              See config/events/tww_events.json for an example.

      .csv  — Comma-separated with header row.
              See config/events/event_import_template.csv for the schema.

    Uses UPSERT semantics — existing events with the same slug are updated.
    """
    from pydantic import ValidationError

    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.db.repositories.event_repo import WoWEventRepository
    from wow_forecaster.ingestion.event_csv import parse_event_csv
    from wow_forecaster.models.event import WoWEvent

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    events_path = Path(events_file) if events_file else Path(config.data.events_seed_file)

    if not events_path.exists():
        typer.echo(f"[ERROR] Events file not found: {events_path}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Loading events from: {events_path}")
    fmt = events_path.suffix.lower()
    validated: list[WoWEvent] = []

    if fmt == ".csv":
        try:
            validated = parse_event_csv(events_path)
        except (FileNotFoundError, ValueError) as exc:
            typer.echo(f"[ERROR] CSV parse failed:\n{exc}", err=True)
            raise typer.Exit(code=1) from None

    elif fmt == ".json":
        try:
            with open(events_path, encoding="utf-8") as f:
                raw_events = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            typer.echo(f"[ERROR] JSON parse error: {exc}", err=True)
            raise typer.Exit(code=1) from None

        if not isinstance(raw_events, list):
            typer.echo("[ERROR] JSON events file must contain an array.", err=True)
            raise typer.Exit(code=1)

        errors: list[tuple[int, str]] = []
        for i, raw in enumerate(raw_events):
            try:
                validated.append(WoWEvent(**raw))
            except (ValidationError, Exception) as exc:
                errors.append((i, str(exc)))

        if errors:
            typer.echo(f"[ERROR] {len(errors)} event(s) failed validation:", err=True)
            for idx, msg in errors[:5]:
                typer.echo(f"  Event #{idx}: {msg}", err=True)
            if len(errors) > 5:
                typer.echo(f"  ... and {len(errors) - 5} more.", err=True)
            raise typer.Exit(code=1)

    else:
        typer.echo(
            f"[ERROR] Unsupported file format '{fmt}'. Use .json or .csv.", err=True
        )
        raise typer.Exit(code=1)

    typer.echo(f"  Validated {len(validated)} event(s) from {fmt} file.")

    if dry_run:
        typer.echo("[DRY RUN] No events written to database.")
        for ev in validated:
            typer.echo(f"  {ev.slug} | {ev.event_type.value} | {ev.start_date}")
        return

    with get_connection(
        config.database.db_path,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        repo = WoWEventRepository(conn)
        for ev in validated:
            repo.upsert(ev)

    typer.echo(f"  Upserted {len(validated)} event(s) into database.")
    typer.echo("[OK] Events imported.")


@app.command("import-auctionator")
def import_auctionator(
    path: str | None = typer.Option(
        None,
        "--path",
        "-p",
        help=(
            "Path to Auctionator.lua SavedVariables file. "
            "Defaults to the standard retail WoW install location."
        ),
    ),
    realm: str = typer.Option(
        "us",
        "--realm",
        help=(
            "Realm slug to tag observations with. "
            "Use 'us' for region-wide commodity AH data (default)."
        ),
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Import Auctionator posting history into market_observations_raw.

    Parses AUCTIONATOR_POSTING_HISTORY from your Auctionator.lua
    SavedVariables file and inserts historical price records into the
    database as raw market observations.

    \b
    Why use this?
      Auctionator records every item you have posted to the AH with
      price, quantity, and Unix timestamp. A typical active account
      accumulates 6-12 months of TWW commodity price history, which
      is invaluable for model training before the Blizzard API
      starts providing snapshot data.

    \b
    Data characteristics:
      - source tag: "auctionator_posting"
      - realm_slug: "us" (region-wide commodity AH since patch 9.2.7)
      - faction:    "neutral"
      - price field: min_buyout_raw (copper)
      - quantity:    quantity_listed

    \b
    Default Lua path (retail WoW on Windows):
      C:/Program Files (x86)/World of Warcraft/_retail_/WTF/Account/
          {account}/SavedVariables/Auctionator.lua

    \b
    Requirements:
      - WoW must be closed (SavedVariables are written on exit).
      - Items must exist in the items table (init-db first).
      - Unknown item IDs are silently skipped (counted as 'skipped').

    \b
    Typical usage:
      wow-forecaster init-db
      wow-forecaster import-auctionator
      wow-forecaster build-events
      wow-forecaster build-datasets
    """
    from wow_forecaster.ingestion.auctionator_importer import (
        DEFAULT_LUA_PATH,
        import_auctionator_data,
    )

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db  = db_path or config.database.db_path
    lua_path   = Path(path) if path else DEFAULT_LUA_PATH

    typer.echo(f"import-auctionator | path={lua_path} | realm={realm} | db={target_db}")

    if not lua_path.exists():
        typer.echo(
            f"[ERROR] Auctionator.lua not found: {lua_path}\n"
            "  Make sure WoW is closed and use --path to specify the file location.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        inserted, skipped = import_auctionator_data(
            lua_path=lua_path,
            db_path=target_db,
            realm_slug=realm,
        )
    except Exception as exc:
        typer.echo(f"[ERROR] Auctionator import failed: {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(f"  Inserted: {inserted:,} observations")
    typer.echo(f"  Skipped:  {skipped:,} (unknown item IDs — run init-db to populate items table)")
    typer.echo("[OK] Auctionator import complete.")


@app.command("bootstrap-items")
def bootstrap_items_cmd(
    concurrency: int = typer.Option(
        50,
        "--concurrency",
        "-c",
        help="Max simultaneous Blizzard Item API requests (default 50).",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Seed item_categories, economic_archetypes, and items from Blizzard API.

    Run this ONCE after init-db and run-hourly-refresh (which fetches the
    commodity snapshot). This is required before build-datasets can produce
    any training rows — the ingestion FK guard drops all records for
    item IDs not registered in the items table.

    \b
    What it does:
      1. Seeds item_categories from the archetype taxonomy (10 rows).
      2. Seeds economic_archetypes from the archetype taxonomy (~37 rows).
      3. Reads unique item IDs from the latest commodity snapshot on disk.
      4. Calls the Blizzard Item API for each item to get name + class.
      5. Maps Blizzard item class/subclass to our archetype system.
      6. Inserts all items (ON CONFLICT IGNORE — safe to re-run).

    \b
    Requires:
      BLIZZARD_CLIENT_ID and BLIZZARD_CLIENT_SECRET in .env
      A commodity snapshot on disk (run 'run-hourly-refresh' first)

    \b
    Typical setup sequence:
      wowfc init-db
      wowfc run-hourly-refresh       # fetches commodity snapshot
      wowfc bootstrap-items          # seeds item registry (~2-5 min)
      wowfc run-hourly-refresh       # now inserts market observations
      wowfc import-auctionator       # backfill 12 months of posting history
      wowfc build-events
      wowfc build-datasets
    """
    import os

    from wow_forecaster.ingestion.item_bootstrapper import bootstrap_items

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    client_id     = os.environ.get("BLIZZARD_CLIENT_ID")
    client_secret = os.environ.get("BLIZZARD_CLIENT_SECRET")

    if not client_id or not client_secret:
        typer.echo(
            "[ERROR] BLIZZARD_CLIENT_ID and BLIZZARD_CLIENT_SECRET must be set in .env",
            err=True,
        )
        raise typer.Exit(code=1)

    target_db = db_path or config.database.db_path
    raw_dir   = __import__("pathlib").Path(config.data.raw_dir)

    typer.echo(
        f"bootstrap-items | concurrency={concurrency} | db={target_db}"
    )
    typer.echo("  Step 1/3: Seeding item_categories + economic_archetypes...")
    typer.echo("  Step 2/3: Fetching item metadata from Blizzard Item API...")
    typer.echo("            (this takes 2-5 minutes for ~9,000+ commodity items)")

    try:
        cats, archs, items = bootstrap_items(
            db_path=target_db,
            client_id=client_id,
            client_secret=client_secret,
            raw_dir=raw_dir,
            concurrency=concurrency,
        )
    except FileNotFoundError as exc:
        typer.echo(f"[ERROR] {exc}", err=True)
        raise typer.Exit(code=1) from None
    except Exception as exc:
        typer.echo(f"[ERROR] Bootstrap failed: {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo("")
    typer.echo(f"  item_categories:    {cats:>5}")
    typer.echo(f"  economic_archetypes:{archs:>5}")
    typer.echo(f"  items inserted:     {items:>5,}")
    typer.echo("")
    typer.echo("[OK] Item bootstrap complete.")
    typer.echo("     Run 'wowfc run-hourly-refresh' again to ingest market observations.")


@app.command("run-hourly-refresh")
def run_hourly_refresh(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug to refresh (e.g. area-52). Uses config defaults if omitted.",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print what would run without executing.",
    ),
    check_drift: bool = typer.Option(
        True,
        "--check-drift/--no-check-drift",
        help="Run drift detection after normalize (default: on).",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Run the full hourly refresh: ingest, normalize, drift check.

    \b
    Steps:
      1. IngestStage     — fetch AH snapshots (fixture mode until API keys set).
                           Per-realm failures are isolated; other realms continue.
      2. NormalizeStage  — convert copper->gold, z-score, flag outliers.
      3. Drift Check     — data drift + error drift + event shock detection.
      4. Adaptive policy — compute uncertainty multiplier from drift severity.
      5. Provenance      — record source freshness and attribution.

    \b
    Outputs:
      data/outputs/monitoring/drift_status_{realm}_{date}.json
      data/outputs/monitoring/provenance_{realm}_{date}.json

    \b
    Drift levels and effects:
      none     -> uncertainty x1.0 (no change)
      low      -> uncertainty x1.25
      medium   -> uncertainty x1.5  + retrain recommended
      high     -> uncertainty x2.0  + retrain recommended
      critical -> uncertainty x3.0  + retrain recommended

    \b
    Credential setup (.env, gitignored):
      BLIZZARD_CLIENT_ID=...         -> enables real Blizzard AH data
      BLIZZARD_CLIENT_SECRET=...

    Without credentials the pipeline runs in fixture mode (synthetic sample data).
    """
    from wow_forecaster.pipeline.orchestrator import HourlyOrchestrator

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db     = db_path or config.database.db_path
    target_realms = [realm] if realm else list(config.realms.defaults)

    typer.echo(
        f"run-hourly-refresh | realms={', '.join(target_realms)} | "
        f"check_drift={check_drift} | db={target_db}"
    )

    if dry_run:
        typer.echo("[DRY RUN] Would run:")
        typer.echo(f"  [1] IngestStage    -> realms={target_realms}")
        typer.echo("  [2] NormalizeStage -> all unprocessed raw observations")
        if check_drift:
            typer.echo("  [3] DriftChecker   -> data drift + error drift + event shock")
            typer.echo("  [4] AdaptivePolicy -> uncertainty multiplier")
            typer.echo("  [5] Provenance     -> source freshness summary")
        return

    orchestrator = HourlyOrchestrator(config=config, db_path=target_db)
    result = orchestrator.run(
        realm_slugs=target_realms,
        check_drift=check_drift,
        apply_adaptive=check_drift,
    )

    # ── Print summary ─────────────────────────────────────────────────────────
    typer.echo("")
    for rr in result.realm_results:
        status_str = "ok" if rr.success else "FAIL"
        msg = f"  Ingest [{rr.realm_slug}] {status_str} | rows={rr.rows_written}"
        if rr.error:
            msg += f" | err={rr.error}"
        typer.echo(msg)

    norm_status = "ok" if result.normalize_success else "FAIL"
    typer.echo(f"  Normalize       {norm_status} | rows={result.normalize_rows}")

    if result.drift_results:
        typer.echo("")
        typer.echo("  Drift check results:")
        for realm_slug, dr in result.drift_results.items():
            retrain_flag = " [RETRAIN RECOMMENDED]" if dr.retrain_recommended else ""
            shock_flag   = " [EVENT SHOCK]" if dr.event_shock.shock_active else ""
            typer.echo(
                f"    {realm_slug:<20} drift={dr.overall_drift_level.value:<8} "
                f"mult=x{dr.uncertainty_multiplier:.2f}{retrain_flag}{shock_flag}"
            )
            typer.echo(
                f"      data: {dr.data_drift.drift_level.value} "
                f"({dr.data_drift.n_series_drifted}/{dr.data_drift.n_series_checked} series) | "
                f"error: {dr.error_drift.drift_level.value} "
                f"(mae_ratio={dr.error_drift.mae_ratio or 'N/A'})"
            )

    if result.monitoring_files:
        typer.echo("")
        typer.echo("  Monitoring outputs:")
        for f in result.monitoring_files:
            typer.echo(f"    {f}")

    if result.errors:
        typer.echo("")
        for e in result.errors:
            typer.echo(f"  [WARN] {e}", err=True)

    typer.echo("")
    status_tag = (
        "[OK]"      if result.status == "success" else
        "[PARTIAL]" if result.status == "partial"  else
        "[FAIL]"
    )
    fixture_note = ""
    if result.status in ("success", "partial") and not any(
        rr.success for rr in result.realm_results
    ):
        fixture_note = " (fixture mode — set API keys in .env for live data)"
    typer.echo(f"{status_tag} Hourly refresh {result.status}.{fixture_note}")

    if result.status == "failed":
        raise typer.Exit(code=1)


@app.command("train-model")
def train_model(
    realm: list[str] | None = typer.Option(
        None,
        "--realm",
        help="Realm slug(s) to train for. Repeatable; uses config defaults if omitted.",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show what would train without executing.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Train LightGBM forecasting models from the latest feature Parquet.

    \b
    Steps:
      1. Locate the latest training Parquet for each realm.
      2. Apply a time-based validation split (last N days held out).
      3. Train one LightGBM model per configured horizon (1d, 7d, 28d).
      4. Write .pkl + .json artifacts to config.model.artifact_dir.
      5. Register each model in model_metadata (marking old models inactive).

    \b
    Run 'build-datasets' first to generate the training Parquet.
    """
    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.db.schema import apply_schema
    from wow_forecaster.pipeline.train import TrainStage

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db     = db_path or config.database.db_path
    target_realms = list(realm) if realm else list(config.realms.defaults)
    artifact_dir  = config.model.artifact_dir

    typer.echo(
        f"train-model | realms={', '.join(target_realms)} | "
        f"horizons={list(config.features.target_horizons_days)} | db={target_db}"
    )

    if dry_run:
        typer.echo("[DRY RUN] Would train:")
        for r in target_realms:
            typer.echo(
                f"  realm={r} | horizons={list(config.features.target_horizons_days)} | "
                f"artifacts -> {artifact_dir}"
            )
        return

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        apply_schema(conn)

    try:
        stage      = TrainStage(config=config, db_path=target_db)
        result_run = stage.run(realm_slugs=target_realms)
    except Exception as exc:
        typer.echo(f"[ERROR] Training failed: {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(
        f"  status={result_run.status} | models_trained={result_run.rows_processed}"
    )
    typer.echo("")
    typer.echo(f"[OK] Training complete. Artifacts in: {artifact_dir}")


@app.command("run-daily-forecast")
def run_daily_forecast(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug to forecast (e.g. area-52). Uses config defaults if omitted.",
    ),
    skip_train: bool = typer.Option(
        False,
        "--skip-train",
        help="Skip TrainStage and reuse the most recent model artifacts.",
    ),
    skip_recommend: bool = typer.Option(
        False,
        "--skip-recommend",
        help="Skip RecommendStage (forecast only).",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Run the full daily forecast pipeline: train -> forecast -> recommend.

    \b
    Steps:
      1. TrainStage:     Fit/update LightGBM models from the latest training Parquet.
      2. ForecastStage:  Predict prices for all archetypes (1d, 7d, 28d horizons).
      3. RecommendStage: Rank forecast outputs into buy/sell/hold/avoid recommendations.

    \b
    Outputs:
      data/outputs/model_artifacts/  -- updated .pkl model files
      data/outputs/forecasts/        -- forecast_{realm}_{date}.csv
      data/outputs/recommendations/  -- recommendations_{realm}_{date}.csv/.json

    \b
    Run 'build-datasets' first to generate the required feature Parquet files.
    Use --skip-train to reuse existing artifacts (useful for intra-day re-runs).
    """
    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.db.schema import apply_schema
    from wow_forecaster.pipeline.forecast import ForecastStage
    from wow_forecaster.pipeline.recommend import RecommendStage
    from wow_forecaster.pipeline.train import TrainStage

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db    = db_path or config.database.db_path
    target_realm = realm or config.realms.defaults[0]

    typer.echo(
        f"run-daily-forecast | realm={target_realm} | date={date.today()} | "
        f"skip_train={skip_train} | skip_recommend={skip_recommend}"
    )

    # Ensure schema exists (idempotent).
    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        apply_schema(conn)

    # ── Step 1: TrainStage ─────────────────────────────────────────────────────
    if not skip_train:
        typer.echo("  [1/3] TrainStage ...")
        try:
            train_stage  = TrainStage(config=config, db_path=target_db)
            train_result = train_stage.run(realm_slugs=[target_realm])
            typer.echo(
                f"        status={train_result.status} | "
                f"models={train_result.rows_processed}"
            )
        except Exception as exc:
            typer.echo(f"        [WARN] TrainStage failed: {exc}", err=True)
            typer.echo("        Proceeding with existing model artifacts.")
    else:
        typer.echo("  [1/3] TrainStage skipped (--skip-train).")

    # ── Step 2: ForecastStage ──────────────────────────────────────────────────
    typer.echo("  [2/3] ForecastStage ...")
    try:
        fc_stage  = ForecastStage(config=config, db_path=target_db)
        fc_result = fc_stage.run(realm_slug=target_realm)
        typer.echo(
            f"        status={fc_result.status} | "
            f"forecast_rows={fc_result.rows_processed}"
        )
    except Exception as exc:
        typer.echo(f"[ERROR] ForecastStage failed: {exc}", err=True)
        raise typer.Exit(code=1) from None

    # ── Step 3: RecommendStage ─────────────────────────────────────────────────
    if not skip_recommend:
        typer.echo("  [3/3] RecommendStage ...")
        try:
            rec_stage  = RecommendStage(config=config, db_path=target_db)
            rec_result = rec_stage.run(
                realm_slug=target_realm,
                forecast_run_id=fc_result.run_id,
            )
            typer.echo(
                f"        status={rec_result.status} | "
                f"recommendations={rec_result.rows_processed}"
            )
        except Exception as exc:
            typer.echo(f"        [WARN] RecommendStage failed: {exc}", err=True)
    else:
        typer.echo("  [3/3] RecommendStage skipped (--skip-recommend).")

    typer.echo("")
    typer.echo(
        f"[OK] Daily forecast complete. "
        f"Reports in: {config.model.recommendation_output_dir}"
    )


@app.command("recommend-top-items")
def recommend_top_items(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug (e.g. area-52). Uses first config default if omitted.",
    ),
    top_n: int | None = typer.Option(
        None,
        "--top-n",
        help="Max recommendations per category. Defaults to config.model.top_n_per_category.",
    ),
    forecast_run_id: int | None = typer.Option(
        None,
        "--forecast-run-id",
        help="Score forecasts from a specific run_id. Defaults to the most recent.",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Score forecast outputs and write ranked buy/sell/hold/avoid recommendations.

    \b
    Loads the most recent ForecastOutput rows from the database, scores them
    with the 5-component formula, and writes CSV + JSON report files.

    \b
    Score formula (0-100):
      total = 0.35 x opportunity  +  0.20 x liquidity
            - 0.20 x volatility   +  0.15 x event_boost
            - 0.10 x uncertainty

    \b
    Actions:
      buy   -- predicted ROI >= 10%
      sell  -- predicted ROI <= -10%
      avoid -- CI width > 80% or CV > 80% (too risky)
      hold  -- otherwise

    \b
    Run 'run-daily-forecast' first to generate forecast outputs.
    """
    from wow_forecaster.pipeline.recommend import RecommendStage

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db    = db_path or config.database.db_path
    target_realm = realm or config.realms.defaults[0]
    n            = top_n or config.model.top_n_per_category

    typer.echo(
        f"recommend-top-items | realm={target_realm} | "
        f"top_n={n} | forecast_run_id={forecast_run_id or 'latest'}"
    )

    try:
        stage  = RecommendStage(config=config, db_path=target_db)
        result = stage.run(
            realm_slug=target_realm,
            top_n_per_category=n,
            forecast_run_id=forecast_run_id,
        )
    except Exception as exc:
        typer.echo(f"[ERROR] Recommend failed: {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(
        f"  status={result.status} | recommendations={result.rows_processed}"
    )
    typer.echo("")
    typer.echo(
        f"[OK] Recommendations written to: {config.model.recommendation_output_dir}"
    )


@app.command("backtest")
def backtest(
    start_date: str = typer.Option(
        ...,
        "--start-date",
        help="Start of backtest window (ISO date, e.g. 2024-09-10).",
    ),
    end_date: str = typer.Option(
        ...,
        "--end-date",
        help="End of backtest window (ISO date, e.g. 2024-12-01).",
    ),
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm to backtest. Uses config defaults if omitted.",
    ),
    window_days: int | None = typer.Option(
        None,
        "--window-days",
        help="Walk-forward training window size in days. Uses config default if omitted.",
    ),
    step_days: int | None = typer.Option(
        None,
        "--step-days",
        help="Days to advance between folds. Uses config default if omitted.",
    ),
    horizons: str | None = typer.Option(
        None,
        "--horizons",
        help=(
            "Comma-separated forecast horizons in days (e.g. '1,3'). "
            "Uses config default if omitted."
        ),
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show what would run (fold count, model names) without executing.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Run walk-forward backtest over historical TWW data.

    \b
    For each realm:
      1. Load normalised market observations and build daily feature rows.
      2. Generate walk-forward folds from start_date to end_date.
      3. Fit all baseline models (last_value, rolling_mean, day_of_week,
         simple_volatility) on each fold's training window.
      4. Evaluate predictions vs actual prices; compute MAE, RMSE, MAPE,
         directional accuracy.
      5. Persist results to backtest_runs + backtest_fold_results (SQLite).
      6. Write CSV summaries and JSON manifest to:
           data/processed/backtest/{realm}_{start}_{end}/horizon_{N}d/

    \b
    Leakage prevention:
      - Models only see data up to (and including) each fold's train_end date.
      - Event window classification is post-hoc (never a model input).
      - target_price_* columns are never passed to any model.
    """
    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.db.schema import apply_schema
    from wow_forecaster.pipeline.backtest import BacktestStage

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    # Validate dates.
    try:
        start = date.fromisoformat(start_date)
        end   = date.fromisoformat(end_date)
    except ValueError as exc:
        typer.echo(f"[ERROR] Invalid date format: {exc}", err=True)
        raise typer.Exit(code=1) from None

    if end <= start:
        typer.echo("[ERROR] --end-date must be after --start-date.", err=True)
        raise typer.Exit(code=1)

    # Parse optional horizon override.
    parsed_horizons: list[int] | None = None
    if horizons:
        try:
            parsed_horizons = [int(h.strip()) for h in horizons.split(",")]
            if any(h < 1 for h in parsed_horizons):
                raise ValueError("All horizons must be >= 1.")
        except ValueError as exc:
            typer.echo(f"[ERROR] Invalid --horizons value: {exc}", err=True)
            raise typer.Exit(code=1) from None

    target_db    = db_path or config.database.db_path
    target_realm = realm or config.realms.defaults[0]
    win  = window_days or config.backtest.window_days
    step = step_days   or config.backtest.step_days
    hors = parsed_horizons or config.backtest.horizons_days

    typer.echo(
        f"backtest | realm={target_realm} | {start} -> {end} | "
        f"window={win}d | step={step}d | horizons={hors}"
    )

    if dry_run:
        from wow_forecaster.backtest.models import all_baseline_models
        from wow_forecaster.backtest.splits import generate_walk_forward_splits
        models = all_baseline_models()
        typer.echo("[DRY RUN] Would execute:")
        for h in hors:
            folds = generate_walk_forward_splits(start, end, win, step, h)
            typer.echo(
                f"  horizon={h}d | folds={len(folds)} | "
                f"models={[m.name for m in models]}"
            )
        return

    # Ensure schema exists (idempotent).
    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        apply_schema(conn)

    typer.echo("  Running BacktestStage ...")
    try:
        stage = BacktestStage(config=config, db_path=target_db)
        result_run = stage.run(
            realm_slug=target_realm,
            start_date=start,
            end_date=end,
            horizons_days=hors,
            window_days=win,
            step_days=step,
        )
    except Exception as exc:
        typer.echo(f"[ERROR] Backtest failed: {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(
        f"  status={result_run.status} | records={result_run.rows_processed}"
    )
    typer.echo("")
    typer.echo(
        f"[OK] Backtest complete. "
        f"Results in: data/processed/backtest/{target_realm.replace('-', '_')}_{start}_{end}/"
    )


@app.command("report-backtest")
def report_backtest(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Filter results to this realm slug.",
    ),
    backtest_run_id: int | None = typer.Option(
        None,
        "--run-id",
        help="Show results for a specific backtest_run_id.",
    ),
    horizon: int | None = typer.Option(
        None,
        "--horizon",
        help="Filter to a specific horizon in days (e.g. 1 or 3).",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Print a summary of the most recent backtest results.

    \b
    Shows:
      - Run metadata (realm, date range, window, fold count).
      - Per-model aggregate metrics (MAE, RMSE, MAPE, directional accuracy).
      - Event vs non-event accuracy split.

    \b
    Use --run-id to target a specific run; otherwise the most recent run
    matching --realm is shown.
    """
    from wow_forecaster.backtest.metrics import PredictionRecord
    from wow_forecaster.backtest.slices import (
        slice_by_event_window,
        slice_by_model_and_horizon,
    )
    from wow_forecaster.db.connection import get_connection

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db = db_path or config.database.db_path

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        # ── Find the target backtest run ─────────────────────────────────────
        if backtest_run_id is not None:
            run_row = conn.execute(
                "SELECT * FROM backtest_runs WHERE backtest_run_id = ?;",
                (backtest_run_id,),
            ).fetchone()
        else:
            q = "SELECT * FROM backtest_runs"
            params: list = []
            if realm:
                q += " WHERE realm_slug = ?"
                params.append(realm)
            q += " ORDER BY backtest_run_id DESC LIMIT 1;"
            run_row = conn.execute(q, params).fetchone()

        if run_row is None:
            typer.echo("[ERROR] No backtest runs found in the database.", err=True)
            typer.echo(
                "  Run 'wow-forecaster backtest --start-date ... --end-date ...' first.",
                err=True,
            )
            raise typer.Exit(code=1)

        bt_run_id   = run_row["backtest_run_id"]
        realm_slug  = run_row["realm_slug"]
        bt_start    = run_row["backtest_start"]
        bt_end      = run_row["backtest_end"]
        fold_count  = run_row["fold_count"]
        window_days = run_row["window_days"]

        typer.echo("")
        typer.echo("=== Backtest Report ===")
        typer.echo(f"  Run ID:      {bt_run_id}")
        typer.echo(f"  Realm:       {realm_slug}")
        typer.echo(f"  Date range:  {bt_start} -> {bt_end}")
        typer.echo(f"  Window:      {window_days}d | Folds: {fold_count}")

        # ── Load prediction records ──────────────────────────────────────────
        q_results = """
            SELECT fold_index, archetype_id, realm_slug, category_tag,
                   model_name, train_end, test_date, horizon_days,
                   actual_price, predicted_price,
                   direction_actual, direction_predicted, direction_correct,
                   is_event_window
            FROM backtest_fold_results
            WHERE backtest_run_id = ?
        """
        params_r: list = [bt_run_id]
        if horizon is not None:
            q_results += " AND horizon_days = ?"
            params_r.append(horizon)
        result_rows = conn.execute(q_results, params_r).fetchall()

    if not result_rows:
        typer.echo("  No prediction records found for this run.")
        raise typer.Exit(code=0)

    # ── Reconstruct PredictionRecords ────────────────────────────────────────
    import datetime as _dt
    records: list[PredictionRecord] = []
    for r in result_rows:
        try:
            train_end  = _dt.date.fromisoformat(r["train_end"])
            test_date  = _dt.date.fromisoformat(r["test_date"])
        except (ValueError, TypeError):
            continue
        records.append(PredictionRecord(
            fold_index=r["fold_index"],
            archetype_id=r["archetype_id"],
            realm_slug=r["realm_slug"],
            category_tag=r["category_tag"],
            model_name=r["model_name"],
            train_end=train_end,
            test_date=test_date,
            horizon_days=r["horizon_days"],
            actual_price=r["actual_price"],
            predicted_price=r["predicted_price"],
            last_known_price=None,  # not stored; not needed for reporting
            is_event_window=bool(r["is_event_window"]),
        ))

    typer.echo(f"  Predictions: {len(records)}")

    # ── Per-model × horizon metrics ──────────────────────────────────────────
    model_metrics = slice_by_model_and_horizon(records)
    typer.echo("")
    typer.echo("Per-model metrics (MAE in gold | RMSE | MAPE | Dir.Acc):")
    header = (
        f"  {'Model':<22} {'H':>3}  {'N':>6}  {'MAE':>8}  "
        f"{'RMSE':>8}  {'MAPE':>7}  {'DirAcc':>7}"
    )
    typer.echo(header)
    typer.echo("  " + "-" * (len(header) - 2))
    for (model_name, h), m in sorted(model_metrics.items()):
        mae_str  = f"{m.mae:.2f}"  if m.mae  is not None else "  N/A"
        rmse_str = f"{m.rmse:.2f}" if m.rmse is not None else "  N/A"
        mape_str = f"{m.mape:.1%}" if m.mape is not None else "  N/A"
        dir_str  = (
            f"{m.directional_accuracy:.1%}"
            if m.directional_accuracy is not None else "  N/A"
        )
        typer.echo(
            f"  {model_name:<22} {h:>3}  {m.n_evaluated:>6}  "
            f"{mae_str:>8}  {rmse_str:>8}  {mape_str:>7}  {dir_str:>7}"
        )

    # ── Event vs non-event split ─────────────────────────────────────────────
    event_metrics = slice_by_event_window(records)
    if len(event_metrics) > 1:
        typer.echo("")
        typer.echo("Event vs non-event accuracy (all models combined):")
        for window_key, m in sorted(event_metrics.items()):
            mae_str = f"{m.mae:.2f}" if m.mae is not None else "N/A"
            dir_str = (
                f"{m.directional_accuracy:.1%}"
                if m.directional_accuracy is not None else "N/A"
            )
            typer.echo(
                f"  {window_key:<20} N={m.n_evaluated:>5}  MAE={mae_str}  DirAcc={dir_str}"
            )

    typer.echo("")
    typer.echo("[OK] Report complete.")


@app.command("build-events")
def build_events_cmd(
    events_file: str | None = typer.Option(
        None,
        "--events-file",
        help="Path to events JSON seed file. Defaults to config/events/tww_events.json.",
    ),
    impacts_file: str | None = typer.Option(
        None,
        "--impacts-file",
        help="Path to category impacts JSON seed file. "
        "Defaults to config/events/tww_event_impacts.json.",
    ),
    output_dir: str | None = typer.Option(
        None,
        "--output-dir",
        help="Directory for Parquet output. Defaults to data/processed/events.",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Seed events and category impacts from JSON files, then export to Parquet.

    \b
    This command must be run before build-datasets so that event features
    (event_archetype_impact, event_impact_magnitude, days_until_major_event,
    is_pre_event_window) can be computed with real economic context.

    \b
    Steps:
      1. Validates and upserts events into the wow_events table.
      2. Validates and upserts category impacts into event_category_impacts.
      3. Exports both tables to Parquet for downstream analysis.

    \b
    Output paths (default):
      data/processed/events/events.parquet
      data/processed/events/event_category_impacts.parquet

    \b
    Typical usage (new developer setup):
      wow-forecaster init-db
      wow-forecaster build-events
      wow-forecaster build-datasets
    """
    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.db.schema import apply_schema
    from wow_forecaster.events.seed_loader import build_events_table

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db = db_path or config.database.db_path

    resolved_events  = Path(events_file)  if events_file  else Path("config/events/tww_events.json")
    resolved_impacts = (
        Path(impacts_file) if impacts_file else Path("config/events/tww_event_impacts.json")
    )
    resolved_out     = Path(output_dir)   if output_dir   else Path("data/processed/events")

    if not resolved_events.exists():
        typer.echo(f"[ERROR] Events file not found: {resolved_events}", err=True)
        raise typer.Exit(code=1)

    typer.echo(
        f"build-events | events={resolved_events} | "
        f"impacts={resolved_impacts} | db={target_db}"
    )

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        apply_schema(conn)
        events_n, impacts_n = build_events_table(
            conn=conn,
            events_path=resolved_events,
            impacts_path=resolved_impacts if resolved_impacts.exists() else None,
            output_dir=resolved_out,
        )

    typer.echo(f"[OK] Upserted {events_n} events, {impacts_n} category impacts.")
    typer.echo(f"[OK] Parquet exported to {resolved_out}/")


@app.command("list-events")
def list_events_cmd(
    expansion: str | None = typer.Option(
        None,
        "--expansion",
        "-e",
        help="Filter by expansion slug (e.g. 'tww', 'midnight').",
    ),
    upcoming: bool = typer.Option(
        False,
        "--upcoming",
        help="Show only events that start on or after today.",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """List WoW events in the database.

    \b
    Examples:
      wow-forecaster list-events
      wow-forecaster list-events --expansion midnight
      wow-forecaster list-events --upcoming
    """
    from wow_forecaster.db.connection import get_connection

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db = db_path or config.database.db_path

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        conn.row_factory = __import__("sqlite3").Row
        cur = conn.cursor()

        sql  = (
            "SELECT slug, expansion_slug, event_type, severity, start_date, end_date, "
            "display_name FROM wow_events"
        )
        args: list = []
        where: list[str] = []

        if expansion:
            where.append("expansion_slug = ?")
            args.append(expansion)
        if upcoming:
            where.append("start_date >= ?")
            args.append(str(date.today()))

        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY start_date"

        rows = cur.execute(sql, args).fetchall()

    if not rows:
        typer.echo("No events found.")
        return

    # Header
    typer.echo(
        f"{'slug':<35} {'exp':<9} {'type':<22} {'sev':<11} {'start':<12} {'end':<12}  name"
    )
    typer.echo("-" * 130)

    for r in rows:
        end_str = r["end_date"] or "—"
        typer.echo(
            f"{r['slug']:<35} {r['expansion_slug']:<9} {r['event_type']:<22} "
            f"{r['severity']:<11} {r['start_date']:<12} {end_str:<12}  {r['display_name']}"
        )

    typer.echo("")
    typer.echo(f"[OK] {len(rows)} event(s) listed.")


@app.command("build-datasets")
def build_datasets_cmd(
    realm: list[str] | None = typer.Option(
        None,
        "--realm",
        help="Realm slug to process (e.g. area-52). Repeatable; uses config defaults if omitted.",
    ),
    start_date: str | None = typer.Option(
        None,
        "--start-date",
        help="ISO date for the start of the training window (e.g. 2024-09-01). "
             "Defaults to today minus config.features.training_lookback_days.",
    ),
    end_date: str | None = typer.Option(
        None,
        "--end-date",
        help="ISO date for the end of the training window (e.g. 2025-01-31). "
             "Defaults to today.",
    ),
    no_inference: bool = typer.Option(
        False,
        "--no-inference",
        help="Skip writing the inference Parquet file (training only).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Validate inputs and print what would be built, then exit without writing files.",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Build training + inference Parquet feature datasets.

    \b
    Steps:
      1. Aggregates market_observations_normalized to daily (archetype, realm, date) grain.
      2. Adds lag (1/3/7/14/28d), rolling (7/14/28d), momentum, and target label features.
      3. Adds event proximity features with strict leakage guard (announced_at IS NOT NULL).
      4. Adds archetype category, cold-start, and transfer mapping features.
      5. Writes training Parquet (45 cols) and inference Parquet (42 cols, no targets).
      6. Writes a JSON manifest with quality report and file checksums.

    \b
    Output paths:
      data/processed/features/training/train_{realm}_{start}_{end}.parquet
      data/processed/features/inference/inference_{realm}_{today}.parquet
      data/processed/features/manifests/manifest_{realm}_{today}.json
    """
    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.db.schema import apply_schema
    from wow_forecaster.features.dataset_builder import build_datasets
    from wow_forecaster.models.meta import RunMetadata
    from wow_forecaster.utils.time_utils import utcnow

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db = db_path or config.database.db_path
    target_realms: list[str] = list(realm) if realm else list(config.realms.defaults)

    # Parse / default dates.
    # Use today + 1 so observations with a UTC timestamp that crosses midnight
    # (e.g. 00:22 UTC = evening prior day locally) are always included.
    try:
        end = date.fromisoformat(end_date) if end_date else date.today() + timedelta(days=1)
        start = (
            date.fromisoformat(start_date)
            if start_date
            else end - timedelta(days=config.features.training_lookback_days)
        )
    except ValueError as exc:
        typer.echo(f"[ERROR] Invalid date format: {exc}", err=True)
        raise typer.Exit(code=1) from None

    if end <= start:
        typer.echo("[ERROR] --end-date must be after --start-date.", err=True)
        raise typer.Exit(code=1)

    typer.echo(
        f"build-datasets | realms={', '.join(target_realms)} | "
        f"{start} -> {end} | db={target_db}"
    )

    if dry_run:
        typer.echo("[DRY RUN] Would build:")
        for r in target_realms:
            typer.echo(
                f"  training:  data/processed/features/training/"
                f"train_{r}_{start}_{end}.parquet"
            )
            if not no_inference:
                typer.echo(
                    f"  inference: data/processed/features/inference/"
                    f"inference_{r}_{date.today()}.parquet"
                )
            typer.echo(
                f"  manifest:  data/processed/features/manifests/"
                f"manifest_{r}_{date.today()}.json"
            )
        return

    # Ensure schema exists.
    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        apply_schema(conn)

    # Create a RunMetadata for this build.
    run = RunMetadata(
        run_slug=f"feature-build-{date.today().isoformat()}",
        pipeline_stage="feature_build",
        config_snapshot={"features": config.features.model_dump()},
        started_at=utcnow(),
    )

    try:
        with get_connection(
            target_db,
            wal_mode=config.database.wal_mode,
            busy_timeout_ms=config.database.busy_timeout_ms,
        ) as conn:
            total = build_datasets(
                conn=conn,
                config=config,
                run=run,
                realm_slugs=target_realms,
                start_date=start,
                end_date=end,
                build_training=True,
                build_inference=not no_inference,
            )
    except Exception as exc:
        typer.echo(f"[ERROR] Dataset build failed: {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(f"[OK] Built {total} training rows across {len(target_realms)} realm(s).")


@app.command("validate-datasets")
def validate_datasets_cmd(
    manifest: str = typer.Option(
        ...,
        "--manifest",
        help="Path to a manifest JSON file (written by build-datasets).",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit with code 1 if any quality warnings are present (not just hard errors).",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Validate a feature dataset using its manifest JSON.

    Loads the training Parquet file referenced in the manifest and runs
    a full data quality report.  Prints a human-readable summary.

    \b
    Exit codes:
      0 — report is clean (or warnings-only when --strict is not set).
      1 — hard quality errors found (duplicates or leakage warnings).
          Also 1 if --strict is set and any warnings are present.
    """
    import pyarrow.parquet as pq

    from wow_forecaster.features.quality import build_quality_report

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    manifest_path = Path(manifest)
    if not manifest_path.exists():
        typer.echo(f"[ERROR] Manifest file not found: {manifest_path}", err=True)
        raise typer.Exit(code=1)

    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest_data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        typer.echo(f"[ERROR] Failed to read manifest: {exc}", err=True)
        raise typer.Exit(code=1) from None

    training_info = manifest_data.get("files", {}).get("training", {})
    training_path = Path(training_info.get("path", ""))

    if not training_path.exists():
        typer.echo(f"[ERROR] Training Parquet not found: {training_path}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Loading Parquet: {training_path}")
    try:
        table = pq.read_table(str(training_path))
        rows = table.to_pylist()
    except Exception as exc:
        typer.echo(f"[ERROR] Failed to read Parquet: {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(f"Running quality report on {len(rows)} rows...")
    items_excluded = manifest_data.get("quality", {}).get("items_excluded_no_archetype", 0)
    report = build_quality_report(rows, items_excluded=items_excluded)

    # ── Print report ──────────────────────────────────────────────────────────
    typer.echo("")
    typer.echo("=== Data Quality Report ===")
    typer.echo(f"  Realm:            {manifest_data.get('realm_slug', '?')}")
    typer.echo(
        f"  Date range:       {manifest_data.get('date_range', {}).get('start')} -> "
        f"{manifest_data.get('date_range', {}).get('end')}"
    )
    typer.echo(f"  Total rows:       {report.total_rows}")
    typer.echo(f"  Total archetypes: {report.total_archetypes}")
    typer.echo(f"  Total realms:     {report.total_realms}")
    typer.echo(f"  Duplicates:       {report.duplicate_key_count}")
    typer.echo(f"  Series w/ gaps:   {report.date_gap_series_count}")
    typer.echo(f"  Volume proxy:     {report.volume_proxy_pct:.1%}")
    typer.echo(f"  Cold-start rows:  {report.cold_start_pct:.1%}")
    typer.echo(f"  Items excl. (no archetype): {report.items_excluded_no_archetype}")
    typer.echo(f"  Is clean:         {report.is_clean}")

    if report.high_missingness_cols:
        typer.echo(f"\n  High-missingness columns (>{report.total_rows * 0:.0f} threshold):")
        for col in report.high_missingness_cols:
            frac = report.missingness.get(col, 0.0)
            typer.echo(f"    {col}: {frac:.1%} null")

    if report.leakage_warnings:
        typer.echo(f"\n  [WARN] Leakage warnings ({len(report.leakage_warnings)}):")
        for w in report.leakage_warnings[:5]:
            typer.echo(f"    {w}")
        if len(report.leakage_warnings) > 5:
            typer.echo(f"    ... and {len(report.leakage_warnings) - 5} more.")

    typer.echo("")

    has_errors   = not report.is_clean
    has_warnings = bool(report.high_missingness_cols or report.date_gap_series_count > 0)

    if has_errors:
        typer.echo("[FAIL] Dataset has hard quality errors.")
        raise typer.Exit(code=1)
    elif strict and has_warnings:
        typer.echo("[FAIL] Dataset has quality warnings (--strict mode).")
        raise typer.Exit(code=1)
    else:
        typer.echo("[OK] Dataset quality check passed.")


@app.command("evaluate-live-forecast")
def evaluate_live_forecast(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug (e.g. area-52). Uses first config default if omitted.",
    ),
    window_days: int = typer.Option(
        14,
        "--window-days",
        help="How many recent days of forecast target dates to evaluate.",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    output_json: bool = typer.Option(
        True,
        "--output-json/--no-output-json",
        help="Write model_health_{realm}_{date}.json (default: on).",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Evaluate live forecast accuracy against actual prices.

    \b
    For each configured horizon (1d, 7d, 28d), finds forecasts whose
    target_date has already passed, looks up actual prices in
    market_observations_normalized, and computes live MAE.

    \b
    Compares live MAE to baseline MAE from the most recent backtest run:
      ok        : mae_ratio < 1.5
      degraded  : 1.5 <= mae_ratio < 3.0
      critical  : mae_ratio >= 3.0
      unknown   : no baseline or no actuals available yet

    \b
    Output:
      Prints a per-horizon health table.
      Optionally writes data/outputs/monitoring/model_health_{realm}_{date}.json.
    """
    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.monitoring.health import compute_health_summary
    from wow_forecaster.monitoring.reporter import (
        persist_health_to_db,
        write_health_report,
    )

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db    = db_path or config.database.db_path
    target_realm = realm or config.realms.defaults[0]
    horizons     = config.features.target_horizons_days

    typer.echo(
        f"evaluate-live-forecast | realm={target_realm} | "
        f"horizons={horizons} | window={window_days}d"
    )

    summaries = []
    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        for h in horizons:
            s = compute_health_summary(
                conn=conn,
                realm_slug=target_realm,
                horizon_days=h,
                window_days=window_days,
            )
            summaries.append(s)
            persist_health_to_db(conn, run_id=0, summary=s)

    # ── Print table ───────────────────────────────────────────────────────────
    typer.echo("")
    typer.echo("=== Live Forecast Health ===")
    typer.echo(f"  Realm: {target_realm}")
    typer.echo("")
    header = (
        f"  {'Horizon':>8}  {'Status':>10}  {'N':>5}  {'LiveMAE':>9}  "
        f"{'BaseMAE':>9}  {'Ratio':>7}  {'DirAcc':>7}"
    )
    typer.echo(header)
    typer.echo("  " + "-" * (len(header) - 2))
    for s in summaries:
        live_mae_s  = f"{s.live_mae:.2f}g"  if s.live_mae  else "N/A"
        base_mae_s  = f"{s.baseline_mae:.2f}g" if s.baseline_mae else "N/A"
        ratio_s     = f"{s.mae_ratio:.2f}x"  if s.mae_ratio else "N/A"
        dir_acc_s   = f"{s.live_dir_acc:.1%}" if s.live_dir_acc else "N/A"
        typer.echo(
            f"  {s.horizon_days:>6}d  {s.health_status:>10}  {s.n_evaluated:>5}  "
            f"{live_mae_s:>9}  {base_mae_s:>9}  {ratio_s:>7}  {dir_acc_s:>7}"
        )

    if output_json and summaries:
        from pathlib import Path
        out_dir = Path(config.monitoring.monitoring_output_dir)
        p = write_health_report(summaries, out_dir, target_realm)
        typer.echo("")
        typer.echo(f"  Health report written: {p}")

    typer.echo("")
    typer.echo("[OK] Live forecast evaluation complete.")


@app.command("check-drift")
def check_drift(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug (e.g. area-52). Uses first config default if omitted.",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    output_json: bool = typer.Option(
        True,
        "--output-json/--no-output-json",
        help="Write drift_status_{realm}_{date}.json (default: on).",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Check for market drift and model degradation.

    \b
    Runs three drift checks and prints a summary table:

    \b
      DATA DRIFT — Compares price_gold distribution (last 25h) vs 30-day
                   baseline per archetype series.  Flags series where mean
                   shifted by more than 2 standard deviations.

    \b
      ERROR DRIFT — Compares live forecast MAE (last 7 days) vs baseline
                    MAE from the most recent backtest run.

    \b
      EVENT SHOCK — Detects active or upcoming major WoW events from the
                    database (detection hook, not price attribution).

    \b
    Drift levels and uncertainty multipliers:
      none     -> x1.0  (no adjustment)
      low      -> x1.25
      medium   -> x1.5  + retrain recommended
      high     -> x2.0  + retrain recommended
      critical -> x3.0  + retrain recommended

    \b
    The latest uncertainty_mult is read by RecommendStage to widen CIs.
    """
    from pathlib import Path

    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.monitoring.drift import DriftChecker
    from wow_forecaster.monitoring.reporter import (
        persist_drift_to_db,
        write_drift_report,
    )

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_db    = db_path or config.database.db_path
    target_realm = realm or config.realms.defaults[0]
    mc           = config.monitoring

    typer.echo(f"check-drift | realm={target_realm} | db={target_db}")

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        checker = DriftChecker(
            conn=conn,
            drift_window_hours=mc.drift_window_hours,
            baseline_days=mc.drift_baseline_days,
            z_threshold=mc.drift_z_threshold,
            error_window_days=mc.error_drift_window_days,
            mae_thresholds=(
                mc.error_drift_mae_ratio_low,
                mc.error_drift_mae_ratio_medium,
                mc.error_drift_mae_ratio_high,
                mc.error_drift_mae_ratio_critical,
            ),
            shock_window_days=mc.event_shock_window_days,
        )
        result = checker.run_all(target_realm)
        persist_drift_to_db(conn, run_id=0, result=result)

    # ── Print table ───────────────────────────────────────────────────────────
    typer.echo("")
    typer.echo("=== Drift Check Report ===")
    typer.echo(f"  Realm:         {target_realm}")
    typer.echo(f"  Checked at:    {result.checked_at}")
    typer.echo("")
    typer.echo("  Data drift:")
    typer.echo(f"    Level:       {result.data_drift.drift_level.value}")
    typer.echo(
        f"    Series:      {result.data_drift.n_series_drifted} / "
        f"{result.data_drift.n_series_checked} drifted "
        f"({result.data_drift.drift_fraction:.0%})"
    )
    typer.echo(
        f"    Window:      recent {result.data_drift.window_hours}h vs "
        f"baseline {result.data_drift.baseline_days}d"
    )
    typer.echo("")
    typer.echo("  Error drift (horizon=1d):")
    typer.echo(f"    Level:       {result.error_drift.drift_level.value}")
    typer.echo(f"    Evaluated:   {result.error_drift.n_evaluated} forecast-vs-actual pairs")
    if result.error_drift.live_mae is not None:
        typer.echo(f"    Live MAE:    {result.error_drift.live_mae:.2f}g")
    if result.error_drift.baseline_mae is not None:
        typer.echo(f"    Baseline MAE:{result.error_drift.baseline_mae:.2f}g")
    if result.error_drift.mae_ratio is not None:
        typer.echo(f"    MAE ratio:   {result.error_drift.mae_ratio:.2f}x baseline")
    typer.echo("")
    typer.echo("  Event shock:")
    typer.echo(
        f"    Active:      {len(result.event_shock.active_events)} event(s)"
    )
    typer.echo(
        f"    Upcoming:    {len(result.event_shock.upcoming_events)} event(s) "
        f"within {mc.event_shock_window_days}d"
    )
    typer.echo(f"    Shock flag:  {'YES' if result.event_shock.shock_active else 'no'}")
    typer.echo("")
    typer.echo("  Overall:")
    typer.echo(f"    Drift level:         {result.overall_drift_level.value}")
    typer.echo(f"    Uncertainty mult:    x{result.uncertainty_multiplier:.2f}")
    typer.echo(
        f"    Retrain recommended: {'YES' if result.retrain_recommended else 'no'}"
    )

    if output_json:
        out_dir = Path(mc.monitoring_output_dir)
        p = write_drift_report(result, out_dir)
        typer.echo("")
        typer.echo(f"  Drift report written: {p}")

    typer.echo("")
    typer.echo("[OK] Drift check complete.")


# ── Report commands ───────────────────────────────────────────────────────────
#
# These commands READ already-persisted output files and display them in
# human-readable form.  They do NOT re-run the pipeline.
#
# File discovery: each command looks for the most-recently-modified file
# matching the expected pattern in the configured output directory.  If no
# file is found it prints a "no data yet" message and exits cleanly.
#
# Freshness banners: every report shows [FRESH] / [STALE] with the hours
# since the report was written so readers can judge whether to trust the
# output without needing to check file timestamps manually.


@app.command("report-top-items")
def report_top_items_cmd(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug (e.g. area-52). Uses first config default if omitted.",
    ),
    horizon: str | None = typer.Option(
        None,
        "--horizon",
        help="Filter to a single horizon (e.g. 1d, 7d, 28d). Shows all if omitted.",
    ),
    export: str | None = typer.Option(
        None,
        "--export",
        help=(
            "Write a flat CSV export to this path (for Power BI / manual analysis). "
            "E.g. --export data/exports/top_items.csv"
        ),
    ),
    freshness_hours: float = typer.Option(
        4.0,
        "--freshness-hours",
        help="Reports older than this many hours are flagged as [STALE].",
    ),
    item_lookback_days: int = typer.Option(
        3,
        "--item-lookback-days",
        help="Days of normalized observations to average for per-item prices.",
    ),
    top_items_per_arch: int = typer.Option(
        5,
        "--top-items",
        help="Max specific items to show under each archetype recommendation.",
    ),
    expansion: str | None = typer.Option(
        None,
        "--expansion",
        help=(
            "Restrict per-item overlay to this expansion slug "
            "(e.g. 'midnight', 'tww'). Defaults to config transfer_target."
        ),
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Path to SQLite DB (for per-item discount overlay). Uses config default.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Show the current top recommendations per category.

    \b
    Reads the most recent recommendations_{realm}_{date}.json from
    data/outputs/recommendations/ and prints a ranked table grouped
    by archetype category.

    \b
    Columns: rank, archetype, horizon, current price, predicted price,
             ROI, composite score, recommended action.

    \b
    Per-item overlay: below each archetype row the most actionable specific
    items within that archetype are listed with their current price and
    discount vs. the archetype mean.  Requires normalized market observations
    in the DB (run 'run-hourly-refresh' or 'import-auctionator' first).

    \b
    Freshness: reports older than --freshness-hours are flagged [STALE].
    Run 'run-daily-forecast' to refresh the underlying data.

    \b
    Use --export PATH to write a flat CSV for Power BI or Excel.
    Each row includes all score components as separate columns.
    """
    from pathlib import Path as _Path

    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.recommendations.item_overlay import fetch_item_discounts
    from wow_forecaster.reporting.export import (
        export_to_csv,
        flatten_recommendations_for_export,
    )
    from wow_forecaster.reporting.formatters import format_top_items_table
    from wow_forecaster.reporting.reader import (
        check_freshness,
        load_recommendations_report,
    )

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_realm      = realm or config.realms.defaults[0]
    out_dir           = _Path(config.model.recommendation_output_dir)
    target_expansion  = expansion or config.expansions.transfer_target

    recs = load_recommendations_report(target_realm, out_dir)
    if recs is None:
        typer.echo(
            f"[INFO] No recommendations found for realm={target_realm} in {out_dir}"
        )
        typer.echo("       Run 'wow-forecaster run-daily-forecast' first.")
        raise typer.Exit(code=0)

    generated_at = recs.get("generated_at", "")
    is_fresh, age_hours = check_freshness(generated_at, freshness_hours)

    categories = recs.get("categories", {})

    # Optional horizon filter: keep only items whose horizon matches.
    if horizon:
        categories = {
            cat: [i for i in items if i.get("horizon") == horizon]
            for cat, items in categories.items()
        }
        categories = {cat: items for cat, items in categories.items() if items}

    # Per-item discount overlay — keyed by archetype_id -> list of item dicts.
    item_discounts: dict[int, list[dict]] = {}
    target_db = db_path or config.database.db_path
    try:
        with get_connection(
            target_db,
            wal_mode=config.database.wal_mode,
            busy_timeout_ms=config.database.busy_timeout_ms,
        ) as conn:
            for cat_items in categories.values():
                for rec in cat_items:
                    arch_id      = rec.get("archetype_id")
                    arch_mean    = rec.get("current_price") or 0.0
                    action       = rec.get("action", "buy")
                    if arch_id is None:
                        continue
                    rows = fetch_item_discounts(
                        conn                = conn,
                        archetype_id        = arch_id,
                        realm_slug          = target_realm,
                        archetype_mean_gold = arch_mean,
                        action              = action,
                        lookback_days       = item_lookback_days,
                        top_n               = top_items_per_arch,
                        expansion_slug      = target_expansion,
                    )
                    if rows:
                        item_discounts[arch_id] = [
                            {
                                "name":            r.name,
                                "item_price_gold": r.item_price_gold,
                                "discount_pct":    r.discount_pct,
                            }
                            for r in rows
                        ]
    except Exception as exc:  # noqa: BLE001
        # Overlay is non-fatal — report still renders without item detail.
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "Per-item discount overlay failed (no item data shown): %s", exc
        )

    typer.echo(
        format_top_items_table(
            categories=categories,
            realm=target_realm,
            generated_at=generated_at,
            is_fresh=is_fresh,
            age_hours=age_hours,
            item_discounts=item_discounts or None,
        )
    )

    if export:
        rows = flatten_recommendations_for_export(recs)
        if horizon:
            rows = [r for r in rows if r.get("horizon") == horizon]
        p = export_to_csv(rows, _Path(export))
        typer.echo(f"\n  Exported {len(rows)} rows to: {p}")

    typer.echo("")
    typer.echo("[OK] report-top-items complete.")


@app.command("report-forecasts")
def report_forecasts_cmd(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug. Uses first config default if omitted.",
    ),
    horizon: str | None = typer.Option(
        None,
        "--horizon",
        help="Filter to a single horizon (e.g. 1d, 7d, 28d).",
    ),
    top_n: int = typer.Option(
        15,
        "--top-n",
        help="How many rows to print (sorted by score descending).",
    ),
    export: str | None = typer.Option(
        None,
        "--export",
        help="Write full forecast CSV (with ci_width_gold column) to this path.",
    ),
    freshness_hours: float = typer.Option(
        4.0,
        "--freshness-hours",
        help="Reports older than this many hours are flagged [STALE].",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Print a forecast summary sorted by composite score.

    \b
    Reads the most recent forecast_{realm}_{date}.csv from
    data/outputs/forecasts/ and prints the top-N rows (all horizons unless
    --horizon is specified).

    \b
    Columns: archetype, horizon, current price, predicted price,
             CI width (forecast uncertainty), ROI, score, action.

    \b
    The CI width column shows absolute uncertainty in gold — a wide CI
    means the model is less certain about the prediction.

    \b
    Use --export PATH to write the full forecast set (with computed
    ci_width_gold and ci_pct_of_price columns) to a CSV file.
    """
    from pathlib import Path as _Path

    from wow_forecaster.reporting.export import (
        export_to_csv,
        flatten_forecast_records_for_export,
    )
    from wow_forecaster.reporting.formatters import format_forecast_summary
    from wow_forecaster.reporting.reader import load_forecast_records

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_realm = realm or config.realms.defaults[0]
    out_dir      = _Path(config.model.forecast_output_dir)

    records = load_forecast_records(target_realm, out_dir)
    if records is None:
        typer.echo(
            f"[INFO] No forecast CSV found for realm={target_realm} in {out_dir}"
        )
        typer.echo("       Run 'wow-forecaster run-daily-forecast' first.")
        raise typer.Exit(code=0)

    # Enrich records with human-readable archetype names.
    arch_names = _load_archetype_names(config.database.db_path)
    for r in records:
        if "archetype_sub_tag" not in r or not r["archetype_sub_tag"]:
            arch_id = r.get("archetype_id")
            if arch_id is not None:
                r["archetype_sub_tag"] = arch_names.get(int(arch_id), str(arch_id))

    # Freshness: use file mtime as proxy (CSV has no embedded timestamp).
    from wow_forecaster.reporting.reader import find_latest_file
    csv_path = find_latest_file(out_dir, f"forecast_{target_realm}_*.csv")
    age_hours: float | None = None
    is_fresh  = True
    if csv_path is not None:
        import os as _os
        mtime     = _os.path.getmtime(csv_path)
        import time as _time
        age_hours = (_time.time() - mtime) / 3600.0
        is_fresh  = age_hours <= freshness_hours

    typer.echo(
        format_forecast_summary(
            records=records,
            realm=target_realm,
            top_n=top_n,
            horizon_filter=horizon,
            is_fresh=is_fresh,
            age_hours=age_hours,
        )
    )

    if export:
        enriched = flatten_forecast_records_for_export(records)
        if horizon:
            enriched = [r for r in enriched if r.get("horizon") == horizon]
        p = export_to_csv(enriched, _Path(export))
        typer.echo(f"\n  Exported {len(enriched)} rows to: {p}")

    typer.echo("")
    typer.echo("[OK] report-forecasts complete.")


@app.command("report-volatility")
def report_volatility_cmd(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug. Uses first config default if omitted.",
    ),
    top_n: int = typer.Option(
        20,
        "--top-n",
        help="How many items to show (default 20).",
    ),
    export: str | None = typer.Option(
        None,
        "--export",
        help="Write watchlist CSV to this path.",
    ),
    freshness_hours: float = typer.Option(
        4.0,
        "--freshness-hours",
        help="Reports older than this many hours are flagged [STALE].",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Show the volatility watchlist: items with the widest forecast CI bands.

    \b
    A wide confidence interval means the model is uncertain — the actual
    price could deviate significantly from the prediction.  These items
    carry the most risk regardless of their predicted ROI.

    \b
    Items are ranked by absolute CI width (ci_upper - ci_lower) in gold.
    A relative CI % column normalises by predicted price so high-value and
    low-value items can be compared fairly.

    \b
    Reads forecast_{realm}_{date}.csv from data/outputs/forecasts/.
    Use --export PATH to write the sorted watchlist to a CSV file.
    """
    import os as _os
    import time as _time
    from pathlib import Path as _Path

    from wow_forecaster.reporting.export import export_to_csv
    from wow_forecaster.reporting.formatters import format_volatility_watchlist
    from wow_forecaster.reporting.reader import find_latest_file, load_forecast_records

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_realm = realm or config.realms.defaults[0]
    out_dir      = _Path(config.model.forecast_output_dir)

    records = load_forecast_records(target_realm, out_dir)
    if records is None:
        typer.echo(
            f"[INFO] No forecast CSV found for realm={target_realm} in {out_dir}"
        )
        typer.echo("       Run 'wow-forecaster run-daily-forecast' first.")
        raise typer.Exit(code=0)

    # Enrich records with human-readable archetype names.
    arch_names = _load_archetype_names(config.database.db_path)
    for r in records:
        if "archetype_sub_tag" not in r or not r["archetype_sub_tag"]:
            arch_id = r.get("archetype_id")
            if arch_id is not None:
                r["archetype_sub_tag"] = arch_names.get(int(arch_id), str(arch_id))

    csv_path = find_latest_file(out_dir, f"forecast_{target_realm}_*.csv")
    age_hours_: float | None = None
    is_fresh_  = True
    if csv_path is not None:
        age_hours_ = (_time.time() - _os.path.getmtime(csv_path)) / 3600.0
        is_fresh_  = age_hours_ <= freshness_hours

    typer.echo(
        format_volatility_watchlist(
            records=records,
            realm=target_realm,
            top_n=top_n,
            is_fresh=is_fresh_,
            age_hours=age_hours_,
        )
    )

    if export:
        # Enrich with ci_width / ci_pct and sort before export.
        from wow_forecaster.reporting.export import flatten_forecast_records_for_export
        enriched = flatten_forecast_records_for_export(records)
        try:
            enriched.sort(
                key=lambda r: -(float(r.get("ci_width_gold") or 0))
            )
        except (TypeError, ValueError):
            pass
        p = export_to_csv(enriched, _Path(export))
        typer.echo(f"\n  Exported {len(enriched)} rows to: {p}")

    typer.echo("")
    typer.echo("[OK] report-volatility complete.")


@app.command("report-drift")
def report_drift_cmd(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug. Uses first config default if omitted.",
    ),
    export: str | None = typer.Option(
        None,
        "--export",
        help="Write a combined drift+health JSON export to this path.",
    ),
    freshness_hours: float = typer.Option(
        4.0,
        "--freshness-hours",
        help="Reports older than this many hours are flagged [STALE].",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Show drift level, model health, and retrain recommendation.

    \b
    Reads the two most recent monitoring reports:
      drift_status_{realm}_{date}.json   -- data/error drift, event shock
      model_health_{realm}_{date}.json   -- live MAE vs backtest baseline

    \b
    Key columns in model health table:
      Ratio  = live_MAE / baseline_MAE
        < 1.5x  -> ok
        1.5-3x  -> degraded
        >= 3x   -> critical (retrain recommended)

    \b
    The uncertainty multiplier from the drift report is what actually widens
    confidence intervals in live forecasts.  A x2.0 multiplier means CI bands
    are doubled; a x3.0 means the model is highly uncertain.

    \b
    Run 'check-drift' to refresh the drift report.
    Run 'evaluate-live-forecast' to refresh the model health report.
    """
    from pathlib import Path as _Path

    from wow_forecaster.reporting.export import export_to_json
    from wow_forecaster.reporting.formatters import format_drift_health_summary
    from wow_forecaster.reporting.reader import (
        check_freshness,
        load_drift_report,
        load_health_report,
    )

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_realm = realm or config.realms.defaults[0]
    mon_dir      = _Path(config.monitoring.monitoring_output_dir)

    drift  = load_drift_report(target_realm, mon_dir)
    health = load_health_report(target_realm, mon_dir)

    is_fresh_d, age_d = check_freshness(
        drift.get("checked_at")  if drift  else None, freshness_hours
    )
    is_fresh_h, age_h = check_freshness(
        health.get("checked_at") if health else None, freshness_hours
    )

    typer.echo(
        format_drift_health_summary(
            drift=drift,
            health=health,
            realm=target_realm,
            is_fresh_drift=is_fresh_d,
            age_hours_drift=age_d,
            is_fresh_health=is_fresh_h,
            age_hours_health=age_h,
        )
    )

    if export:
        payload = {
            "drift":  drift  or {},
            "health": health or {},
        }
        p = export_to_json(payload, _Path(export))
        typer.echo(f"\n  Exported drift+health to: {p}")

    typer.echo("")
    typer.echo("[OK] report-drift complete.")


@app.command("report-status")
def report_status_cmd(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug. Uses first config default if omitted.",
    ),
    export: str | None = typer.Option(
        None,
        "--export",
        help="Write provenance JSON export to this path.",
    ),
    freshness_hours: float = typer.Option(
        4.0,
        "--freshness-hours",
        help="Reports older than this many hours are flagged [STALE].",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Show last-refresh timestamps and data source health.

    \b
    Reads the most recent provenance_{realm}_{date}.json from
    data/outputs/monitoring/ and prints a per-source summary.

    \b
    IMPORTANT: Report age != data freshness.
      A provenance file written 5 minutes ago can still report stale data
      if the Blizzard API did not respond during that run.
      This command surfaces both values explicitly.

    \b
    Per-source columns:
      Source        -- blizzard_api / blizzard_news / auctionator
      Last Snapshot -- timestamp of the most recent ingested snapshot
      Snaps/24h     -- number of snapshots in the last 24 hours
      Records       -- total market records ingested in the last 24 hours
      SuccRate      -- fraction of ingestion attempts that succeeded
      Status        -- [OK] or [STALE]

    \b
    Run 'run-hourly-refresh' to produce a fresh provenance report.
    """
    from pathlib import Path as _Path

    from wow_forecaster.reporting.export import export_to_json
    from wow_forecaster.reporting.formatters import format_status_summary
    from wow_forecaster.reporting.reader import (
        check_freshness,
        load_provenance_report,
    )

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_realm = realm or config.realms.defaults[0]
    mon_dir      = _Path(config.monitoring.monitoring_output_dir)

    prov = load_provenance_report(target_realm, mon_dir)

    is_fresh_p, age_p = check_freshness(
        prov.get("checked_at") if prov else None, freshness_hours
    )

    typer.echo(
        format_status_summary(
            provenance=prov,
            realm=target_realm,
            is_fresh_prov=is_fresh_p,
            age_hours_prov=age_p,
        )
    )

    if export and prov:
        p = export_to_json(prov, _Path(export))
        typer.echo(f"\n  Exported provenance to: {p}")

    typer.echo("")
    typer.echo("[OK] report-status complete.")


@app.command("check-data-health")
def check_data_health_cmd(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug. Uses first config default if omitted.",
    ),
    lookback_days: int = typer.Option(
        14,
        "--lookback-days",
        help="Days to check for coverage gaps (default 14).",
    ),
    stale_hours: float = typer.Option(
        4.0,
        "--stale-hours",
        help=(
            "Hours since the newest normalized observation before marking "
            "stale (default 4)."
        ),
    ),
    backup_stale_hours: float = typer.Option(
        0.0,
        "--backup-stale-hours",
        help=(
            "Hours before the newest durable backup counts as stale. "
            "0 (default) disables the backup check so it never blocks the "
            "daily forecast gate; run_healthcheck.bat passes 30."
        ),
    ),
    integrity_scope: str = typer.Option(
        "none",
        "--integrity-scope",
        help=(
            "'durable' runs a table-scoped PRAGMA integrity_check over every "
            "table except the two per-observation tables (seconds, not "
            "minutes). 'none' (default) skips it so the daily forecast gate "
            "never pays for page checks; run_healthcheck.bat passes durable."
        ),
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Check data collection health: gaps, freshness, locks, and retention.

    \b
    Queries the DB directly (not output JSON files) for an authoritative
    view of collection status.  Shows:
      - Last successful hourly and daily-forecast run timestamps.
      - Per-realm: first/last observation dates, days of coverage, and
        any calendar dates in the lookback window that have no data.
      - [STALE] flag when the newest normalized observation for a realm
        is older than --stale-hours (the same signal the forecast's own
        freshness gate reads).
      - [STALE LOCK] flag when data/db/.hourly.lock is older than the
        run_hourly.bat takeover threshold (the hourly pipeline is wedged).
      - [RETENTION VIOLATION] flag when the oldest raw observation is older
        than retention.raw_snapshot_days plus 2 days of grace (the pruner
        has stopped enforcing the 30-day API ToS window).
      - [CORRUPT] flag when --integrity-scope durable finds a durable table
        failing PRAGMA integrity_check (issue #105).

    \b
    Exit codes:
      0 -- all checks pass
      1 -- stale data, a stale hourly lock, a retention violation, or a
           failed integrity check

    \b
    Examples:
        wow-forecaster check-data-health
        wow-forecaster check-data-health --lookback-days 30
        wow-forecaster check-data-health --stale-hours 6
    """
    import sqlite3 as _sqlite3
    from pathlib import Path as _Path

    from wow_forecaster.reporting.health import (
        collect_health_report,
        format_health_report,
    )

    if integrity_scope not in ("none", "durable"):
        raise typer.BadParameter(
            f"Unknown value {integrity_scope!r}; expected 'none' or 'durable'.",
            param_hint="--integrity-scope",
        )

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_realm = realm or config.realms.defaults[0]
    db_path = _Path(config.database.db_path)

    conn = _sqlite3.connect(str(db_path))
    conn.row_factory = _sqlite3.Row
    try:
        report = collect_health_report(
            conn           = conn,
            realm_slugs    = [target_realm],
            lookback_days  = lookback_days,
            stale_threshold_hours = stale_hours,
            lock_path      = db_path.parent / ".hourly.lock",
            retention_days = config.retention.raw_snapshot_days,
            backup_dir     = config.backup.output_dir if backup_stale_hours > 0 else None,
            backup_stale_hours = backup_stale_hours,
            integrity_scope = integrity_scope,
        )
    finally:
        conn.close()

    typer.echo(format_health_report(report))

    if report.has_failures:
        if report.is_stale:
            typer.echo("[STALE] check-data-health: one or more realms need fresh data.")
        if report.lock_is_stale:
            typer.echo(
                "[STALE LOCK] check-data-health: hourly lock older than the "
                "takeover threshold -- ingestion may be wedged."
            )
        if report.retention_violation:
            typer.echo(
                "[RETENTION] check-data-health: raw rows older than the "
                "retention limit -- pruner may be dead (ToS 30-day window)."
            )
        if report.backup_is_stale:
            typer.echo(
                "[STALE BACKUP] check-data-health: newest durable backup older "
                "than the limit -- the backup task may have stopped running."
            )
        if report.integrity_failures:
            typer.echo(
                "[CORRUPT] check-data-health: integrity_check failed for "
                + ", ".join(sorted(report.integrity_failures))
                + " -- run a second pass to rule out a transient read before "
                "acting, and never REINDEX this DB as a repair step."
            )
        raise typer.Exit(code=1)

    typer.echo("[OK] check-data-health complete.")


# ── Governance commands ───────────────────────────────────────────────────────


@app.command("list-sources")
def list_sources_cmd(
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Print full detail for each source (rate limits, backoff, retention, policy notes).",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """List all registered data sources and their enabled/disabled status.

    \b
    Reads config/sources.toml (or the path set in governance.sources_config_path)
    and prints a summary table of every declared source.

    \b
    Columns:
      Status       -- [ENABLED] or [disabled]
      Source ID    -- unique identifier used throughout the pipeline
      Display Name -- human-readable name
      Type         -- auction_data | news_event | manual_event
      Access       -- api | export | manual
      Auth         -- whether credentials are required
      TTL(h)       -- hours before data is considered aging

    \b
    Use --verbose to see full policy detail per source (rate limits, backoff,
    freshness thresholds, retention, provenance requirements, and policy notes).

    \b
    IMPORTANT: The "policy_notes" section contains researcher-authored
    informational reminders only. It does NOT constitute legal advice.
    """
    from wow_forecaster.governance.registry import list_sources
    from wow_forecaster.governance.reporter import format_source_detail, format_source_table

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    sources_path = config.governance.sources_config_path

    try:
        policies = list_sources(sources_path)
    except FileNotFoundError as exc:
        typer.echo(f"[ERROR] {exc}", err=True)
        raise typer.Exit(code=1) from None

    n_enabled  = sum(1 for p in policies if p.enabled)
    n_disabled = len(policies) - n_enabled

    typer.echo(
        f"\n  Source Registry  ({len(policies)} sources, "
        f"{n_enabled} enabled, {n_disabled} disabled)"
    )
    typer.echo(f"  Config: {sources_path}")
    typer.echo("")

    if verbose:
        for p in policies:
            typer.echo(format_source_detail(p))
            typer.echo("")
    else:
        typer.echo(format_source_table(policies))
        typer.echo("  Use --verbose for full rate-limit, backoff, and policy details.")

    typer.echo("[OK] list-sources complete.")


@app.command("validate-source-policies")
def validate_source_policies_cmd(
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Validate all source policies in sources.toml.

    \b
    Parses every [sources.*] block in config/sources.toml and runs Pydantic
    validation on each one.  Reports which sources pass and which fail.

    \b
    Validation checks include:
      - All required fields are present
      - Rate limit values are non-negative integers
      - Backoff strategy is "exponential", "linear", or "fixed"
      - Freshness thresholds are non-decreasing (ttl <= stale <= critical)
      - source_type and access_method are recognised values
      - PolicyNotes access_type is recognised

    \b
    Exit codes:
      0 -- all policies valid
      1 -- one or more policies failed validation (details printed to stdout)

    \b
    Run this after editing config/sources.toml to catch mistakes early.
    """
    import tomllib as _tomllib
    from pathlib import Path as _Path

    from pydantic import ValidationError

    from wow_forecaster.governance.models import (
        BackoffConfig,
        FreshnessConfig,
        PolicyNotes,
        ProvenanceRequirements,
        RateLimitConfig,
        RetentionConfig,
        SourcePolicy,
    )
    from wow_forecaster.governance.reporter import format_validation_report

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    sources_path = _Path(config.governance.sources_config_path)
    typer.echo(f"\n  Validating source policies in: {sources_path}\n")

    if not sources_path.exists():
        typer.echo(
            f"[ERROR] Sources config not found: {sources_path}\n"
            "Expected at config/sources.toml.",
            err=True,
        )
        raise typer.Exit(code=1)

    with open(sources_path, "rb") as f:
        raw = _tomllib.load(f)

    sources_raw = raw.get("sources", {})
    if not sources_raw:
        typer.echo("  [WARNING] No [sources.*] blocks found in sources.toml.\n")
        raise typer.Exit(code=0)

    errors: dict[str, list[str]] = {}
    policies = []

    for sid, block in sources_raw.items():
        try:
            policy = SourcePolicy(
                source_id=block.get("source_id", sid),
                display_name=block.get("display_name", sid),
                source_type=block.get("source_type", "other"),
                access_method=block.get("access_method", "manual"),
                requires_auth=block.get("requires_auth", False),
                enabled=block.get("enabled", False),
                rate_limit=RateLimitConfig(**block.get("rate_limit", {})),
                backoff=BackoffConfig(**block.get("backoff", {})),
                freshness=FreshnessConfig(**block.get("freshness", {})),
                provenance=ProvenanceRequirements(**block.get("provenance", {})),
                retention=RetentionConfig(**block.get("retention", {})),
                policy_notes=PolicyNotes(**block.get("policy_notes", {})),
            )
            policies.append(policy)
        except (ValidationError, TypeError) as exc:
            errors[sid] = [
                str(e) for e in (exc.errors() if isinstance(exc, ValidationError) else [exc])
            ]

    typer.echo(format_validation_report(policies, errors))

    if errors:
        typer.echo("[FAIL] validate-source-policies: one or more policies are invalid.")
        raise typer.Exit(code=1)

    typer.echo("[OK] validate-source-policies complete.")


@app.command("check-source-freshness")
def check_source_freshness_cmd(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Filter freshness check to one realm slug.  Omit to check across all realms.",
    ),
    export: str | None = typer.Option(
        None,
        "--export",
        help="Write a governance JSON report to this directory path.",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Check freshness of each registered data source against its TTL policy.

    \b
    Queries ingestion_snapshots to find the most recent successful snapshot
    per source, then classifies each one against the FreshnessConfig thresholds
    declared in config/sources.toml.

    \b
    Status codes:
      [FRESH]    -- age < ttl_hours
      [AGING]    -- ttl_hours <= age < stale_threshold_hours
      [STALE]    -- stale_threshold_hours <= age < critical_threshold_hours
      [CRITICAL] -- age >= critical_threshold_hours
      [UNKNOWN]  -- no snapshot found, or source does not require snapshots

    \b
    Manual sources (access_method=manual, requires_snapshot=false) always
    report [UNKNOWN] — they have no ingestion_snapshots records.

    \b
    Use --export <dir> to write a JSON governance report file.
    Use --realm <slug> to restrict the snapshot query to one realm.

    \b
    Run 'run-hourly-refresh' to generate fresh ingestion snapshots.
    """

    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.governance.freshness import check_all_sources_freshness
    from wow_forecaster.governance.registry import list_sources
    from wow_forecaster.governance.reporter import format_freshness_table, write_governance_report

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    sources_path = config.governance.sources_config_path
    target_db    = db_path or config.database.db_path

    try:
        policies = list_sources(sources_path)
    except FileNotFoundError as exc:
        typer.echo(f"[ERROR] {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo("\n  Source Freshness Check")
    typer.echo(f"  Sources config : {sources_path}")
    typer.echo(f"  DB             : {target_db}")
    if realm:
        typer.echo(f"  Realm filter   : {realm}")
    typer.echo("")

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        results = check_all_sources_freshness(conn, policies, realm_slug=realm)

    typer.echo(format_freshness_table(results, realm_slug=realm))

    # Summary counts
    from wow_forecaster.governance.freshness import FreshnessStatus
    n_fresh    = sum(1 for r in results if r.status == FreshnessStatus.FRESH)
    n_aging    = sum(1 for r in results if r.status == FreshnessStatus.AGING)
    n_stale    = sum(1 for r in results if r.status == FreshnessStatus.STALE)
    n_critical = sum(1 for r in results if r.status == FreshnessStatus.CRITICAL)
    n_unknown  = sum(1 for r in results if r.status == FreshnessStatus.UNKNOWN)

    typer.echo(
        f"  Summary: {n_fresh} fresh, {n_aging} aging, {n_stale} stale, "
        f"{n_critical} critical, {n_unknown} unknown"
    )

    if export:
        out = write_governance_report(policies, results, export)
        typer.echo(f"\n  Exported governance report to: {out}")

    typer.echo("")
    typer.echo("[OK] check-source-freshness complete.")


@app.command("start-scheduler")
def start_scheduler_cmd(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug to run pipelines against.  Defaults to the first realm in config.",
    ),
    db_path: str | None = typer.Option(
        None,
        "--db-path",
        help="Override DB path from config.",
    ),
    daily_time: str = typer.Option(
        "07:00",
        "--daily-time",
        help="Local 24-hour HH:MM time to run the daily forecast pipeline.",
    ),
    skip_initial: bool = typer.Option(
        False,
        "--skip-initial",
        help="Skip the immediate hourly refresh on start; wait for the next scheduled slot.",
    ),
    log_dir: str | None = typer.Option(
        None,
        "--log-dir",
        help="Directory for scheduler log files.  Defaults to 'logs/' in the working directory.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Start the automated scheduler daemon (hourly + daily pipelines).

    \b
    Runs two recurring pipelines:
      1. Hourly  -- run-hourly-refresh (ingest -> normalize -> drift -> provenance)
      2. Daily   -- build-datasets, then run-daily-forecast (train -> forecast -> recommend)
                   Fires at --daily-time (local HH:MM, default 07:00).

    \b
    On startup the daemon immediately runs an hourly refresh unless
    --skip-initial is set.  Each pipeline step is a CLI sub-process with its
    own logging and exit code.  Failures are logged but do not stop the daemon.

    \b
    Press Ctrl-C to stop gracefully.

    \b
    Alternative: register Windows Task Scheduler tasks instead of running
    this daemon.  See scripts/setup_tasks.bat for one-command setup.
    """
    from pathlib import Path as _Path

    from wow_forecaster.scheduler import SchedulerDaemon

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_realm = realm or (list(config.realms.defaults)[0] if config.realms.defaults else "us")
    target_db = db_path or config.database.db_path
    target_log_dir = _Path(log_dir) if log_dir else _Path("logs")

    typer.echo("Starting scheduler daemon...")
    typer.echo(f"  Realm      : {target_realm}")
    typer.echo(f"  DB         : {target_db}")
    typer.echo(f"  Daily time : {daily_time}")
    typer.echo(f"  Log dir    : {target_log_dir}")
    typer.echo(f"  Initial run: {'skipped' if skip_initial else 'immediate'}")
    typer.echo("")
    typer.echo("Press Ctrl-C to stop.")
    typer.echo("")

    daemon = SchedulerDaemon(
        realm=target_realm,
        db_path=str(target_db),
        daily_time=daily_time,
        skip_initial_hourly=skip_initial,
        log_dir=target_log_dir,
    )
    daemon.start()


# ── Crafting commands ──────────────────────────────────────────────────────────

@app.command("seed-recipes")
def seed_recipes(
    expansion: str | None = typer.Option(
        None,
        "--expansion",
        "-e",
        help=(
            "Expansion slug to seed (e.g. 'midnight', 'tww'). "
            "Defaults to transfer_target from config (most recently released expansion)."
        ),
    ),
    all_expansions: bool = typer.Option(
        False,
        "--all",
        help="Seed all expansions (full history). Overrides --expansion.",
    ),
    professions: str | None = typer.Option(
        None,
        "--professions",
        "-p",
        help=(
            "Comma-separated profession slugs to seed "
            "(e.g. 'alchemy,enchanting'). Defaults to all 7 primary crafting professions."
        ),
    ),
    db_path: str | None = typer.Option(None, "--db-path"),
    config_path: str | None = typer.Option(None, "--config"),
) -> None:
    """Seed recipe data from the Blizzard static Game Data API.

    Fetches profession skill tiers and individual recipe reagents, then upserts
    into the ``recipes`` and ``recipe_reagents`` DB tables.

    Run once after init-db, and again whenever a new patch adds recipes.
    Requires BLIZZARD_CLIENT_ID and BLIZZARD_CLIENT_SECRET in .env.

    Examples::

        wow-forecaster seed-recipes                     # midnight (default)
        wow-forecaster seed-recipes --expansion tww
        wow-forecaster seed-recipes --all               # all expansions
        wow-forecaster seed-recipes --professions alchemy,enchanting
    """
    import os as _os

    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.ingestion.blizzard_client import BlizzardClient
    from wow_forecaster.recipes.recipe_seeder import RecipeSeeder

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    client_id = _os.environ.get("BLIZZARD_CLIENT_ID")
    client_secret = _os.environ.get("BLIZZARD_CLIENT_SECRET")
    if not client_id or not client_secret:
        typer.echo(
            "[ERROR] BLIZZARD_CLIENT_ID and BLIZZARD_CLIENT_SECRET must be set in .env.",
            err=True,
        )
        raise typer.Exit(code=1)

    client = BlizzardClient(
        client_id=client_id,
        client_secret=client_secret,
        region="us",
    )

    target_db = db_path or config.database.db_path
    target_profs = (
        [p.strip() for p in professions.split(",") if p.strip()]
        if professions
        else config.crafting.target_professions
    )

    expansions_to_seed: list[str]
    if all_expansions:
        expansions_to_seed = list(config.expansions.known)
        typer.echo(f"Seeding all {len(expansions_to_seed)} expansions...")
    else:
        target_expansion = expansion or config.expansions.transfer_target
        expansions_to_seed = [target_expansion]
        typer.echo(f"Seeding expansion: {target_expansion}")

    typer.echo(f"Professions : {', '.join(target_profs)}")
    typer.echo(f"DB          : {target_db}")

    total_upserted = 0
    total_errors = 0

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        seeder = RecipeSeeder(conn, client)
        for exp in expansions_to_seed:
            typer.echo(f"\n  Expansion: {exp}")
            try:
                stats = seeder.seed(expansion_slug=exp, professions=target_profs)
                typer.echo(
                    f"    Upserted: {stats.recipes_upserted}  "
                    f"Skipped: {stats.recipes_skipped}  "
                    f"Errors: {len(stats.errors)}"
                )
                total_upserted += stats.recipes_upserted
                total_errors += len(stats.errors)
            except Exception as exc:
                typer.echo(f"    [ERROR] {exc}", err=True)
                total_errors += 1

    typer.echo(f"\nTotal upserted: {total_upserted}  Errors: {total_errors}")
    typer.echo("[OK] seed-recipes complete.")


@app.command("build-margins")
def build_margins(
    realm: str | None = typer.Option(
        None, "--realm", "-r", help="Realm/region slug (default: first in config.realms.defaults)."
    ),
    days: int = typer.Option(
        30, "--days", "-d", help="Number of historical days to (re)compute margins for."
    ),
    db_path: str | None = typer.Option(None, "--db-path"),
    config_path: str | None = typer.Option(None, "--config"),
) -> None:
    """Compute crafting margin snapshots from market price history.

    For each recipe in the DB, looks up ingredient and output item prices in
    ``market_observations_normalized`` and writes daily margin snapshots to
    ``crafting_margin_snapshots``.

    Run after build-datasets and whenever you want fresh margin history.
    Idempotent — re-running updates existing snapshots.

    Examples::

        wow-forecaster build-margins
        wow-forecaster build-margins --days 60
        wow-forecaster build-margins --realm us --days 30
    """
    from datetime import date as _date

    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.recipes.margin_calculator import MarginCalculator

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_realm = realm or (
        list(config.realms.defaults)[0] if config.realms.defaults else "us"
    )
    target_db = db_path or config.database.db_path

    typer.echo(f"Computing margins: realm={target_realm}, days={days}")
    typer.echo(f"DB: {target_db}")

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        calc = MarginCalculator(
            conn,
            min_coverage=config.crafting.min_ingredient_coverage,
        )
        stats = calc.compute_margins(
            realm_slug=target_realm,
            lookback_days=days,
            end_date=_date.today(),
        )

    typer.echo(f"  Recipes processed      : {stats.recipes_processed}")
    typer.echo(f"  Snapshots written      : {stats.snapshots_written}")
    typer.echo(f"  Snapshots skipped      : {stats.snapshots_skipped}")
    typer.echo(f"  No output price        : {stats.recipes_no_output_price}")
    typer.echo(f"  Low ingredient coverage: {stats.recipes_low_coverage}")
    typer.echo("[OK] build-margins complete.")


@app.command("report-crafting")
def report_crafting(
    realm: str | None = typer.Option(
        None, "--realm", "-r", help="Realm/region slug (default: first in config.realms.defaults)."
    ),
    top_n: int = typer.Option(
        10, "--top-n", "-n", help="Number of crafting opportunities to show."
    ),
    export: str | None = typer.Option(
        None, "--export", help="Path to write CSV export of results."
    ),
    db_path: str | None = typer.Option(None, "--db-path"),
    config_path: str | None = typer.Option(None, "--config"),
) -> None:
    """Show top crafting opportunities with temporal window analysis.

    For each recipe, displays the best (buy_mats, sell_output) timing window
    and whether the margin is currently expanding or compressing.

    Requires: seed-recipes + build-margins (+ run-daily-forecast for forecasts).

    Examples::

        wow-forecaster report-crafting
        wow-forecaster report-crafting --top-n 20
        wow-forecaster report-crafting --export crafting.csv
    """
    import csv as _csv
    from datetime import date as _date

    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.recommendations.crafting_advisor import (
        build_crafting_opportunities,
        rank_crafting_opportunities,
    )

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_realm = realm or (
        list(config.realms.defaults)[0] if config.realms.defaults else "us"
    )
    target_db = db_path or config.database.db_path
    run_date = _date.today()

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        opportunities = build_crafting_opportunities(
            conn=conn,
            realm_slug=target_realm,
            run_date=run_date,
            compression_slope_threshold=config.crafting.compression_slope_threshold,
            expansion_slope_threshold=config.crafting.expansion_slope_threshold,
            margin_history_days=config.crafting.margin_history_days,
            min_volume_units=config.crafting.min_volume_units,
            min_ingredient_coverage=config.crafting.min_ingredient_coverage,
            allowed_expansions=config.crafting.allowed_expansions or None,
        )
        ranked = rank_crafting_opportunities(opportunities, top_n=top_n)

    if not ranked:
        typer.echo(
            "No crafting opportunities found. "
            "Run seed-recipes and build-margins first, "
            "and ensure market data is available for this realm."
        )
        return

    # ── Table header ──────────────────────────────────────────────────────────
    typer.echo(f"\nCrafting Opportunities -- {target_realm} -- {run_date}")
    typer.echo("=" * 76)
    header = f"{'#':<3} {'Recipe':<36} {'Prof':<14} {'Status':<11} {'Best Window':<12} {'Margin'}"
    typer.echo(header)
    typer.echo("-" * 76)

    for i, opp in enumerate(ranked, start=1):
        name = (opp.recipe_name or f"Recipe #{opp.recipe_id}")[:36]
        prof = opp.profession_slug[:14]
        status = opp.margin_status.upper()[:11]
        best_w = opp.best_window.value[:12]
        if opp.best_window_margin_gold is not None:
            margin_str = f"{opp.best_window_margin_gold:.1f}g"
            if opp.best_window_margin_pct is not None:
                margin_str += f" ({opp.best_window_margin_pct * 100:.0f}%)"
        else:
            margin_str = "n/a"
        typer.echo(f"{i:<3} {name:<36} {prof:<14} {status:<11} {best_w:<12} {margin_str}")

    # ── Detailed view ─────────────────────────────────────────────────────────
    typer.echo("")
    for i, opp in enumerate(ranked, start=1):
        name = opp.recipe_name or f"Recipe #{opp.recipe_id}"
        typer.echo(f"[{i}] {name}  ({opp.profession_slug})")

        rank_str = (
            f"{opp.margin_pct_rank * 100:.0f}th percentile"
            if opp.margin_pct_rank is not None
            else "no history"
        )
        slope_str = (
            f"{opp.margin_slope_7d:+.4f}/day"
            if opp.margin_slope_7d is not None
            else "n/a"
        )
        typer.echo(
            f"    Status: {opp.margin_status.upper()}  "
            f"(slope={slope_str}, {rank_str}, {config.crafting.margin_history_days}-day history)"
        )
        typer.echo(
            f"    Volume: {opp.quantity_sum_7d:.0f} units/week  "
            f"(vol_score={opp.volume_score:.2f})"
        )
        typer.echo(f"    Ingredient coverage: {opp.ingredient_coverage_pct * 100:.0f}%")
        typer.echo("    Windows:")

        from wow_forecaster.recommendations.crafting_advisor import CraftingWindow
        for w in CraftingWindow:
            m = opp.windows.get(w)
            if m is None:
                margin_line = "  n/a"
            else:
                sell_price = opp.window_sell_prices.get(w)
                if sell_price and sell_price > 0:
                    pct = m / sell_price * 100
                    margin_line = f"  {m:>8.1f}g ({pct:.0f}%)"
                else:
                    margin_line = f"  {m:>8.1f}g"
            best_marker = " <- BEST" if w == opp.best_window else ""
            typer.echo(f"      {w.value:<14}{margin_line}{best_marker}")
        typer.echo("")

    # ── CSV export ────────────────────────────────────────────────────────────
    if export:
        export_path = Path(export)
        export_path.parent.mkdir(parents=True, exist_ok=True)

        from wow_forecaster.recommendations.crafting_advisor import CraftingWindow

        fieldnames = [
            "rank", "recipe_id", "recipe_name", "profession_slug", "output_item_id",
            "margin_status", "margin_slope_7d", "margin_pct_rank",
            "best_window", "best_window_margin_gold", "best_window_margin_pct",
            "current_output_price_gold", "current_craft_cost_gold", "current_margin_gold",
            "ingredient_coverage_pct", "quantity_sum_7d", "volume_score", "opportunity_score",
        ] + [f"margin_{w.name.lower()}_gold" for w in CraftingWindow]

        with open(export_path, "w", newline="", encoding="utf-8") as f:
            writer = _csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i, opp in enumerate(ranked, start=1):
                row: dict = {
                    "rank": i,
                    "recipe_id": opp.recipe_id,
                    "recipe_name": opp.recipe_name,
                    "profession_slug": opp.profession_slug,
                    "output_item_id": opp.output_item_id,
                    "margin_status": opp.margin_status,
                    "margin_slope_7d": opp.margin_slope_7d,
                    "margin_pct_rank": opp.margin_pct_rank,
                    "best_window": opp.best_window.value,
                    "best_window_margin_gold": opp.best_window_margin_gold,
                    "best_window_margin_pct": opp.best_window_margin_pct,
                    "current_output_price_gold": opp.current_output_price_gold,
                    "current_craft_cost_gold": opp.current_craft_cost_gold,
                    "current_margin_gold": opp.current_margin_gold,
                    "ingredient_coverage_pct": opp.ingredient_coverage_pct,
                    "quantity_sum_7d": opp.quantity_sum_7d,
                    "volume_score": opp.volume_score,
                    "opportunity_score": opp.opportunity_score,
                }
                for w in CraftingWindow:
                    row[f"margin_{w.name.lower()}_gold"] = opp.windows.get(w)
                writer.writerow(row)

        typer.echo(f"[OK] Exported {len(ranked)} rows -> {export_path}")
    else:
        typer.echo(f"[OK] {len(ranked)} opportunities shown.")


@app.command("report-recipe-status")
def report_recipe_status(
    expansion: str | None = typer.Option(
        None,
        "--expansion",
        help="Filter to a single expansion slug (e.g. 'midnight'). Default: all.",
    ),
    db_path: str | None = typer.Option(None, "--db-path", help="Override DB path."),
    config_path: Path | None = typer.Option(None, "--config", help="Config file path."),
) -> None:
    """Show recipe seeding status: counts by expansion + profession, reagent coverage,
    margin snapshots.

    Use this to verify that seed-recipes and build-margins ran successfully.

    Examples::

        wow-forecaster report-recipe-status
        wow-forecaster report-recipe-status --expansion midnight
    """
    config = _load_config_or_exit(config_path)
    target_db = db_path or config.database.db_path

    from wow_forecaster.db.connection import get_connection

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        # ── Totals ────────────────────────────────────────────────────────────
        total_recipes = conn.execute("SELECT COUNT(*) FROM recipes;").fetchone()[0]
        total_reagents = conn.execute("SELECT COUNT(*) FROM recipe_reagents;").fetchone()[0]
        total_margins = conn.execute(
            "SELECT COUNT(*) FROM crafting_margin_snapshots;"
        ).fetchone()[0]
        no_reagent_count = conn.execute(
            """
            SELECT COUNT(*) FROM recipes r
            WHERE NOT EXISTS (
                SELECT 1 FROM recipe_reagents rr WHERE rr.recipe_id = r.recipe_id
            )
            """
        ).fetchone()[0]

        typer.echo(f"\n  Total recipes        : {total_recipes}")
        typer.echo(f"  Total reagent rows   : {total_reagents}")
        typer.echo(f"  Recipes w/o reagents : {no_reagent_count}")
        typer.echo(f"  Margin snapshots     : {total_margins}")

        # ── Per expansion + profession breakdown ───────────────────────────────
        params: list = []
        where = ""
        if expansion:
            where = "WHERE r.expansion_slug = ?"
            params.append(expansion)

        rows = conn.execute(
            f"""
            SELECT
                r.expansion_slug,
                r.profession_slug,
                COUNT(r.recipe_id)                                      AS recipes,
                COUNT(rr.recipe_id)                                     AS with_reagents,
                ROUND(COUNT(rr.recipe_id) * 100.0 / COUNT(r.recipe_id), 1) AS pct_covered
            FROM recipes r
            LEFT JOIN (
                SELECT DISTINCT recipe_id FROM recipe_reagents
            ) rr ON rr.recipe_id = r.recipe_id
            {where}
            GROUP BY r.expansion_slug, r.profession_slug
            ORDER BY r.expansion_slug, r.profession_slug
            """,
            params,
        ).fetchall()

        if not rows:
            typer.echo("\n  No recipes found. Run seed-recipes first.")
            return

        typer.echo("")
        typer.echo(
            f"  {'Expansion':<18} {'Profession':<20} {'Recipes':>8} "
            f"{'w/Reagents':>11} {'Coverage':>9}"
        )
        typer.echo("  " + "-" * 70)

        current_exp = None
        exp_total = 0
        for row in rows:
            exp, prof, recipe_cnt, with_reag, pct = row
            if exp != current_exp:
                if current_exp is not None:
                    typer.echo(f"  {'':18} {'  subtotal':<20} {exp_total:>8}")
                    typer.echo("")
                current_exp = exp
                exp_total = 0
            typer.echo(
                f"  {exp:<18} {prof:<20} {recipe_cnt:>8} {with_reag:>11} {pct:>8.1f}%"
            )
            exp_total += recipe_cnt

        if current_exp is not None:
            typer.echo(f"  {'':18} {'  subtotal':<20} {exp_total:>8}")

        # ── Margin snapshot freshness ──────────────────────────────────────────
        margin_rows = conn.execute(
            """
            SELECT realm_slug, MAX(obs_date) AS latest, COUNT(*) AS snapshots
            FROM crafting_margin_snapshots
            GROUP BY realm_slug
            ORDER BY realm_slug
            """
        ).fetchall()

        typer.echo("")
        if margin_rows:
            typer.echo(f"  {'Realm':<16} {'Latest obs_date':<18} {'Snapshots':>10}")
            typer.echo("  " + "-" * 46)
            for realm_slug, latest, snaps in margin_rows:
                typer.echo(f"  {realm_slug:<16} {latest:<18} {snaps:>10}")
        else:
            typer.echo("  No margin snapshots found. Run build-margins first.")

        typer.echo("")


@app.command("report-feature-importance")
def report_feature_importance(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug to inspect (e.g. 'us'). Uses first config default if omitted.",
    ),
    horizon: list[str] | None = typer.Option(
        None,
        "--horizon",
        help="Horizon(s) to inspect: 1d, 7d, 28d. Repeatable. Default: all.",
    ),
    top_n: int = typer.Option(
        20,
        "--top-n",
        help="Number of top features to display per horizon (by chosen importance type).",
    ),
    importance_type: str = typer.Option(
        "gain",
        "--importance-type",
        help="Importance method: 'gain' (total split gain, recommended) or 'split' (split count).",
    ),
    export: Path | None = typer.Option(
        None,
        "--export",
        help="Write full importance table to CSV at this path.",
    ),
    artifact_dir_override: str | None = typer.Option(
        None,
        "--artifact-dir",
        help="Override model artifact directory from config.",
    ),
    config_path: Path | None = typer.Option(None, "--config", help="Config file path."),
) -> None:
    """Show LightGBM feature importance from the most recent trained model artifacts.

    Loads the latest .pkl artifact per horizon and displays features ranked by
    gain importance (contribution to reducing prediction error) and split count
    (how often the feature is used to make branching decisions).

    Use 'gain' (default) to see which features actually move predictions.
    Use 'split' to see which features are queried most often, regardless of effect size.

    \b
    Examples::

        wow-forecaster report-feature-importance
        wow-forecaster report-feature-importance --realm us --horizon 7d
        wow-forecaster report-feature-importance --top-n 10 --importance-type split
        wow-forecaster report-feature-importance --export importance.csv
    """
    from wow_forecaster.ml.lgbm_model import LightGBMForecaster

    config = _load_config_or_exit(config_path)
    target_realm    = realm or list(config.realms.defaults)[0]
    target_horizons = list(horizon) if horizon else ["1d", "7d", "28d"]
    art_dir         = (
        Path(artifact_dir_override) if artifact_dir_override else Path(config.model.artifact_dir)
    )

    if importance_type not in ("gain", "split"):
        typer.echo(
            f"[ERROR] --importance-type must be 'gain' or 'split', got '{importance_type}'",
            err=True,
        )
        raise typer.Exit(code=1)

    all_export_rows: list[dict] = []
    any_found = False

    for h in target_horizons:
        # Artifact naming convention: lgbm_{horizon}d_{realm}_{YYYY-MM-DD}.pkl
        candidates = sorted(art_dir.glob(f"lgbm_{h}_{target_realm}_*.pkl"))
        if not candidates:
            typer.echo(
                f"\n  [{h}] No artifact found in {art_dir} matching "
                f"lgbm_{h}_{target_realm}_*.pkl"
            )
            typer.echo(f"       Run 'train-model --realm {target_realm}' to generate one.")
            continue

        artifact_path = candidates[-1]  # ISO date suffix -> lexicographic = chronological
        any_found = True

        try:
            forecaster = LightGBMForecaster.load(artifact_path)
        except Exception as exc:
            typer.echo(f"\n  [{h}] Failed to load {artifact_path.name}: {exc}", err=True)
            continue

        if not forecaster.is_fitted:
            typer.echo(
                f"\n  [{h}] Artifact {artifact_path.name} exists but model is not fitted."
            )
            continue

        gain_vals  = forecaster._booster.feature_importance(importance_type="gain")
        split_vals = forecaster._booster.feature_importance(importance_type="split")
        feat_cols  = forecaster._feature_cols

        total_gain  = max(float(sum(gain_vals)),  1.0)
        total_split = max(float(sum(split_vals)), 1.0)

        rows = [
            {
                "horizon":   h,
                "rank":      0,
                "feature":   col,
                "gain":      float(g),
                "gain_pct":  float(g) / total_gain  * 100.0,
                "splits":    int(s),
                "split_pct": float(s) / total_split * 100.0,
            }
            for col, g, s in zip(feat_cols, gain_vals, split_vals, strict=False)
        ]

        sort_key = "gain" if importance_type == "gain" else "splits"
        rows.sort(key=lambda r: r[sort_key], reverse=True)
        for i, row in enumerate(rows, 1):
            row["rank"] = i

        val_str = ""
        if forecaster._val_metrics:
            val_str = "  ".join(
                f"{k}={v:.4f}" for k, v in sorted(forecaster._val_metrics.items())
            )

        typer.echo(f"\n  Feature Importance [{h}]  artifact: {artifact_path.name}")
        typer.echo(f"  Trained: {forecaster._trained_at}  |  rows: {forecaster._training_rows}")
        if val_str:
            typer.echo(f"  Val:     {val_str}")
        typer.echo("")
        typer.echo(
            f"  {'#':<4} {'Feature':<34} "
            f"{'Gain':>12} {'Gain%':>7}  {'Splits':>7} {'Split%':>7}"
        )
        typer.echo("  " + "-" * 77)

        for row in rows[:top_n]:
            typer.echo(
                f"  {row['rank']:<4} {row['feature']:<34} "
                f"{row['gain']:>12.1f} {row['gain_pct']:>6.1f}%  "
                f"{row['splits']:>7} {row['split_pct']:>6.1f}%"
            )

        if len(rows) > top_n:
            typer.echo(
                f"  ... {len(rows) - top_n} more features "
                f"(use --top-n {len(rows)} to see all)"
            )

        all_export_rows.extend(rows)

    if not any_found:
        typer.echo(
            f"\n[WARN] No model artifacts found for realm '{target_realm}'. "
            "Run 'train-model' first."
        )

    if export and all_export_rows:
        import csv as _csv

        export_path = Path(export)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["horizon", "rank", "feature", "gain", "gain_pct", "splits", "split_pct"]
        with open(export_path, "w", newline="", encoding="utf-8") as fout:
            writer = _csv.DictWriter(fout, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_export_rows)
        typer.echo(f"\n  Exported: {export_path}")

    typer.echo("")


@app.command("prune-snapshots")
def prune_snapshots(
    days: int = typer.Option(
        0,
        "--days",
        help=(
            "Retain data for this many days; older data is deleted. "
            "0 = use retention.raw_snapshot_days from config (default 30)."
        ),
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Report what would be deleted without actually deleting anything.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Delete raw Blizzard API data older than the retention window.

    Enforces Blizzard Developer API ToS section 2.r, which requires that
    raw API data be deleted within 30 days of acquisition.

    Deletes:
      - Raw JSON snapshot files under data/raw/snapshots/blizzard_api/
      - market_observations_raw DB rows (and their normalized FK children)

    Derived artefacts (Parquet features, model weights, recommendations)
    are NOT deleted -- the 30-day TTL only applies to raw API data.

    Use --dry-run to preview deletions without committing them.
    """
    from wow_forecaster.governance.pruner import SnapshotPruner

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    retention_days = days if days > 0 else config.retention.raw_snapshot_days

    typer.echo(
        f"Pruning raw data older than {retention_days} days"
        + (" [DRY RUN]" if dry_run else "")
        + " ..."
    )

    pruner = SnapshotPruner(
        raw_dir=config.data.raw_dir,
        db_path=config.database.db_path,
        retention_days=retention_days,
        busy_timeout_ms=config.database.busy_timeout_ms,
        wal_mode=config.database.wal_mode,
    )

    result = pruner.prune(dry_run=dry_run)

    if result.errors:
        for err in result.errors:
            typer.echo(f"  [WARN] {err}", err=True)

    typer.echo(f"  Cutoff date:   {result.cutoff_date}")
    typer.echo(f"  Files deleted: {result.files_deleted}")
    typer.echo(f"  Dirs removed:  {result.dirs_removed}")
    typer.echo(f"  Raw DB rows:   {result.raw_rows_deleted}")
    typer.echo(f"  Norm DB rows:  {result.norm_rows_deleted}")

    if dry_run:
        typer.echo("")
        typer.echo("[DRY RUN] No data was deleted. Re-run without --dry-run to delete.")
    elif result.errors:
        typer.echo("")
        typer.echo(f"[PARTIAL] Prune completed with {len(result.errors)} error(s).")
        raise typer.Exit(code=1)
    else:
        typer.echo("")
        typer.echo("[OK] Prune complete.")


@app.command("checkpoint-db")
def checkpoint_db_cmd(
    mode: str = typer.Option(
        "TRUNCATE",
        "--mode",
        help="Checkpoint mode: PASSIVE, FULL, RESTART, or TRUNCATE.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Force a WAL checkpoint to merge the write-ahead log into the main database.

    Use this when the WAL file grows large (visible as a .db-wal file next
    to the database).  TRUNCATE mode (default) resets the WAL to zero bytes
    on success.  PASSIVE never blocks but may leave pages un-checkpointed.
    """
    import os

    from wow_forecaster.db.connection import get_connection

    config = _load_config_or_exit(config_path)
    db_path = config.database.db_path
    wal_path = db_path + "-wal"

    if os.path.exists(wal_path):
        wal_mb = os.path.getsize(wal_path) / 1024 / 1024
        typer.echo(f"  WAL size before: {wal_mb:.1f} MB")
    else:
        typer.echo("  WAL file not present (nothing to checkpoint).")
        return

    valid_modes = ("PASSIVE", "FULL", "RESTART", "TRUNCATE")
    mode_upper = mode.upper()
    if mode_upper not in valid_modes:
        typer.echo(f"  [ERROR] Invalid mode '{mode}'. Choose from: {', '.join(valid_modes)}")
        raise typer.Exit(code=1)

    with get_connection(
        db_path,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        result = conn.execute(f"PRAGMA wal_checkpoint({mode_upper});").fetchone()
        busy, log_pages, checkpointed = result

    if os.path.exists(wal_path):
        wal_mb_after = os.path.getsize(wal_path) / 1024 / 1024
        typer.echo(f"  WAL size after:  {wal_mb_after:.1f} MB")
    else:
        typer.echo("  WAL size after:  0.0 MB")

    if busy:
        typer.echo(
            f"  [WARN] Checkpoint incomplete (busy). "
            f"log={log_pages} checkpointed={checkpointed}"
        )
        typer.echo("  Another process may be using the database. Retry when idle.")
        raise typer.Exit(code=1)
    else:
        typer.echo(f"  [OK] Checkpoint complete. log={log_pages} checkpointed={checkpointed}")


@app.command("export-tsm")
def export_tsm_cmd(
    realm: str | None = typer.Option(
        None,
        "--realm",
        help="Realm slug. Uses first config default if omitted.",
    ),
    horizon: str = typer.Option(
        "1d",
        "--horizon",
        help="Forecast horizon to export (1d, 7d, 28d).",
    ),
    min_roi: float = typer.Option(
        0.10,
        "--min-roi",
        help="Minimum ROI for inclusion (default 0.10 = 10%%).",
    ),
    output: str | None = typer.Option(
        None,
        "--output",
        help="Write TSM import string to this file path.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Export item buy signals as a TSM import string.

    \b
    Reads item-level forecasts from the DB, filters to buy signals with
    ROI >= --min-roi, and prints a comma-separated i:XXXX string you can
    paste into TradeSkillMaster's group import or shopping dialog.

    \b
    Only items with item-level forecast coverage are included.  Run
    'run-daily-forecast' to generate item-level forecasts first.

    \b
    Examples:
        wow-forecaster export-tsm
        wow-forecaster export-tsm --horizon 7d --min-roi 0.15
        wow-forecaster export-tsm --output tsm_export.txt
    """
    import sqlite3 as _sqlite3
    from pathlib import Path as _Path

    from wow_forecaster.reporting.tsm_export import (
        build_tsm_import_string,
        fetch_tsm_export_items,
        write_tsm_export,
    )

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    target_realm = realm or config.realms.defaults[0]
    db_path = _Path(config.database.db_path)

    conn = _sqlite3.connect(str(db_path))
    conn.row_factory = _sqlite3.Row
    try:
        items = fetch_tsm_export_items(
            conn=conn,
            realm_slug=target_realm,
            horizon=horizon,
            min_roi_pct=min_roi,
        )
    finally:
        conn.close()

    if not items:
        typer.echo(
            f"\n[INFO] No buy signals found for realm={target_realm} "
            f"horizon={horizon} min_roi={min_roi:.0%}"
        )
        typer.echo("       Run 'wow-forecaster run-daily-forecast' first.")
        raise typer.Exit(code=0)

    tsm_string = build_tsm_import_string(items)
    typer.echo(f"\n  TSM Export -- {target_realm} [{horizon}] >= {min_roi:.0%} ROI")
    typer.echo(f"  Items: {len(items)}")
    typer.echo("")
    typer.echo(f"  {tsm_string}")
    typer.echo("")

    if output:
        p = write_tsm_export(items, _Path(output))
        typer.echo(f"  Written to: {p}")

    typer.echo("[OK] export-tsm complete.")


@app.command("backup-durable-db")
def backup_durable_db_cmd(
    output_dir: str | None = typer.Option(
        None,
        "--output-dir",
        help="Directory for local .db.gz backups (default from [backup] config).",
    ),
    upload: bool = typer.Option(
        True,
        "--upload/--no-upload",
        help="Upload the backup to the R2 backup bucket (reads BACKUP_S3_* from .env).",
    ),
    keep_local: int | None = typer.Option(
        None,
        "--keep-local",
        help="Number of most-recent local backups to keep (default from config).",
    ),
    skip_row: list[str] | None = typer.Option(
        None,
        "--skip-row",
        help=(
            "Leave one source row out of the copy, as TABLE:ROWID (repeatable). "
            "For a key a damaged UNIQUE index let in twice; see docs/db-backup.md."
        ),
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Back up the durable tables to a restorable .db.gz (and optionally R2).

    \b
    Writes a fresh SQLite file containing every table except the two large
    per-observation tables (which are recreated empty), so the file is a
    drop-in restore. The build never scans the multi-GB observation tables.
    With --upload (default), the .db.gz is sent to the separate, no-expiry R2
    backup bucket configured via BACKUP_S3_* in .env.  See docs/db-backup.md.

    \b
    Examples:
        wow-forecaster backup-durable-db --no-upload
        wow-forecaster backup-durable-db
        wow-forecaster backup-durable-db --keep-local 14
        wow-forecaster backup-durable-db --skip-row daily_rollup_item:1038832
    """
    from wow_forecaster.backup.durable_backup import parse_skip_rows, run_backup

    try:
        skip_rows = parse_skip_rows(skip_row or [])
    except ValueError as exc:
        typer.echo(f"\n[ERROR] {exc}", err=True)
        raise typer.Exit(code=1) from exc

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    do_upload = upload and config.backup.upload_enabled

    try:
        result = run_backup(
            config,
            upload=do_upload,
            keep_local=keep_local,
            output_dir=output_dir,
            skip_rows=skip_rows,
        )
    except Exception as exc:
        typer.echo(f"\n[ERROR] backup-durable-db failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    total_rows = sum(result.tables_copied.values())
    typer.echo("")
    typer.echo(f"  Local backup : {result.gz_path}")
    typer.echo(
        f"  Size         : {result.bytes_raw:,} bytes raw "
        f"-> {result.bytes_gz:,} bytes gzipped"
    )
    typer.echo(f"  Tables       : {len(result.tables_copied)} ({total_rows:,} rows copied)")
    for name, rowids in sorted(result.rows_skipped.items()):
        typer.echo("  Skipped rows : " + ", ".join(f"{name}:{rowid}" for rowid in rowids))
    if result.uploaded:
        typer.echo(f"  Uploaded to  : {result.object_key}")
    elif not upload:
        typer.echo("  Upload       : skipped (--no-upload)")
    else:
        typer.echo("  Upload       : skipped (disabled in [backup] config)")
    typer.echo("")
    typer.echo("[OK] backup-durable-db complete.")


@app.command("sync-snapshots")
def sync_snapshots_cmd(
    since: str | None = typer.Option(
        None,
        "--since",
        help="Oldest capture date to consider (YYYY-MM-DD). Defaults to "
             "cloud_sync.max_backfill_days back; always clamped to the "
             "retention window.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Report what would be ingested and rolled up. No data is written.",
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        help="Cap objects ingested this run (0 = no cap). Overrides config.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Ingest cloud-captured snapshots the local pipeline has not seen.

    \b
    The commodities endpoint serves only the current snapshot, so hours missed
    while this machine slept are unrecoverable from the API. The cloud capture
    stores them hourly in R2; this drains that backlog through the normal ingest
    path, then normalizes and rolls up.

    \b
    Idempotent: objects already ingested, and UTC hours this machine already
    captured for itself, are skipped, so re-running ingests nothing twice.
    Every call first normalizes any rows an earlier call left, and rolls up
    each date that is behind, from --since to today and on any date it put
    rows on. A call that failed or died part way is finished by the next one,
    unless normalize fails again: then nothing is ingested and the rows
    waiting are counted.
    Reads SNAPSHOT_S3_* from .env. See docs/cloud-capture.md.

    \b
    Examples:
        wow-forecaster sync-snapshots --dry-run
        wow-forecaster sync-snapshots
        wow-forecaster sync-snapshots --since 2026-07-20 --limit 0
    """
    from wow_forecaster.pipeline.sync_stage import sync_snapshots

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    since_dt: datetime | None = None
    if since:
        try:
            since_dt = datetime.strptime(since, "%Y-%m-%d")
        except ValueError as exc:
            typer.echo(f"\n[ERROR] --since must be YYYY-MM-DD, got {since!r}", err=True)
            raise typer.Exit(code=1) from exc

    try:
        result = sync_snapshots(
            config, since=since_dt, dry_run=dry_run, limit=limit
        )
    except Exception as exc:
        typer.echo(f"\n[ERROR] sync-snapshots failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("")
    typer.echo(f"  Objects listed   : {result.listed}")
    typer.echo(f"  Selected         : {result.selected}")
    typer.echo(f"  Skipped          : {result.skips.total()} ({result.skips.summary()})")
    def _echo_not_rolled_up() -> None:
        for realm, obs_date, state, normalized, rolled_up in result.dates_not_rolled_up:
            typer.echo(
                f"  Not rolled up    : {obs_date} ({realm}) {state}, "
                f"{normalized:,} normalized against {rolled_up:,} rolled up"
            )

    def _echo_waiting() -> None:
        # None is a count that could not be read, which is not zero.
        if result.rows_waiting is None:
            typer.echo("  Not normalized   : not read")
        elif result.rows_waiting:
            dates = result.rows_waiting_dates
            span = f", {dates[0]} to {dates[-1]}" if dates else ""
            typer.echo(
                f"  Not normalized   : {result.rows_waiting:,} raw rows waiting{span}"
            )

    if result.dry_run:
        if result.dates_would_roll_up:
            typer.echo(f"  Would roll up    : {', '.join(result.dates_would_roll_up)}")
        _echo_not_rolled_up()
        _echo_waiting()
        typer.echo("")
        typer.echo("[OK] sync-snapshots dry run complete (nothing was written).")
        return

    if result.ingest_skipped:
        typer.echo(
            "  Ingest           : skipped, rows an earlier call left could not be normalized"
        )
    typer.echo(f"  Ingested         : {result.ingested}")
    typer.echo(f"  Observations     : {result.observations_inserted:,} inserted")
    if result.items_skipped_fk:
        typer.echo(
            f"  Unknown items    : {result.items_skipped_fk:,} records skipped "
            "(item not in registry; run bootstrap-items)"
        )
    typer.echo(f"  Normalized       : {result.normalized_rows:,} rows")
    # Two lines on purpose (issue #179): a date is ingested as soon as its rows
    # are in, and rolled up only if normalize and the rollup both got that far.
    if result.dates_touched:
        typer.echo(f"  Dates ingested   : {', '.join(result.dates_touched)}")
    if result.dates_rolled_up:
        typer.echo(f"  Dates rolled up  : {', '.join(result.dates_rolled_up)}")
    _echo_not_rolled_up()
    if result.other_realms:
        typer.echo(
            f"  Other realms     : {', '.join(result.other_realms)} "
            "(ingested, not rolled up: not in the config)"
        )
    _echo_waiting()
    if result.truncated:
        typer.echo(
            f"  Capped           : {result.skips.over_limit} more objects waiting; "
            "re-run to continue"
        )
    typer.echo("")

    if result.failures:
        for key, error in result.failures:
            typer.echo(f"  [FAIL] {key}: {error}", err=True)
        typer.echo(
            f"\n[ERROR] sync-snapshots finished with {len(result.failures)} "
            "failure(s); they will be retried on the next run.",
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo("[OK] sync-snapshots complete.")


@app.command("generate-charts")
def generate_charts(
    realm: str | None = typer.Option(
        None, "--realm",
        help="Realm slug (e.g. 'us'). Uses first config default if omitted.",
    ),
    output_dir: str = typer.Option(
        "data/outputs/charts", "--output-dir",
        help="Directory to write chart images.",
    ),
    fmt: str = typer.Option(
        "png", "--format",
        help="Image format: png, svg, or both.",
    ),
    chart_type: str = typer.Option(
        "all", "--chart-type",
        help="Chart type to generate: all, forecast, backtest, features, "
             "recommendations, drift, transfer.",
    ),
    config_path: Path | None = typer.Option(None, "--config", help="Config file path."),
) -> None:
    """Generate publication-quality portfolio charts from pipeline outputs.

    Produces matplotlib charts saved to disk for use in README, notebooks,
    presentations, and social media.

    \b
    Examples::

        wow-forecaster generate-charts
        wow-forecaster generate-charts --format both --chart-type forecast
        wow-forecaster generate-charts --output-dir docs/images --format svg
    """
    config = _load_config_or_exit(config_path)
    target_realm = realm or list(config.realms.defaults)[0]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    formats = ("png", "svg") if fmt == "both" else (fmt,)
    types_to_gen = (
        ["forecast", "backtest", "features", "recommendations", "drift", "transfer"]
        if chart_type == "all" else [chart_type]
    )

    from wow_forecaster.viz.utils import save_chart

    db_path = str(config.database.db_path)
    data_root = Path(config.data.processed_dir).parent
    artifact_dir = str(data_root / "outputs" / "model_artifacts")
    recs_dir = str(data_root / "outputs" / "recommendations")
    monitoring_dir = str(data_root / "outputs" / "monitoring")
    backtest_dir = str(Path(config.data.processed_dir) / "backtest")

    generated = 0

    # ── Forecast charts ──────────────────────────────────────────────────
    if "forecast" in types_to_gen:
        from wow_forecaster.viz.charts.forecast_chart import plot_forecast_timeline
        from wow_forecaster.viz.data_queries import (
            fetch_archetypes,
            fetch_forecast_data,
            fetch_historical_prices,
        )

        typer.echo(f"  Generating forecast charts for realm={target_realm}...")
        df_fc = fetch_forecast_data(db_path, target_realm)
        df_arch = fetch_archetypes(db_path)

        if not df_fc.empty:
            # One chart per archetype (top 5 by latest forecast)
            arch_ids = df_fc["archetype_id"].dropna().unique()[:5]
            for aid in arch_ids:
                aid_int = int(aid)
                name_row = df_arch[df_arch["archetype_id"] == aid_int]
                name = (
                    name_row.iloc[0]["display_name"] if not name_row.empty
                    else f"Archetype {aid_int}"
                )
                df_hist = fetch_historical_prices(db_path, target_realm, aid_int)
                df_fc_arch = df_fc[df_fc["archetype_id"] == aid_int]
                fig = plot_forecast_timeline(df_hist, df_fc_arch, archetype_name=name)
                save_chart(fig, out / f"forecast_{aid_int}", formats=formats)
                import matplotlib.pyplot as plt
                plt.close(fig)
                generated += 1
        else:
            typer.echo("    [SKIP] No forecast data found.")

    # ── Backtest charts ──────────────────────────────────────────────────
    if "backtest" in types_to_gen:
        from wow_forecaster.viz.charts.backtest_chart import (
            plot_actual_vs_predicted_scatter,
            plot_directional_accuracy_heatmap,
            plot_residual_distribution,
            plot_walk_forward_mae,
        )
        from wow_forecaster.viz.data_queries import fetch_backtest_predictions

        typer.echo("  Generating backtest charts...")
        df_bt = fetch_backtest_predictions(backtest_dir, target_realm)

        if not df_bt.empty:
            for chart_fn, name in [
                (plot_actual_vs_predicted_scatter, "backtest_scatter"),
                (plot_residual_distribution, "backtest_residuals"),
                (plot_directional_accuracy_heatmap, "backtest_directional"),
                (plot_walk_forward_mae, "backtest_walk_forward"),
            ]:
                fig = chart_fn(df_bt)
                save_chart(fig, out / name, formats=formats)
                import matplotlib.pyplot as plt
                plt.close(fig)
                generated += 1
        else:
            typer.echo("    [SKIP] No backtest data found.")

    # ── Feature charts ───────────────────────────────────────────────────
    if "features" in types_to_gen:
        from wow_forecaster.viz.charts.feature_chart import (
            plot_feature_importance,
            plot_importance_by_horizon,
        )
        from wow_forecaster.viz.data_queries import fetch_feature_importance

        typer.echo("  Generating feature importance charts...")
        df_fi = fetch_feature_importance(artifact_dir, target_realm)

        if not df_fi.empty:
            fig = plot_feature_importance(df_fi, top_n=15)
            save_chart(fig, out / "feature_importance", formats=formats)
            import matplotlib.pyplot as plt
            plt.close(fig)
            generated += 1

            fig = plot_importance_by_horizon(df_fi)
            save_chart(fig, out / "feature_importance_by_horizon", formats=formats)
            plt.close(fig)
            generated += 1
        else:
            typer.echo("    [SKIP] No model artifacts found.")

    # ── Recommendation charts ────────────────────────────────────────────
    if "recommendations" in types_to_gen:
        from wow_forecaster.viz.charts.recommendation_chart import (
            plot_action_distribution,
            plot_roi_vs_uncertainty,
            plot_score_tornado,
        )
        from wow_forecaster.viz.data_queries import fetch_recommendation_scores

        typer.echo("  Generating recommendation charts...")
        df_recs = fetch_recommendation_scores(recs_dir, target_realm)

        if not df_recs.empty:
            for chart_fn, name in [
                (plot_score_tornado, "score_tornado"),
                (plot_action_distribution, "action_distribution"),
                (plot_roi_vs_uncertainty, "roi_vs_uncertainty"),
            ]:
                fig = chart_fn(df_recs)
                save_chart(fig, out / name, formats=formats)
                import matplotlib.pyplot as plt
                plt.close(fig)
                generated += 1
        else:
            typer.echo("    [SKIP] No recommendations found.")

    # ── Drift charts ─────────────────────────────────────────────────────
    if "drift" in types_to_gen:
        from wow_forecaster.viz.charts.drift_chart import plot_drift_timeline
        from wow_forecaster.viz.data_queries import fetch_drift_history

        typer.echo("  Generating drift charts...")
        df_drift = fetch_drift_history(monitoring_dir, target_realm)

        if not df_drift.empty:
            fig = plot_drift_timeline(df_drift)
            save_chart(fig, out / "drift_timeline", formats=formats)
            import matplotlib.pyplot as plt
            plt.close(fig)
            generated += 1
        else:
            typer.echo("    [SKIP] No drift history found.")

    # ── Transfer / cold-start charts ─────────────────────────────────────
    if "transfer" in types_to_gen:
        from wow_forecaster.viz.charts.transfer_chart import (
            plot_ci_width_by_category,
            plot_cold_start_blend_diagram,
        )
        from wow_forecaster.viz.data_queries import fetch_forecast_data

        typer.echo("  Generating transfer learning charts...")

        # Always generate the blend diagram (conceptual, no data needed)
        fig = plot_cold_start_blend_diagram()
        save_chart(fig, out / "cold_start_blend", formats=formats)
        import matplotlib.pyplot as plt
        plt.close(fig)
        generated += 1

        df_fc = fetch_forecast_data(db_path, target_realm)
        if not df_fc.empty:
            fig = plot_ci_width_by_category(df_fc)
            save_chart(fig, out / "ci_width_by_category", formats=formats)
            plt.close(fig)
            generated += 1

    typer.echo(f"\n[OK] generate-charts complete. {generated} chart(s) saved to {out}/")


@app.command("export-bi-bundle")
def export_bi_bundle(
    realm: str | None = typer.Option(
        None, "--realm",
        help="Realm slug (e.g. 'us'). Uses first config default if omitted.",
    ),
    output_dir: str = typer.Option(
        "data/exports/bi", "--output-dir",
        help="Directory to write BI export files.",
    ),
    fmt: str = typer.Option(
        "csv", "--format",
        help="Export format: csv or parquet.",
    ),
    include_backtest: bool = typer.Option(
        False, "--include-backtest",
        help="Include fact_backtest table (can be large).",
    ),
    data_dict: bool = typer.Option(
        True, "--data-dictionary/--no-data-dictionary",
        help="Generate a data dictionary markdown file.",
    ),
    config_path: Path | None = typer.Option(None, "--config", help="Config file path."),
) -> None:
    """Export star-schema dimension + fact tables for Power BI / Tableau.

    Generates CSV (or Parquet) files with proper FK relationships ready
    for direct import into BI tools without transformation.

    \b
    Tables generated:
      Dimensions: dim_archetypes, dim_events, dim_items, dim_dates
      Facts:      fact_prices, fact_forecasts, fact_recommendations
      Optional:   fact_backtest (with --include-backtest)

    \b
    Examples::

        wow-forecaster export-bi-bundle
        wow-forecaster export-bi-bundle --format parquet --include-backtest
        wow-forecaster export-bi-bundle --output-dir reports/bi --realm us
    """
    from wow_forecaster.reporting.bi_export import (
        export_star_schema,
        generate_data_dictionary,
    )

    config = _load_config_or_exit(config_path)
    target_realm = realm or list(config.realms.defaults)[0]

    typer.echo(f"\n  BI Export -- realm={target_realm} format={fmt}")
    typer.echo(f"  Output:   {output_dir}/")

    written = export_star_schema(
        db_path=str(config.database.db_path),
        output_dir=output_dir,
        realm=target_realm,
        include_backtest=include_backtest,
        fmt=fmt,
    )

    for name, path in written.items():
        typer.echo(f"    {name}: {path}")

    if data_dict:
        dd_path = generate_data_dictionary(Path(output_dir) / "DATA_DICTIONARY.md")
        typer.echo(f"    data_dictionary: {dd_path}")

    typer.echo(f"\n[OK] export-bi-bundle complete. {len(written)} table(s) exported.")


@app.command("backfill-rollups")
def backfill_rollups_cmd(
    realm: str | None = typer.Option(
        None, "--realm",
        help="Realm slug (e.g. 'us'). Uses first config default if omitted.",
    ),
    from_date: str | None = typer.Option(
        None, "--from-date",
        help="First date to roll up (YYYY-MM-DD). Default: the oldest normalized row.",
    ),
    to_date: str | None = typer.Option(
        None, "--to-date",
        help="Last date to roll up (YYYY-MM-DD). Default: the newest normalized row.",
    ),
    only_behind: bool = typer.Option(
        False, "--only-behind",
        help="Write only the dates that are behind, and leave level dates alone.",
    ),
    batch_days: int = typer.Option(
        7, "--batch-days",
        help="Number of dates to process per commit batch (at least 1).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Print each date's gap state and write nothing.",
    ),
    db_path: str | None = typer.Option(None, "--db-path", help="Override DB path."),
    config_path: Path | None = typer.Option(None, "--config", help="Config file path."),
) -> None:
    """Roll up normalized observations into the daily rollup tables, by date.

    Each date in the range reads one of four states, from its normalized row
    count against daily_rollup_item:

    \b
      level           the rollup holds every normalized row
      behind          there are normalized rows the rollup does not hold
      would shrink    fewer normalized rows than the rollup holds
      no source rows  no normalized rows are left for the date

    Behind and level dates are written. A date that would shrink or has no
    source rows is never written: once the pruner has taken part of a date,
    a rollup rebuilt from what survives would lower its count. --only-behind
    leaves level dates alone as well. --dry-run prints the table and writes
    nothing.

    \b
    Examples::

        wow-forecaster backfill-rollups --dry-run
        wow-forecaster backfill-rollups --only-behind
        wow-forecaster backfill-rollups --from-date 2026-11-01 --to-date 2026-11-07
    """
    from wow_forecaster.db.connection import get_connection
    from wow_forecaster.db.migrations import run_migrations
    from wow_forecaster.db.rollup import (
        RollupGapState,
        backfill_rollups,
        normalized_date_range,
        rollup_gap,
    )

    # Option errors are plain lines at exit 1, checked before the database
    # opens. Typer's own range and type errors exit 2 in a rich panel whose
    # wrapped text cannot be matched.
    if batch_days < 1:
        typer.echo(
            f"\n[ERROR] --batch-days must be at least 1, got {batch_days}", err=True
        )
        raise typer.Exit(code=1)

    def _parse_date(flag: str, value: str | None) -> date | None:
        if value is None:
            return None
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError as exc:
            typer.echo(f"\n[ERROR] {flag} must be YYYY-MM-DD, got {value!r}", err=True)
            raise typer.Exit(code=1) from exc

    start = _parse_date("--from-date", from_date)
    end = _parse_date("--to-date", to_date)
    if start is not None and end is not None and start > end:
        typer.echo("\n[ERROR] --from-date must not be after --to-date", err=True)
        raise typer.Exit(code=1)

    def _echo_table(rows: list[tuple]) -> None:
        """Print one line per date. Each row is (gap, action or None)."""
        header = f"  {'Date':<10}  {'Normalized':>12}  {'Rollup':>12}  {'State':<14}"
        if any(action for _gap, action in rows):
            header += "  Action"
        typer.echo("\n" + header.rstrip())
        for gap, action in rows:
            line = (
                f"  {gap.obs_date:<10}  {gap.normalized_rows:>12,}"
                f"  {gap.rollup_rows:>12,}  {gap.state.value:<14}"
            )
            typer.echo((f"{line}  {action}" if action else line).rstrip())
        counts = {state: 0 for state in RollupGapState}
        for gap, _action in rows:
            counts[gap.state] += 1
        summary = "   ".join(
            f"{state.value}: {n}" for state, n in counts.items() if n
        )
        typer.echo(f"\n  {summary}")
        typer.echo(f"  Source rows: {sum(gap.normalized_rows for gap, _ in rows):,}")

    config = _load_config_or_exit(config_path)
    target_realm = realm or list(config.realms.defaults)[0]
    target_db = db_path or config.database.db_path

    typer.echo(f"\n  Backfill Rollups -- realm={target_realm}  db={target_db}")

    with get_connection(
        target_db,
        wal_mode=config.database.wal_mode,
        busy_timeout_ms=config.database.busy_timeout_ms,
    ) as conn:
        run_migrations(conn)

        # A range probe runs only for a bound the operator did not give, so a
        # fully bounded call reads nothing but the dates it names.
        if start is None or end is None:
            found = normalized_date_range(conn, target_realm)
            if found is None:
                typer.echo(f"\n  [WARN] No normalized data for realm={target_realm}.")
                return
            start = start or found[0]
            end = end or found[1]
            if start > end:
                typer.echo(
                    f"\n  [WARN] No dates to roll up: {start} is after {end}."
                    f" Normalized rows run from {found[0]} to {found[1]}."
                )
                return

        n_days = (end - start).days + 1
        typer.echo(f"  Date range: {start} -> {end} ({n_days} days)")

        if dry_run:
            _echo_table([(gap, None) for gap in rollup_gap(conn, target_realm, start, end)])
            typer.echo("\n  [DRY RUN] No data written.")
            return

        typer.echo(f"  Batch size:  {batch_days} days per commit")
        typer.echo("\n  Starting backfill...")

        def _progress(done: int, total: int) -> None:
            pct = done / total * 100 if total else 0
            typer.echo(f"    {done}/{total} dates ({pct:.0f}%)")

        result = backfill_rollups(
            conn, target_realm,
            batch_days=batch_days,
            progress_callback=_progress,
            start=start,
            end=end,
            only_behind=only_behind,
        )

    rows = [(gap, "written") for gap in result.written]
    rows += [(gap, "skipped") for gap in result.skipped]
    _echo_table(sorted(rows, key=lambda row: row[0].obs_date))

    typer.echo(
        f"\n[OK] backfill-rollups complete."
        f"  dates written: {len(result.written)}"
        f"  |  skipped: {len(result.skipped)}"
        f"  |  archetype rows: {result.archetype_rows:,}"
        f"  |  item rows: {result.item_rows:,}"
    )


@app.command("salvage-observations")
def salvage_observations_cmd(
    from_db: str | None = typer.Option(
        None,
        "--from-db",
        help="The damaged database file to read. Opened immutable, never written.",
    ),
    until: str | None = typer.Option(
        None,
        "--until",
        help="Last UTC date to salvage, exclusive (YYYY-MM-DD).",
    ),
    since: str | None = typer.Option(
        None,
        "--since",
        help="First UTC date to salvage (YYYY-MM-DD). Defaults to the source's "
             "oldest raw row, and is required when that row cannot be read.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="List what would be copied. Writes nothing and takes no lock.",
    ),
    limit_days: int | None = typer.Option(
        None,
        "--limit-days",
        help="Stop after this many dates that had work.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        help="Path to TOML config file.",
    ),
) -> None:
    """Copy the raw hours only a damaged database file still holds.

    \b
    For each UTC date from --since up to --until, oldest first: copy the hours
    the target is missing, normalize the date as of itself (against the 30
    days before it, never a later day), and write its rollups when they are
    behind. The target is the configured database.

    \b
    The source has damage on record, so rows are checked one at a time and a
    bad row is left out and counted. An hour is copied only when the source's
    own ledger shows a capture in it, and each copied hour is compared with
    the row count that capture recorded.

    \b
    Exit 1 when the run ended on an error ("stopped"), or completed with
    something to review ("finished with"): an hour that came up short, did
    not match its count, is missing, has no capture or could not be read,
    rows left unprocessed, or rows dropped after copy. A dry run exits 1
    when it already lists such an hour. Running the same command again picks
    up where a stop left off.

    \b
    If the source's oldest row cannot be read, pass --since: it is then
    taken as the start, and the report says so.

    \b
    Examples:
        wow-forecaster salvage-observations --from-db old.db --until 2026-11-09 --dry-run
        wow-forecaster salvage-observations --from-db old.db --until 2026-11-09 --limit-days 1
        wow-forecaster salvage-observations --from-db old.db --until 2026-11-09
    """
    from wow_forecaster.pipeline.salvage_stage import (
        OUTCOME_UNVERIFIED,
        REVIEW_OUTCOMES,
        SalvageRefusedError,
        salvage_observations,
    )

    def _fail(message: str) -> None:
        typer.echo(f"\n[ERROR] {message}", err=True)
        raise typer.Exit(code=1)

    def _parse(value: str, option: str) -> date:
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError:
            _fail(f"{option} must be YYYY-MM-DD, got {value!r}")
        raise AssertionError("unreachable")  # _fail always exits

    # Option errors come first and open nothing. They exit 1 with a plain
    # line, not Typer's exit 2 panel, so their text can be read and asserted.
    if not from_db:
        _fail("--from-db is required")
    if not until:
        _fail("--until is required")
    until_date = _parse(until, "--until")
    since_date = _parse(since, "--since") if since else None
    if since_date is not None and since_date >= until_date:
        _fail(f"--since must be before --until, got {since_date} and {until_date}")
    if limit_days is not None and limit_days < 1:
        _fail(f"--limit-days must be at least 1, got {limit_days}")

    config = _load_config_or_exit(config_path)
    _configure_logging(config)

    try:
        result = salvage_observations(
            config,
            from_db=from_db,
            until=until_date,
            since=since_date,
            dry_run=dry_run,
            limit_days=limit_days,
        )
    except SalvageRefusedError as exc:
        _fail(str(exc))

    typer.echo("")
    typer.echo(f"  Source : {result.source}")
    typer.echo(f"  Target : {result.target}")
    typer.echo(f"  Range  : {result.since} -> {result.until} (exclusive)")
    if result.start_note:
        typer.echo(f"  Note   : {result.start_note}")
    typer.echo("")

    def _counted(count: int, noun: str) -> str:
        return f"{count:,} {noun}{'' if count == 1 else 's'}"

    listed = []
    for date_result in result.dates:
        listed += [
            hour
            for hour in date_result.hours
            if hour.outcome in REVIEW_OUTCOMES or hour.outcome == OUTCOME_UNVERIFIED
        ]
        if date_result.thin_rollup is not None:
            # The date had a rollup and no raw rows, and was salvaged anyway.
            held, on_record = date_result.thin_rollup
            against = (
                f"against {on_record:,} on record"
                if on_record
                else "and no hour of the date has a count on record"
            )
            typer.echo(
                f"  {date_result.obs_date}  not skipped: its rollup holds"
                f" {_counted(held, 'row')} {against}"
            )
        if date_result.skipped:
            typer.echo(
                f"  {date_result.obs_date}  skipped, rolled up already"
                f" | rollup rows {date_result.rollup_rows:,}"
                f" | captured {date_result.captured_rows:,}"
            )
        elif result.dry_run:
            would_copy = [h for h in date_result.hours if h.outcome == "would copy"]
            expected = sum(h.reference or 0 for h in would_copy)
            noun = "hour" if len(would_copy) == 1 else "hours"
            typer.echo(
                f"  {date_result.obs_date}  would copy {len(would_copy)} {noun}"
                f" (about {expected:,} rows) | already held {date_result.hours_held}"
            )
        else:
            share = date_result.outlier_share
            states = ", ".join(sorted(set(date_result.gap_states.values()))) or "-"
            dropped = ""
            if date_result.dropped:
                reasons = ", ".join(
                    f"{reason} {count:,}"
                    for reason, count in sorted(date_result.dropped.items())
                )
                dropped = f" | dropped after copy {date_result.rows_dropped:,} ({reasons})"
            typer.echo(
                f"  {date_result.obs_date}"
                f"  hours {date_result.hours_copied}"
                f" | read {date_result.rows_read:,}"
                f" | copied {date_result.rows_copied:,}"
                f" | rejected {date_result.rows_rejected:,}"
                f" | normalized {date_result.rows_normalized:,}"
                f" | outliers {'-' if share is None else format(share, '.1%')}"
                f" | flagged, not rolled up {date_result.fully_flagged_items:,}"
                f" | other realms {date_result.other_realm_rows:,}"
                f"{dropped}"
                f" | {states}"
            )
    if not result.dates:
        typer.echo("  Nothing to salvage in the range.")

    if listed:
        typer.echo("")
        typer.echo("  Hours to read:")
        for hour in listed:
            parts = [f"    {hour.hour} {hour.outcome}"]
            if hour.rows_read or hour.rows_copied:
                parts.append(f"read {hour.rows_read:,}")
                parts.append(f"copied {hour.rows_copied:,}")
            if hour.rejected:
                reasons = ", ".join(
                    f"{reason} {count:,}" for reason, count in sorted(hour.rejected.items())
                )
                parts.append(f"rejected {hour.rows_rejected:,} ({reasons})")
            if hour.reference is not None:
                parts.append(f"count on record {hour.reference:,}")
            if hour.error:
                parts.append(hour.error)
            typer.echo(" | ".join(parts))

    typer.echo("")
    if result.dates_remaining:
        noun = "date remains" if result.dates_remaining == 1 else "dates remain"
        typer.echo(f"  {result.dates_remaining} {noun} in the range (--limit-days).")

    review_count = len(result.review_hours)

    if result.dry_run:
        typer.echo("  [DRY RUN] No data written.")
        if result.stopped is not None:
            _fail(f"salvage-observations stopped: {result.stopped}")
        if review_count:
            # The same hours a real run would list, so the same exit code.
            _fail(
                "salvage-observations dry run found "
                f"{_counted(review_count, 'hour')} to review."
            )
        return

    typer.echo(
        f"  Hours compared   : {result.hours_compared} of {result.hours_read} read"
    )
    if result.unprocessed_remaining is None:
        # A stopped run whose count could not be read either. Not zero.
        typer.echo("  Unprocessed left : not read")
    elif result.unprocessed_remaining:
        first, last = result.unprocessed_span or ("?", "?")
        typer.echo(
            f"  Unprocessed left : {result.unprocessed_remaining:,} rows, {first} to {last}"
        )
    else:
        typer.echo("  Unprocessed left : 0")
    typer.echo("")

    if result.stopped is not None:
        # The one ending that is a failed call for the recovery's crash path.
        _fail(f"salvage-observations stopped: {result.stopped}")

    if result.needs_review:
        reasons = []
        if review_count:
            reasons.append(f"{_counted(review_count, 'hour')} to review")
        if result.unprocessed_remaining:
            reasons.append(f"{result.unprocessed_remaining:,} unprocessed rows left")
        if result.nothing_verified:
            reasons.append("no hour that could be checked against a count")
        if result.rows_dropped:
            reasons.append(f"{_counted(result.rows_dropped, 'row')} dropped after copy")
        _fail(f"salvage-observations finished with {', '.join(reasons)}.")

    typer.echo("[OK] salvage-observations complete.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app()
