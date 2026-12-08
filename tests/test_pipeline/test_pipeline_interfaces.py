"""Tests for pipeline stage abstract base and stub implementations."""

from __future__ import annotations

import pytest

from wow_forecaster.pipeline.base import PipelineStage
from wow_forecaster.pipeline.feature_build import FeatureBuildStage
from wow_forecaster.pipeline.forecast import ForecastStage
from wow_forecaster.pipeline.ingest import IngestStage
from wow_forecaster.pipeline.normalize import NormalizeStage
from wow_forecaster.pipeline.recommend import RecommendStage
from wow_forecaster.pipeline.train import TrainStage


class TestPipelineStageABC:
    def test_cannot_instantiate_base_directly(self):
        """PipelineStage is abstract and cannot be instantiated without _execute."""
        with pytest.raises(TypeError):
            PipelineStage(config=None)  # type: ignore

    def test_concrete_subclass_without_execute_raises(self):
        """A subclass that doesn't implement _execute should raise TypeError on construction."""
        class IncompleteStage(PipelineStage):
            stage_name = "ingest"
            # Missing _execute

        with pytest.raises(TypeError):
            IncompleteStage(config=None)  # type: ignore


class TestPersistRun:
    """``_persist_run`` hands a run its id only once the row is committed.

    A stage that writes its run row early reads the id to decide whether the
    row is there (ingest, the drain, the salvage).  An id taken from the
    insert, ahead of the commit, says nothing about the row.
    """

    @pytest.fixture
    def stage(self, tmp_path):
        import sqlite3

        from wow_forecaster.config import AppConfig, DatabaseConfig
        from wow_forecaster.db.schema import apply_schema

        db_file = str(tmp_path / "runs.db")
        conn = sqlite3.connect(db_file)
        try:
            apply_schema(conn)
            conn.commit()
        finally:
            conn.close()
        config = AppConfig(database=DatabaseConfig(db_path=db_file))
        return NormalizeStage(config=config, db_path=db_file)

    @staticmethod
    def _run():
        from uuid import uuid4

        from wow_forecaster.models.meta import RunMetadata
        from wow_forecaster.utils.time_utils import utcnow

        return RunMetadata(
            run_slug=str(uuid4()),
            pipeline_stage="normalize",
            config_snapshot={},
            started_at=utcnow(),
        )

    @staticmethod
    def _rows(stage) -> list[tuple]:
        import sqlite3

        conn = sqlite3.connect(stage.db_path)
        try:
            return conn.execute(
                "SELECT run_id, status FROM run_metadata ORDER BY run_id;"
            ).fetchall()
        finally:
            conn.close()

    def test_a_run_row_whose_commit_fails_leaves_the_run_without_an_id(
        self, stage, monkeypatch
    ):
        import sqlite3
        from contextlib import contextmanager

        from wow_forecaster.db import connection

        real_connection = connection.get_connection

        @contextmanager
        def commit_fails(*args, **kwargs):
            with real_connection(*args, **kwargs) as conn:
                yield conn
                raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(connection, "get_connection", commit_fails)
        run = self._run()
        stage._persist_run(run)

        assert run.run_id is None
        assert self._rows(stage) == []

    def test_a_committed_run_row_gives_the_run_its_id(self, stage):
        # Green before the fix as well.
        run = self._run()
        stage._persist_run(run)

        assert self._rows(stage) == [(run.run_id, "started")]
        assert run.run_id is not None

    def test_a_second_write_updates_the_same_row(self, stage):
        # Green before the fix as well.
        run = self._run()
        stage._persist_run(run)
        first_id = run.run_id
        run.status = "success"
        stage._persist_run(run)

        assert self._rows(stage) == [(first_id, "success")]
        assert run.run_id == first_id


class TestAllStubsHaveCorrectStageName:
    def test_ingest_stage_name(self):
        assert IngestStage.stage_name == "ingest"

    def test_normalize_stage_name(self):
        assert NormalizeStage.stage_name == "normalize"

    def test_feature_build_stage_name(self):
        assert FeatureBuildStage.stage_name == "feature_build"

    def test_train_stage_name(self):
        assert TrainStage.stage_name == "train"

    def test_forecast_stage_name(self):
        assert ForecastStage.stage_name == "forecast"

    def test_recommend_stage_name(self):
        assert RecommendStage.stage_name == "recommend"


class TestImplementedStages:
    """IngestStage and NormalizeStage are implemented skeletons (no longer stubs)."""

    @pytest.fixture
    def minimal_config(self):
        from wow_forecaster.config import AppConfig
        return AppConfig()

    def test_ingest_runs_with_in_memory_db(self, minimal_config, tmp_path):
        """IngestStage should run without error in fixture mode and return 0 rows.

        The items table is empty so all observations are skipped (FK guard).
        Snapshots and ingestion_snapshots rows are still written.
        """
        import sqlite3

        from wow_forecaster.config import AppConfig, DatabaseConfig, DataConfig
        from wow_forecaster.db.schema import apply_schema

        db_file = str(tmp_path / "test.db")
        conn = sqlite3.connect(db_file)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        apply_schema(conn)
        conn.close()

        config = AppConfig(
            database=DatabaseConfig(db_path=db_file),
            data=DataConfig(raw_dir=str(tmp_path / "raw")),
        )
        stage = IngestStage(config=config, db_path=db_file)

        from wow_forecaster.models.meta import RunMetadata
        from wow_forecaster.utils.time_utils import utcnow
        run = RunMetadata(
            run_slug="test-ingest-slug",
            pipeline_stage="ingest",
            config_snapshot={},
            started_at=utcnow(),
        )
        # Empty items table -> all observations skipped -> 0 inserted
        result = stage._execute(run=run, realm_slugs=["area-52"])
        assert result == 0

    def test_ingest_inserts_raw_observations_when_items_exist(
        self, minimal_config, tmp_path, monkeypatch
    ):
        """IngestStage inserts 3 raw observations when fixture item IDs are registered.

        The Blizzard API fixture client returns item IDs 191528, 204783, 206448.
        With those items seeded in the DB, all 3 records should be inserted and returned.
        """
        import sqlite3

        from wow_forecaster.config import AppConfig, DatabaseConfig, DataConfig
        from wow_forecaster.db.schema import apply_schema

        # ── Build and seed the DB ──────────────────────────────────────────────
        fixture_item_ids = [191528, 204783, 206448]

        db_file = str(tmp_path / "test.db")
        conn = sqlite3.connect(db_file)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        apply_schema(conn)

        # Insert a minimal category row
        conn.execute(
            """
            INSERT INTO item_categories (slug, display_name, archetype_tag, expansion_slug)
            VALUES ('test.fixture', 'Fixture Category', 'consumable_stat', 'tww');
            """
        )
        category_id = conn.execute("SELECT last_insert_rowid() AS id;").fetchone()["id"]

        # Insert the three fixture items
        for item_id in fixture_item_ids:
            conn.execute(
                """
                INSERT INTO items (item_id, name, category_id, expansion_slug, quality,
                                   is_crafted, is_boe)
                VALUES (?, ?, ?, 'tww', 'common', 0, 0);
                """,
                (item_id, f"Fixture Item {item_id}", category_id),
            )
        conn.commit()
        conn.close()

        # ── Run ingest ─────────────────────────────────────────────────────────
        # Ensure Blizzard credentials are absent so fixture mode is used
        # regardless of whether a prior test loaded them via load_dotenv().
        monkeypatch.delenv("BLIZZARD_CLIENT_ID", raising=False)
        monkeypatch.delenv("BLIZZARD_CLIENT_SECRET", raising=False)

        config = AppConfig(
            database=DatabaseConfig(db_path=db_file),
            data=DataConfig(raw_dir=str(tmp_path / "raw")),
        )
        stage = IngestStage(config=config, db_path=db_file)

        from wow_forecaster.models.meta import RunMetadata
        from wow_forecaster.utils.time_utils import utcnow
        run = RunMetadata(
            run_slug="test-ingest-items-slug",
            pipeline_stage="ingest",
            config_snapshot={},
            started_at=utcnow(),
        )
        result = stage._execute(run=run, realm_slugs=["area-52"])

        # 3 Blizzard fixture records
        assert result == 3

        # Verify the DB row count matches the return value
        verify_conn = sqlite3.connect(db_file)
        verify_conn.row_factory = sqlite3.Row
        row = verify_conn.execute(
            "SELECT COUNT(*) AS n FROM market_observations_raw;"
        ).fetchone()
        assert row["n"] == 3

        # Verify only blizzard_api source appears
        source_rows = verify_conn.execute(
            "SELECT DISTINCT source FROM market_observations_raw ORDER BY source;"
        ).fetchall()
        sources = {r["source"] for r in source_rows}
        assert sources == {"blizzard_api"}

        verify_conn.close()

    def test_normalize_returns_zero_for_empty_table(self, minimal_config, tmp_path):
        """NormalizeStage returns 0 when no unprocessed raw observations exist."""
        import sqlite3

        from wow_forecaster.config import AppConfig, DatabaseConfig
        from wow_forecaster.db.schema import apply_schema

        db_file = str(tmp_path / "test.db")
        conn = sqlite3.connect(db_file)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        apply_schema(conn)
        conn.close()

        config = AppConfig(database=DatabaseConfig(db_path=db_file))
        stage = NormalizeStage(config=config, db_path=db_file)

        from wow_forecaster.models.meta import RunMetadata
        from wow_forecaster.utils.time_utils import utcnow
        run = RunMetadata(
            run_slug="test-norm-slug",
            pipeline_stage="normalize",
            config_snapshot={},
            started_at=utcnow(),
        )
        result = stage._execute(run=run)
        assert result == 0

    def test_all_stage_names_are_valid_pipeline_stages(self, minimal_config):
        """All stage names must match VALID_PIPELINE_STAGES in RunMetadata."""
        from wow_forecaster.models.meta import VALID_PIPELINE_STAGES
        stages = [
            IngestStage, NormalizeStage, FeatureBuildStage,
            TrainStage, ForecastStage, RecommendStage,
        ]
        for stage_cls in stages:
            assert stage_cls.stage_name in VALID_PIPELINE_STAGES, (
                f"{stage_cls.__name__}.stage_name = '{stage_cls.stage_name}' "
                f"not in VALID_PIPELINE_STAGES = {VALID_PIPELINE_STAGES}"
            )

    def test_the_stages_outside_the_daily_chain_are_valid_too(self):
        """The drain and the salvage write run rows through the same validator."""
        import importlib

        from wow_forecaster.models.meta import VALID_PIPELINE_STAGES
        from wow_forecaster.pipeline.sync_stage import SyncSnapshotsStage

        salvage = importlib.import_module("wow_forecaster.pipeline.salvage_stage")
        for stage_cls in (SyncSnapshotsStage, salvage.SalvageObservationsStage):
            assert stage_cls.stage_name in VALID_PIPELINE_STAGES, (
                f"{stage_cls.__name__}.stage_name = '{stage_cls.stage_name}' "
                f"not in VALID_PIPELINE_STAGES = {VALID_PIPELINE_STAGES}"
            )
