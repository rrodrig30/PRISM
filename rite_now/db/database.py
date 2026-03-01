"""
SQLite database manager for RITE-NOW application.

Provides async database operations for study metadata, processing logs,
and export tracking. Uses aiosqlite for non-blocking database access.
"""

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import aiosqlite

from rite_now.core.config import config
from rite_now.core.pipeline import PipelineStage
from rite_now.db.models import Phase, PatientStudy

logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Async SQLite database manager for study metadata and processing logs.

    Manages connections, schema creation, migrations, and CRUD operations
    for the RITE-NOW metadata database. Uses connection pooling via
    context managers for efficient resource usage.

    The database schema follows SDD Section 5.3:
    - studies: Patient study metadata and pipeline stage
    - series: DICOM series metadata for each phase
    - processing_log: Detailed log of all processing operations
    - exports: Record of all exported files

    All database operations are async to avoid blocking the main event loop.
    """

    # Schema version for migration tracking
    SCHEMA_VERSION = 1

    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize database manager.

        Args:
            db_path: Path to SQLite database file. If None, uses config.get_database_path().
        """
        self.db_path = db_path or config.get_database_path()
        self._initialized = False

    @asynccontextmanager
    async def get_connection(self) -> AsyncIterator[aiosqlite.Connection]:
        """
        Context manager for database connections.

        Ensures proper connection lifecycle management and enables
        foreign key constraints.

        Yields:
            aiosqlite.Connection instance.
        """
        async with aiosqlite.connect(self.db_path) as conn:
            # Enable foreign key constraints
            await conn.execute("PRAGMA foreign_keys = ON")
            # Use WAL mode for better concurrent access
            await conn.execute("PRAGMA journal_mode = WAL")
            # Row factory for dict-like access
            conn.row_factory = aiosqlite.Row
            yield conn

    async def init_db(self) -> None:
        """
        Initialize the database schema.

        Creates all required tables if they don't exist. This is idempotent
        and safe to call multiple times. Also handles schema migrations.
        """
        if self._initialized:
            return

        logger.info(f"Initializing database at {self.db_path}")

        async with self.get_connection() as conn:
            # Create schema version table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT DEFAULT (datetime('now'))
                )
            """)

            # Check current version
            cursor = await conn.execute("SELECT MAX(version) FROM schema_version")
            row = await cursor.fetchone()
            current_version = row[0] if row[0] is not None else 0

            if current_version < self.SCHEMA_VERSION:
                await self._create_schema(conn)
                await conn.execute(
                    "INSERT INTO schema_version (version) VALUES (?)",
                    (self.SCHEMA_VERSION,)
                )
                logger.info(f"Database schema upgraded to version {self.SCHEMA_VERSION}")

            await conn.commit()

        self._initialized = True
        logger.info("Database initialization complete")

    async def _create_schema(self, conn: aiosqlite.Connection) -> None:
        """
        Create the complete database schema.

        Args:
            conn: Active database connection.
        """
        # Studies table
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS studies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                study_uid TEXT UNIQUE NOT NULL,
                patient_id TEXT NOT NULL,
                patient_name TEXT,
                study_date TEXT,
                study_description TEXT,
                pipeline_stage TEXT DEFAULT 'empty',
                data_path TEXT NOT NULL,
                created_at TEXT DEFAULT (datetime('now')),
                updated_at TEXT DEFAULT (datetime('now'))
            )
        """)

        # Index for fast lookups
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_studies_study_uid
            ON studies(study_uid)
        """)

        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_studies_patient_id
            ON studies(patient_id)
        """)

        # Series table
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS series (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                study_id INTEGER REFERENCES studies(id) ON DELETE CASCADE,
                series_uid TEXT UNIQUE NOT NULL,
                phase TEXT NOT NULL,
                phase_confidence REAL,
                slice_count INTEGER,
                spacing_z REAL,
                spacing_y REAL,
                spacing_x REAL,
                description TEXT,
                file_count INTEGER
            )
        """)

        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_series_study_id
            ON series(study_id)
        """)

        # Processing log table
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS processing_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                study_id INTEGER REFERENCES studies(id) ON DELETE CASCADE,
                operation TEXT NOT NULL,
                stage TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                duration_seconds REAL,
                success INTEGER,
                error_message TEXT,
                parameters TEXT
            )
        """)

        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_processing_log_study_id
            ON processing_log(study_id)
        """)

        # Exports table
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS exports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                study_id INTEGER REFERENCES studies(id) ON DELETE CASCADE,
                export_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                description TEXT,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_exports_study_id
            ON exports(study_id)
        """)

    async def save_study(self, study: PatientStudy) -> int:
        """
        Save or update a patient study in the database.

        If a study with the same study_uid exists, it will be updated.
        Otherwise, a new record is created.

        Args:
            study: PatientStudy instance to save.

        Returns:
            Database ID of the saved study.
        """
        await self.init_db()

        async with self.get_connection() as conn:
            # Check if study exists
            cursor = await conn.execute(
                "SELECT id FROM studies WHERE study_uid = ?",
                (study.study_uid,)
            )
            existing = await cursor.fetchone()

            study_date_str = study.study_date.isoformat() if isinstance(study.study_date, datetime) else str(study.study_date)
            data_path = str(config.DATA_DIR / "studies" / study.study_uid)

            if existing:
                # Update existing study
                study_id = existing[0]
                await conn.execute("""
                    UPDATE studies
                    SET patient_id = ?, patient_name = ?, study_date = ?,
                        study_description = ?, pipeline_stage = ?,
                        updated_at = datetime('now')
                    WHERE id = ?
                """, (
                    study.patient_id,
                    study.patient_name,
                    study_date_str,
                    study.study_description,
                    study.current_stage.name.lower(),
                    study_id
                ))
            else:
                # Insert new study
                cursor = await conn.execute("""
                    INSERT INTO studies (
                        study_uid, patient_id, patient_name, study_date,
                        study_description, pipeline_stage, data_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    study.study_uid,
                    study.patient_id,
                    study.patient_name,
                    study_date_str,
                    study.study_description,
                    study.current_stage.name.lower(),
                    data_path
                ))
                study_id = cursor.lastrowid

            # Save series information
            for phase, series_info in study.phases.items():
                await self._save_series(conn, study_id, phase, series_info)

            await conn.commit()

        logger.info(f"Saved study {study.study_uid} with ID {study_id}")
        return study_id

    async def _save_series(
        self,
        conn: aiosqlite.Connection,
        study_id: int,
        phase: Phase,
        series_info: Any
    ) -> None:
        """
        Save or update series information.

        Args:
            conn: Active database connection.
            study_id: Database ID of the parent study.
            phase: Phase enum for this series.
            series_info: DICOMSeriesInfo instance.
        """
        # Check if series exists
        cursor = await conn.execute(
            "SELECT id FROM series WHERE series_uid = ?",
            (series_info.series_uid,)
        )
        existing = await cursor.fetchone()

        if existing:
            # Update existing series
            await conn.execute("""
                UPDATE series
                SET phase = ?, phase_confidence = ?, slice_count = ?,
                    spacing_z = ?, spacing_y = ?, spacing_x = ?,
                    description = ?, file_count = ?
                WHERE id = ?
            """, (
                phase.value,
                series_info.phase_confidence,
                series_info.slice_count,
                series_info.spacing[0],
                series_info.spacing[1],
                series_info.spacing[2],
                series_info.description,
                len(series_info.file_paths),
                existing[0]
            ))
        else:
            # Insert new series
            await conn.execute("""
                INSERT INTO series (
                    study_id, series_uid, phase, phase_confidence,
                    slice_count, spacing_z, spacing_y, spacing_x,
                    description, file_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                study_id,
                series_info.series_uid,
                phase.value,
                series_info.phase_confidence,
                series_info.slice_count,
                series_info.spacing[0],
                series_info.spacing[1],
                series_info.spacing[2],
                series_info.description,
                len(series_info.file_paths)
            ))

    async def get_study(self, study_uid: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve study metadata by study UID.

        Args:
            study_uid: Unique study identifier.

        Returns:
            Dictionary containing study metadata, or None if not found.
        """
        await self.init_db()

        async with self.get_connection() as conn:
            cursor = await conn.execute(
                "SELECT * FROM studies WHERE study_uid = ?",
                (study_uid,)
            )
            row = await cursor.fetchone()

            if row is None:
                return None

            study_dict = dict(row)

            # Fetch associated series
            cursor = await conn.execute(
                "SELECT * FROM series WHERE study_id = ?",
                (study_dict["id"],)
            )
            series_rows = await cursor.fetchall()
            study_dict["series"] = [dict(row) for row in series_rows]

            return study_dict

    async def update_study_stage(self, study_uid: str, stage: PipelineStage) -> bool:
        """
        Update the pipeline stage for a study.

        Args:
            study_uid: Unique study identifier.
            stage: New pipeline stage.

        Returns:
            True if update succeeded, False if study not found.
        """
        await self.init_db()

        async with self.get_connection() as conn:
            cursor = await conn.execute("""
                UPDATE studies
                SET pipeline_stage = ?, updated_at = datetime('now')
                WHERE study_uid = ?
            """, (stage.name.lower(), study_uid))

            await conn.commit()

            return cursor.rowcount > 0

    async def log_processing(
        self,
        study_uid: str,
        operation: str,
        stage: PipelineStage,
        started_at: datetime,
        completed_at: datetime,
        success: bool,
        error_message: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Add an entry to the processing log.

        Args:
            study_uid: Unique study identifier.
            operation: Name of the operation performed.
            stage: Pipeline stage for this operation.
            started_at: When the operation started.
            completed_at: When the operation completed.
            success: Whether the operation succeeded.
            error_message: Error message if operation failed.
            parameters: Operation parameters as a dictionary.

        Returns:
            Database ID of the log entry.
        """
        await self.init_db()

        async with self.get_connection() as conn:
            # Get study ID
            cursor = await conn.execute(
                "SELECT id FROM studies WHERE study_uid = ?",
                (study_uid,)
            )
            row = await cursor.fetchone()
            if row is None:
                raise ValueError(f"Study not found: {study_uid}")

            study_id = row[0]

            # Calculate duration
            duration_seconds = (completed_at - started_at).total_seconds()

            # Serialize parameters as JSON
            parameters_json = json.dumps(parameters) if parameters else None

            # Insert log entry
            cursor = await conn.execute("""
                INSERT INTO processing_log (
                    study_id, operation, stage, started_at, completed_at,
                    duration_seconds, success, error_message, parameters
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                study_id,
                operation,
                stage.name.lower(),
                started_at.isoformat(),
                completed_at.isoformat(),
                duration_seconds,
                1 if success else 0,
                error_message,
                parameters_json
            ))

            await conn.commit()

            log_id = cursor.lastrowid
            logger.debug(f"Logged processing event {operation} for study {study_uid}")
            return log_id

    async def save_export(
        self,
        study_uid: str,
        export_type: str,
        file_path: Path,
        description: Optional[str] = None
    ) -> int:
        """
        Record an export operation.

        Args:
            study_uid: Unique study identifier.
            export_type: Type of export ('nifti', 'vtk', 'stl', 'png', etc.).
            file_path: Path to the exported file.
            description: Optional description of the export.

        Returns:
            Database ID of the export record.
        """
        await self.init_db()

        async with self.get_connection() as conn:
            # Get study ID
            cursor = await conn.execute(
                "SELECT id FROM studies WHERE study_uid = ?",
                (study_uid,)
            )
            row = await cursor.fetchone()
            if row is None:
                raise ValueError(f"Study not found: {study_uid}")

            study_id = row[0]

            # Insert export record
            cursor = await conn.execute("""
                INSERT INTO exports (
                    study_id, export_type, file_path, description
                ) VALUES (?, ?, ?, ?)
            """, (
                study_id,
                export_type,
                str(file_path),
                description
            ))

            await conn.commit()

            export_id = cursor.lastrowid
            logger.info(f"Recorded export {export_type} for study {study_uid}: {file_path}")
            return export_id

    async def get_recent_studies(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get most recently updated studies.

        Args:
            limit: Maximum number of studies to return.

        Returns:
            List of study metadata dictionaries, ordered by updated_at descending.
        """
        await self.init_db()

        async with self.get_connection() as conn:
            cursor = await conn.execute("""
                SELECT * FROM studies
                ORDER BY updated_at DESC
                LIMIT ?
            """, (limit,))

            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    async def get_processing_history(
        self,
        study_uid: str,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get processing history for a study.

        Args:
            study_uid: Unique study identifier.
            limit: Maximum number of log entries to return (None for all).

        Returns:
            List of processing log entries, ordered by started_at descending.
        """
        await self.init_db()

        async with self.get_connection() as conn:
            # Get study ID
            cursor = await conn.execute(
                "SELECT id FROM studies WHERE study_uid = ?",
                (study_uid,)
            )
            row = await cursor.fetchone()
            if row is None:
                return []

            study_id = row[0]

            # Fetch processing logs
            if limit is not None:
                cursor = await conn.execute("""
                    SELECT * FROM processing_log
                    WHERE study_id = ?
                    ORDER BY started_at DESC
                    LIMIT ?
                """, (study_id, limit))
            else:
                cursor = await conn.execute("""
                    SELECT * FROM processing_log
                    WHERE study_id = ?
                    ORDER BY started_at DESC
                """, (study_id,))

            rows = await cursor.fetchall()
            logs = [dict(row) for row in rows]

            # Deserialize parameters JSON
            for log in logs:
                if log.get("parameters"):
                    log["parameters"] = json.loads(log["parameters"])

            return logs

    async def get_study_exports(self, study_uid: str) -> List[Dict[str, Any]]:
        """
        Get all exports for a study.

        Args:
            study_uid: Unique study identifier.

        Returns:
            List of export records.
        """
        await self.init_db()

        async with self.get_connection() as conn:
            # Get study ID
            cursor = await conn.execute(
                "SELECT id FROM studies WHERE study_uid = ?",
                (study_uid,)
            )
            row = await cursor.fetchone()
            if row is None:
                return []

            study_id = row[0]

            # Fetch exports
            cursor = await conn.execute("""
                SELECT * FROM exports
                WHERE study_id = ?
                ORDER BY created_at DESC
            """, (study_id,))

            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    async def delete_study(self, study_uid: str) -> bool:
        """
        Delete a study and all associated records.

        This cascades to series, processing_log, and exports tables
        due to foreign key constraints.

        Args:
            study_uid: Unique study identifier.

        Returns:
            True if study was deleted, False if not found.
        """
        await self.init_db()

        async with self.get_connection() as conn:
            cursor = await conn.execute(
                "DELETE FROM studies WHERE study_uid = ?",
                (study_uid,)
            )
            await conn.commit()

            deleted = cursor.rowcount > 0
            if deleted:
                logger.info(f"Deleted study {study_uid} from database")
            return deleted

    async def close(self) -> None:
        """
        Close database manager and clean up resources.

        This is a no-op for the current implementation since we use
        context managers for connection lifecycle, but is provided
        for API consistency and future connection pooling.
        """
        self._initialized = False
        logger.debug("Database manager closed")
