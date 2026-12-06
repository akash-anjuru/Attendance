"""Relational schema creation, legacy migration, and default seeding."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from argon2 import PasswordHasher

import config
from database.backup import create_backup
from database.database import DatabaseManager

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS admins (
    admin_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('super_admin', 'admin', 'operator', 'viewer')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS departments (
    dept_id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT UNIQUE NOT NULL,
    name TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS students (
    student_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    department_id INTEGER REFERENCES departments(dept_id) ON DELETE SET NULL,
    academic_year TEXT NOT NULL DEFAULT '',
    section TEXT NOT NULL DEFAULT '',
    email TEXT NOT NULL DEFAULT '',
    contact_number TEXT NOT NULL DEFAULT '',
    enrollment_date TEXT NOT NULL,
    profile_photo_path TEXT NOT NULL DEFAULT '',
    biometric_consent INTEGER NOT NULL DEFAULT 0,
    consent_timestamp TEXT,
    face_enrolled INTEGER NOT NULL DEFAULT 0,
    sample_count INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    embedding BLOB,
    sample_path TEXT NOT NULL,
    quality_score REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attendance_sessions (
    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    start_time TEXT NOT NULL,
    late_cutoff_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    require_entry_before_exit INTEGER NOT NULL DEFAULT 1,
    is_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS attendance (
    rec_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    session_id INTEGER REFERENCES attendance_sessions(session_id) ON DELETE SET NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('Entry', 'Exit', 'Manual', 'Leave')),
    status TEXT NOT NULL CHECK(status IN ('Present', 'Late', 'Absent', 'Leave')),
    confidence REAL,
    recognition_model TEXT NOT NULL DEFAULT 'sface',
    liveness_verified INTEGER NOT NULL DEFAULT 0,
    is_manual_override INTEGER NOT NULL DEFAULT 0,
    override_reason TEXT NOT NULL DEFAULT '',
    recorded_by INTEGER REFERENCES admins(admin_id) ON DELETE SET NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS unknown_face_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    detected_at TEXT NOT NULL,
    date TEXT NOT NULL,
    camera_index INTEGER NOT NULL DEFAULT 0,
    best_score REAL,
    model_name TEXT NOT NULL DEFAULT '',
    snapshot_path TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT 'Unrecognized person detected'
);

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    admin_id INTEGER REFERENCES admins(admin_id) ON DELETE SET NULL,
    username TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL DEFAULT '',
    details TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_students_name ON students(full_name);
CREATE INDEX IF NOT EXISTS idx_students_dept ON students(department_id);
CREATE INDEX IF NOT EXISTS idx_embeddings_student ON face_embeddings(student_id, model_name);
CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date);
CREATE INDEX IF NOT EXISTS idx_attendance_student_date ON attendance(student_id, date);
CREATE UNIQUE INDEX IF NOT EXISTS idx_attendance_unique_daily
    ON attendance(student_id, date, mode, IFNULL(session_id, 0));
CREATE INDEX IF NOT EXISTS idx_unknown_date ON unknown_face_logs(date);
CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_logs(timestamp);
"""


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _get_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {r[1] for r in rows}


def _is_legacy_schema(conn: sqlite3.Connection) -> bool:
    """Detect the original Tkinter schema: students(id, name) without schema_migrations."""
    if _table_exists(conn, "schema_migrations"):
        return False
    if _table_exists(conn, "students"):
        cols = _get_columns(conn, "students")
        if "id" in cols and "student_id" not in cols:
            return True
    return False


def _migrate_legacy_database(db_path: Path, backup_dir: Path) -> None:
    """Back up legacy attendance.db and migrate all students and attendance rows."""
    create_backup(db_path=db_path, backup_dir=backup_dir, prefix="pre_migration")

    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        legacy_students = []
        legacy_attendance = []

        if _table_exists(conn, "students"):
            legacy_students = [
                dict(r) for r in conn.execute("SELECT id, name FROM students").fetchall()
            ]
        if _table_exists(conn, "attendance"):
            legacy_attendance = [
                dict(r)
                for r in conn.execute(
                    "SELECT rec_id, student_id, name, date, time, mode FROM attendance ORDER BY rec_id ASC"
                ).fetchall()
            ]

        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("DROP TABLE IF EXISTS attendance;")
        conn.execute("DROP TABLE IF EXISTS students;")
        conn.executescript(SCHEMA_SQL)
        conn.execute("PRAGMA foreign_keys = ON;")

        now = datetime.now().isoformat(timespec="seconds")
        today = datetime.now().strftime("%Y-%m-%d")

        conn.execute(
            "INSERT OR IGNORE INTO departments (code, name, created_at) VALUES (?, ?, ?)",
            ("GEN", "General", now),
        )
        dept_row = conn.execute("SELECT dept_id FROM departments WHERE code = 'GEN'").fetchone()
        default_dept_id = dept_row["dept_id"]

        known_ids: set[int] = set()
        for stu in legacy_students:
            sid = int(stu["id"])
            known_ids.add(sid)
            sample_dir = config.DATASET_DIR / str(sid)
            sample_count = (
                len([p for p in sample_dir.iterdir() if p.is_file()])
                if sample_dir.exists()
                else 0
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO students (
                    student_id, full_name, department_id, enrollment_date,
                    biometric_consent, face_enrolled, sample_count, is_active, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    sid,
                    stu["name"],
                    default_dept_id,
                    today,
                    1 if sample_count > 0 else 0,
                    1 if sample_count > 0 else 0,
                    sample_count,
                    now,
                ),
            )

        # Ensure orphaned legacy attendance rows still preserve student records
        for rec in legacy_attendance:
            sid = int(rec["student_id"])
            if sid not in known_ids:
                known_ids.add(sid)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO students (
                        student_id, full_name, department_id, enrollment_date,
                        biometric_consent, face_enrolled, sample_count, is_active, updated_at
                    ) VALUES (?, ?, ?, ?, 0, 0, 0, 1, ?)
                    """,
                    (sid, rec.get("name") or f"Student {sid}", default_dept_id, rec["date"], now),
                )

            mode = rec.get("mode") if rec.get("mode") in ("Entry", "Exit", "Manual", "Leave") else "Entry"
            conn.execute(
                """
                INSERT OR IGNORE INTO attendance (
                    student_id, session_id, date, time, mode, status,
                    recognition_model, liveness_verified, is_manual_override, created_at
                ) VALUES (?, NULL, ?, ?, ?, 'Present', 'lbph_legacy', 0, 0, ?)
                """,
                (sid, rec["date"], rec["time"], mode, now),
            )

        conn.execute(
            """
            INSERT INTO audit_logs (timestamp, admin_id, username, action, target_type, target_id, details)
            VALUES (?, NULL, 'system', 'LEGACY_MIGRATION', 'database', 'v1', ?)
            """,
            (
                now,
                f"Migrated {len(legacy_students)} students and {len(legacy_attendance)} attendance records.",
            ),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _seed_defaults(db: DatabaseManager) -> None:
    """Seed initial departments, default session, settings, and default admin if empty."""
    now = datetime.now().isoformat(timespec="seconds")

    with db.transaction() as conn:
        # Default departments
        default_depts = [
            ("IT", "Information Technology"),
            ("CS", "Computer Science"),
            ("ECE", "Electronics & Communication"),
            ("GEN", "General"),
        ]
        for code, name in default_depts:
            conn.execute(
                "INSERT OR IGNORE INTO departments (code, name, created_at) VALUES (?, ?, ?)",
                (code, name, now),
            )

        # Default attendance session
        session_count = conn.execute("SELECT COUNT(*) FROM attendance_sessions").fetchone()[0]
        if session_count == 0:
            conn.execute(
                """
                INSERT INTO attendance_sessions (
                    name, start_time, late_cutoff_time, end_time, require_entry_before_exit, is_active
                ) VALUES ('Morning Session', '09:00:00', '09:15:00', '17:00:00', 1, 1)
                """
            )

        # Default application settings
        defaults = {
            "institution_name": config.DEFAULT_INSTITUTION_NAME,
            "recognition_backend": "sface",
            "sface_cosine_threshold": str(config.SFACE_COSINE_THRESHOLD),
            "lbph_confidence_threshold": str(config.LBPH_CONFIDENCE_THRESHOLD),
            "liveness_enabled": "1",
            "save_unknown_snapshots": "0",
            "low_attendance_threshold": str(config.DEFAULT_LOW_ATTENDANCE_PCT),
            "camera_index": str(config.CAMERA_INDEX),
            "samples_needed": str(config.SAMPLES_NEEDED),
        }
        for key, val in defaults.items():
            conn.execute(
                "INSERT OR IGNORE INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
                (key, val, now),
            )

        # Seed default super_admin if no admins exist
        admin_count = conn.execute("SELECT COUNT(*) FROM admins").fetchone()[0]
        if admin_count == 0:
            ph = PasswordHasher()
            default_hash = ph.hash("Admin@123")
            conn.execute(
                """
                INSERT INTO admins (username, full_name, password_hash, role, is_active, created_at)
                VALUES ('admin', 'System Administrator', ?, 'super_admin', 1, ?)
                """,
                (default_hash, now),
            )

        conn.execute(
            """
            INSERT OR IGNORE INTO schema_migrations (version, applied_at, description)
            VALUES (?, ?, ?)
            """,
            (SCHEMA_VERSION, now, "Initial relational schema for Smart Attendance System"),
        )


def initialize_database(
    db_path: Path | str | None = None,
    backup_dir: Path | str | None = None,
) -> DatabaseManager:
    """Initialize or migrate the SQLite database safely and return DatabaseManager."""
    config.ensure_directories()
    target_db = Path(db_path) if db_path is not None else config.DB_PATH
    target_backups = Path(backup_dir) if backup_dir is not None else config.BACKUPS_DIR

    if target_db.exists():
        conn = sqlite3.connect(str(target_db), timeout=30.0)
        try:
            is_legacy = _is_legacy_schema(conn)
        finally:
            conn.close()
        if is_legacy:
            _migrate_legacy_database(target_db, target_backups)

    db = DatabaseManager(db_path=target_db)
    with db.transaction() as conn:
        conn.executescript(SCHEMA_SQL)

    _seed_defaults(db)
    return db
