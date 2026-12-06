"""Tests for database initialization, legacy migration, and backup/restore."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from database import create_backup, initialize_database, list_backups, restore_backup


def test_fresh_database_initialization(tmp_path: Path) -> None:
    db_path = tmp_path / "fresh.db"
    bkp_dir = tmp_path / "backups"
    db = initialize_database(db_path=db_path, backup_dir=bkp_dir)

    tables = {
        row["name"]
        for row in db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
    }
    expected = {
        "schema_migrations",
        "admins",
        "departments",
        "students",
        "face_embeddings",
        "attendance_sessions",
        "attendance",
        "unknown_face_logs",
        "audit_logs",
        "app_settings",
    }
    assert expected.issubset(tables)

    admin = db.fetchone("SELECT username, role FROM admins WHERE username = 'admin'")
    assert admin is not None
    assert admin["role"] == "super_admin"

    session = db.fetchone("SELECT name FROM attendance_sessions WHERE is_active = 1")
    assert session is not None


def test_legacy_migration_preserves_data_and_creates_backup(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    bkp_dir = tmp_path / "backups"

    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
    conn.execute(
        "CREATE TABLE attendance (rec_id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "student_id INTEGER, name TEXT, date TEXT, time TEXT, mode TEXT)"
    )
    conn.execute("INSERT INTO students (id, name) VALUES (101, 'Aarav Sharma')")
    conn.execute("INSERT INTO students (id, name) VALUES (102, 'Diya Patel')")
    conn.execute(
        "INSERT INTO attendance (student_id, name, date, time, mode) "
        "VALUES (101, 'Aarav Sharma', '2026-10-01', '09:05:00', 'Entry')"
    )
    conn.execute(
        "INSERT INTO attendance (student_id, name, date, time, mode) "
        "VALUES (101, 'Aarav Sharma', '2026-10-01', '16:45:00', 'Exit')"
    )
    conn.commit()
    conn.close()

    db = initialize_database(db_path=db_path, backup_dir=bkp_dir)

    backups = list_backups(bkp_dir)
    assert any(b["filename"].startswith("pre_migration_") for b in backups)

    students = db.fetchall("SELECT student_id, full_name FROM students ORDER BY student_id")
    assert len(students) == 2
    assert students[0]["student_id"] == 101
    assert students[0]["full_name"] == "Aarav Sharma"

    att = db.fetchall("SELECT student_id, mode, status FROM attendance ORDER BY rec_id")
    assert len(att) == 2
    assert {(r["student_id"], r["mode"]) for r in att} == {(101, "Entry"), (101, "Exit")}


def test_backup_and_restore_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "live.db"
    bkp_dir = tmp_path / "backups"
    db = initialize_database(db_path=db_path, backup_dir=bkp_dir)

    db.set_setting("institution_name", "Before Backup College")
    bkp_file = create_backup(db_path=db_path, backup_dir=bkp_dir)
    assert bkp_file.exists()

    db.set_setting("institution_name", "Modified After Backup")
    assert db.get_setting("institution_name") == "Modified After Backup"

    restore_backup(bkp_file, db_path=db_path, backup_dir=bkp_dir)
    assert db.get_setting("institution_name") == "Before Backup College"
    assert any(b["filename"].startswith("pre_restore_") for b in list_backups(bkp_dir))
