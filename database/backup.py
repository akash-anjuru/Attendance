"""Database backup and restore utilities using SQLite online backup API."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import config


def create_backup(
    db_path: Path | str | None = None,
    backup_dir: Path | str | None = None,
    prefix: str = "attendance_backup",
    max_keep: int = config.MAX_BACKUP_RETENTION,
) -> Path:
    """Create a transactionally consistent SQLite backup and prune old files."""
    src_path = Path(db_path) if db_path is not None else config.DB_PATH
    dst_dir = Path(backup_dir) if backup_dir is not None else config.BACKUPS_DIR
    dst_dir.mkdir(parents=True, exist_ok=True)

    if not src_path.exists():
        raise FileNotFoundError(f"Database file not found: {src_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = dst_dir / f"{prefix}_{timestamp}.db"

    src_conn = sqlite3.connect(str(src_path), timeout=30.0)
    dst_conn = sqlite3.connect(str(backup_path), timeout=30.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    if max_keep > 0:
        existing = sorted(dst_dir.glob(f"{prefix}_*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old_file in existing[max_keep:]:
            try:
                old_file.unlink()
            except OSError:
                pass

    return backup_path


def list_backups(backup_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """List available backup files sorted newest first."""
    dst_dir = Path(backup_dir) if backup_dir is not None else config.BACKUPS_DIR
    if not dst_dir.exists():
        return []
    files = sorted(dst_dir.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
    result: list[dict[str, Any]] = []
    for path in files:
        stat = path.stat()
        result.append(
            {
                "filename": path.name,
                "path": str(path),
                "size_kb": round(stat.st_size / 1024.0, 2),
                "created_at": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    return result


def restore_backup(
    backup_path: Path | str,
    db_path: Path | str | None = None,
    backup_dir: Path | str | None = None,
) -> Path:
    """Validate integrity of backup_path and safely restore it to db_path."""
    src_backup = Path(backup_path)
    target_db = Path(db_path) if db_path is not None else config.DB_PATH
    if not src_backup.exists():
        raise FileNotFoundError(f"Backup file not found: {src_backup}")

    # Verify backup integrity before overwriting live DB
    check_conn = sqlite3.connect(str(src_backup), timeout=15.0)
    try:
        status = check_conn.execute("PRAGMA integrity_check;").fetchone()
        if not status or status[0] != "ok":
            raise ValueError(f"Backup failed integrity check: {status}")
    finally:
        check_conn.close()

    safety_backup = None
    if target_db.exists():
        safety_backup = create_backup(
            db_path=target_db,
            backup_dir=backup_dir,
            prefix="pre_restore",
        )

    src_conn = sqlite3.connect(str(src_backup), timeout=30.0)
    dst_conn = sqlite3.connect(str(target_db), timeout=30.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    return safety_backup if safety_backup is not None else target_db
