"""Configurable attendance session rules, timing evaluation, and status logic."""

from __future__ import annotations

from datetime import datetime, time
from typing import Any, Optional

from authentication.security import has_permission
from database.database import DatabaseManager


def _parse_hhmmss(time_str: str) -> time:
    """Parse HH:MM or HH:MM:SS string into a datetime.time object."""
    clean = time_str.strip()
    fmt = "%H:%M:%S" if len(clean.split(":")) == 3 else "%H:%M"
    return datetime.strptime(clean, fmt).time()


class AttendanceRules:
    """Manages attendance sessions and evaluates Entry/Exit/Late/Absent rules."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def list_sessions(self, only_active: bool = False) -> list[dict[str, Any]]:
        """List configured attendance sessions."""
        if only_active:
            return self.db.fetchall(
                "SELECT * FROM attendance_sessions WHERE is_active = 1 ORDER BY session_id ASC"
            )
        return self.db.fetchall("SELECT * FROM attendance_sessions ORDER BY session_id ASC")

    def get_session(self, session_id: Optional[int] = None) -> Optional[dict[str, Any]]:
        """Return the requested session or the first active session."""
        if session_id is not None:
            return self.db.fetchone(
                "SELECT * FROM attendance_sessions WHERE session_id = ?",
                (int(session_id),),
            )
        return self.db.fetchone(
            "SELECT * FROM attendance_sessions WHERE is_active = 1 ORDER BY session_id ASC LIMIT 1"
        )

    def save_session(
        self,
        actor: dict[str, Any],
        name: str,
        start_time: str,
        late_cutoff_time: str,
        end_time: str,
        require_entry_before_exit: bool = True,
        session_id: Optional[int] = None,
        is_active: bool = True,
    ) -> tuple[bool, str]:
        """Create or update an attendance session configuration."""
        if not has_permission(actor.get("role", ""), "manage_settings"):
            return False, "Permission denied."

        clean_name = name.strip()
        if not clean_name:
            return False, "Session name is required."

        try:
            t_start = _parse_hhmmss(start_time)
            t_late = _parse_hhmmss(late_cutoff_time)
            t_end = _parse_hhmmss(end_time)
        except ValueError:
            return False, "Times must be formatted as HH:MM or HH:MM:SS."

        if not (t_start <= t_late <= t_end):
            return False, "Timing must satisfy: Start Time <= Late Cutoff <= End Time."

        s_str = t_start.strftime("%H:%M:%S")
        l_str = t_late.strftime("%H:%M:%S")
        e_str = t_end.strftime("%H:%M:%S")
        req_entry = 1 if require_entry_before_exit else 0
        active_val = 1 if is_active else 0

        if session_id is None:
            existing = self.db.fetchone(
                "SELECT 1 FROM attendance_sessions WHERE LOWER(name) = LOWER(?)",
                (clean_name,),
            )
            if existing is not None:
                return False, f"Session '{clean_name}' already exists."
            new_id = self.db.execute(
                """
                INSERT INTO attendance_sessions (
                    name, start_time, late_cutoff_time, end_time, require_entry_before_exit, is_active
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (clean_name, s_str, l_str, e_str, req_entry, active_val),
            )
            self.db.log_audit(
                username=actor["username"],
                action="CREATE_SESSION",
                target_type="attendance_session",
                target_id=str(new_id),
                details=f"{clean_name}: {s_str} / late>{l_str} / end={e_str}",
                admin_id=actor.get("admin_id"),
            )
            return True, f"Session '{clean_name}' created."

        self.db.execute(
            """
            UPDATE attendance_sessions
            SET name = ?, start_time = ?, late_cutoff_time = ?, end_time = ?,
                require_entry_before_exit = ?, is_active = ?
            WHERE session_id = ?
            """,
            (clean_name, s_str, l_str, e_str, req_entry, active_val, int(session_id)),
        )
        self.db.log_audit(
            username=actor["username"],
            action="UPDATE_SESSION",
            target_type="attendance_session",
            target_id=str(session_id),
            details=f"{clean_name}: {s_str} / late>{l_str} / end={e_str}",
            admin_id=actor.get("admin_id"),
        )
        return True, f"Session '{clean_name}' updated."

    @staticmethod
    def evaluate_entry_status(session: Optional[dict[str, Any]], check_time: str) -> str:
        """Return 'Late' if check_time exceeds late_cutoff_time, otherwise 'Present'."""
        if session is None:
            return "Present"
        t_check = _parse_hhmmss(check_time)
        t_late = _parse_hhmmss(session["late_cutoff_time"])
        return "Late" if t_check > t_late else "Present"

    @staticmethod
    def has_session_ended(
        session: dict[str, Any],
        target_date: str,
        now_dt: Optional[datetime] = None,
    ) -> bool:
        """Check whether the session has ended for target_date."""
        current = now_dt or datetime.now()
        today_str = current.strftime("%Y-%m-%d")
        if target_date < today_str:
            return True
        if target_date > today_str:
            return False
        t_end = _parse_hhmmss(session["end_time"])
        return current.time() >= t_end
