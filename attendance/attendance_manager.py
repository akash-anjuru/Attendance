"""Core attendance marking, duplicate prevention, manual overrides, and absent finalization."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from attendance.attendance_rules import AttendanceRules
from authentication.security import has_permission
from database.database import DatabaseManager


class AttendanceManager:
    """Manages attendance marking, Entry/Exit validation, overrides, and unknown face logs."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.rules = AttendanceRules(db)

    def mark_recognition_attendance(
        self,
        student_id: int,
        mode: str = "Entry",
        session_id: Optional[int] = None,
        confidence: Optional[float] = None,
        recognition_model: str = "sface",
        liveness_verified: bool = False,
        require_liveness: bool = True,
        now_dt: Optional[datetime] = None,
    ) -> tuple[bool, str, Optional[dict[str, Any]]]:
        """
        Mark Entry or Exit attendance for a recognized student.

        Returns (success, status_code_or_message, record_dict).
        status_code_or_message uses friendly descriptive messages; callers can also inspect record_dict.
        """
        if mode not in ("Entry", "Exit"):
            return False, f"Invalid recognition mode: {mode}", None

        if require_liveness and not liveness_verified:
            return False, "Liveness verification required before marking attendance.", None

        student = self.db.fetchone(
            """
            SELECT s.student_id, s.full_name, s.is_active, COALESCE(d.name, 'General') AS department_name
            FROM students s
            LEFT JOIN departments d ON s.department_id = d.dept_id
            WHERE s.student_id = ?
            """,
            (int(student_id),),
        )
        if student is None:
            return False, f"Student ID {student_id} is not registered.", None
        if not student["is_active"]:
            return False, f"Student {student['full_name']} is inactive.", None

        session = self.rules.get_session(session_id)
        if session is None:
            return False, "No active attendance session configured.", None
        active_session_id = int(session["session_id"])

        current = now_dt or datetime.now()
        date_str = current.strftime("%Y-%m-%d")
        time_str = current.strftime("%H:%M:%S")
        now_iso = current.isoformat(timespec="seconds")

        # Check if student is marked on Leave for this date/session
        leave_row = self.db.fetchone(
            """
            SELECT rec_id FROM attendance
            WHERE student_id = ? AND date = ? AND IFNULL(session_id, 0) = ? AND status = 'Leave'
            """,
            (student_id, date_str, active_session_id),
        )
        if leave_row is not None:
            return False, f"{student['full_name']} is marked on Leave today.", None

        # Duplicate check for same student + date + mode + session
        existing = self.db.fetchone(
            """
            SELECT rec_id, time, status FROM attendance
            WHERE student_id = ? AND date = ? AND mode = ? AND IFNULL(session_id, 0) = ?
            """,
            (student_id, date_str, mode, active_session_id),
        )
        if existing is not None:
            return (
                False,
                f"Attendance already recorded ({mode} at {existing['time']}) for {student['full_name']}.",
                existing,
            )

        # Validate Entry before Exit
        entry_row = self.db.fetchone(
            """
            SELECT rec_id, status, time FROM attendance
            WHERE student_id = ? AND date = ? AND mode = 'Entry' AND IFNULL(session_id, 0) = ?
            """,
            (student_id, date_str, active_session_id),
        )
        if mode == "Exit" and session["require_entry_before_exit"] and entry_row is None:
            return (
                False,
                f"Cannot mark Exit before Entry for {student['full_name']} ({session['name']}).",
                None,
            )

        if mode == "Entry":
            status = self.rules.evaluate_entry_status(session, time_str)
        else:
            status = entry_row["status"] if entry_row is not None else "Present"

        rec_id = self.db.execute(
            """
            INSERT INTO attendance (
                student_id, session_id, date, time, mode, status,
                confidence, recognition_model, liveness_verified,
                is_manual_override, override_reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '', ?)
            """,
            (
                int(student_id),
                active_session_id,
                date_str,
                time_str,
                mode,
                status,
                confidence,
                recognition_model,
                1 if liveness_verified else 0,
                now_iso,
            ),
        )

        record = {
            "rec_id": rec_id,
            "student_id": int(student_id),
            "full_name": student["full_name"],
            "department_name": student["department_name"],
            "session_id": active_session_id,
            "session_name": session["name"],
            "date": date_str,
            "time": time_str,
            "mode": mode,
            "status": status,
            "confidence": confidence,
            "recognition_model": recognition_model,
            "liveness_verified": liveness_verified,
        }
        return True, f"{mode} marked ({status}) for {student['full_name']} at {time_str}.", record

    def manual_attendance_override(
        self,
        actor: dict[str, Any],
        student_id: int,
        date_str: str,
        status: str,
        mode: str = "Manual",
        session_id: Optional[int] = None,
        time_str: Optional[str] = None,
        reason: str = "",
    ) -> tuple[bool, str]:
        """Allow authorized admin to manually mark or correct attendance with audit trail."""
        if not has_permission(actor.get("role", ""), "manual_override"):
            return False, "Permission denied: manual override requires admin privileges."
        if status not in ("Present", "Late", "Absent", "Leave"):
            return False, f"Invalid attendance status: {status}"
        if mode not in ("Entry", "Exit", "Manual", "Leave"):
            return False, f"Invalid mode: {mode}"
        if not reason.strip():
            return False, "A reason is required for manual attendance corrections."

        student = self.db.fetchone(
            "SELECT student_id, full_name FROM students WHERE student_id = ?",
            (int(student_id),),
        )
        if student is None:
            return False, f"Student ID {student_id} not found."

        session = self.rules.get_session(session_id)
        target_session_id = int(session["session_id"]) if session else None
        effective_mode = "Leave" if status == "Leave" else mode
        now = datetime.now()
        eff_time = time_str or now.strftime("%H:%M:%S")
        now_iso = now.isoformat(timespec="seconds")

        with self.db.transaction() as conn:
            existing = conn.execute(
                """
                SELECT rec_id, status FROM attendance
                WHERE student_id = ? AND date = ? AND mode = ? AND IFNULL(session_id, 0) = IFNULL(?, 0)
                """,
                (int(student_id), date_str, effective_mode, target_session_id),
            ).fetchone()

            if existing is not None:
                conn.execute(
                    """
                    UPDATE attendance
                    SET status = ?, time = ?, is_manual_override = 1,
                        override_reason = ?, recorded_by = ?, recognition_model = 'manual'
                    WHERE rec_id = ?
                    """,
                    (
                        status,
                        eff_time,
                        reason.strip(),
                        actor.get("admin_id"),
                        existing["rec_id"],
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO attendance (
                        student_id, session_id, date, time, mode, status,
                        recognition_model, liveness_verified, is_manual_override,
                        override_reason, recorded_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'manual', 0, 1, ?, ?, ?)
                    """,
                    (
                        int(student_id),
                        target_session_id,
                        date_str,
                        eff_time,
                        effective_mode,
                        status,
                        reason.strip(),
                        actor.get("admin_id"),
                        now_iso,
                    ),
                )

        self.db.log_audit(
            username=actor["username"],
            action="MANUAL_ATTENDANCE_OVERRIDE",
            target_type="attendance",
            target_id=f"{student_id}:{date_str}:{effective_mode}",
            details=f"Set {student['full_name']} to {status} ({effective_mode}). Reason: {reason.strip()}",
            admin_id=actor.get("admin_id"),
        )
        return True, f"Updated {student['full_name']} on {date_str} as {status}."

    def finalize_absent_students(
        self,
        actor: dict[str, Any],
        target_date: str,
        session_id: Optional[int] = None,
        now_dt: Optional[datetime] = None,
    ) -> tuple[bool, str, int]:
        """
        Mark active students without Entry or Leave as 'Absent' ONLY after session end_time.
        """
        if not has_permission(actor.get("role", ""), "manage_attendance"):
            return False, "Permission denied.", 0

        session = self.rules.get_session(session_id)
        if session is None:
            return False, "No active session found.", 0

        if not self.rules.has_session_ended(session, target_date, now_dt=now_dt):
            return (
                False,
                f"Cannot mark students absent before '{session['name']}' ends at {session['end_time']}.",
                0,
            )

        sid_session = int(session["session_id"])
        now_iso = (now_dt or datetime.now()).isoformat(timespec="seconds")

        missing_students = self.db.fetchall(
            """
            SELECT s.student_id
            FROM students s
            WHERE s.is_active = 1
              AND s.enrollment_date <= ?
              AND NOT EXISTS (
                  SELECT 1 FROM attendance a
                  WHERE a.student_id = s.student_id
                    AND a.date = ?
                    AND IFNULL(a.session_id, 0) = ?
                    AND (a.mode IN ('Entry', 'Leave') OR a.status IN ('Present', 'Late', 'Leave', 'Absent'))
              )
            """,
            (target_date, target_date, sid_session),
        )

        count = 0
        with self.db.transaction() as conn:
            for row in missing_students:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO attendance (
                        student_id, session_id, date, time, mode, status,
                        recognition_model, liveness_verified, is_manual_override,
                        override_reason, recorded_by, created_at
                    ) VALUES (?, ?, ?, ?, 'Manual', 'Absent', 'session_finalize', 0, 0,
                              'Session ended without check-in', ?, ?)
                    """,
                    (
                        row["student_id"],
                        sid_session,
                        target_date,
                        session["end_time"],
                        actor.get("admin_id"),
                        now_iso,
                    ),
                )
                count += 1

        self.db.log_audit(
            username=actor["username"],
            action="FINALIZE_ABSENT",
            target_type="attendance_session",
            target_id=f"{sid_session}:{target_date}",
            details=f"Marked {count} student(s) absent after session end.",
            admin_id=actor.get("admin_id"),
        )
        return True, f"Finalized attendance for {target_date}: {count} student(s) marked Absent.", count

    def log_unknown_face(
        self,
        camera_index: int = 0,
        best_score: Optional[float] = None,
        model_name: str = "sface",
        snapshot_path: str = "",
        note: str = "Unrecognized person detected",
    ) -> int:
        """Record an unknown face detection event without attempting auto-identification."""
        now = datetime.now()
        return self.db.execute(
            """
            INSERT INTO unknown_face_logs (
                detected_at, date, camera_index, best_score, model_name, snapshot_path, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now.isoformat(timespec="seconds"),
                now.strftime("%Y-%m-%d"),
                int(camera_index),
                best_score,
                model_name,
                snapshot_path,
                note,
            ),
        )

    def get_attendance_records(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        student_id: Optional[int] = None,
        department_id: Optional[int] = None,
        mode: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Query attendance records with flexible filters."""
        clauses = ["1=1"]
        params: list[Any] = []

        if start_date:
            clauses.append("a.date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("a.date <= ?")
            params.append(end_date)
        if student_id is not None:
            clauses.append("a.student_id = ?")
            params.append(int(student_id))
        if department_id is not None:
            clauses.append("s.department_id = ?")
            params.append(int(department_id))
        if mode and mode != "All":
            clauses.append("a.mode = ?")
            params.append(mode)
        if status and status != "All":
            clauses.append("a.status = ?")
            params.append(status)

        where_sql = " AND ".join(clauses)
        params.append(limit)
        return self.db.fetchall(
            f"""
            SELECT a.rec_id, a.student_id, s.full_name,
                   COALESCE(d.name, 'General') AS department_name,
                   COALESCE(sess.name, 'Default') AS session_name,
                   a.date, a.time, a.mode, a.status, a.confidence,
                   a.recognition_model, a.liveness_verified,
                   a.is_manual_override, a.override_reason
            FROM attendance a
            JOIN students s ON a.student_id = s.student_id
            LEFT JOIN departments d ON s.department_id = d.dept_id
            LEFT JOIN attendance_sessions sess ON a.session_id = sess.session_id
            WHERE {where_sql}
            ORDER BY a.date DESC, a.time DESC, a.rec_id DESC
            LIMIT ?
            """,
            tuple(params),
        )

    def get_unknown_face_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent unknown face detection events."""
        return self.db.fetchall(
            """
            SELECT log_id, detected_at, date, camera_index, best_score, model_name, snapshot_path, note
            FROM unknown_face_logs
            ORDER BY log_id DESC
            LIMIT ?
            """,
            (limit,),
        )
