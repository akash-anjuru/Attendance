"""Generates the 9 attendance report types with filters and CSV export (biometric-free)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import config
from database.database import DatabaseManager
from reports.table_frame import TableFrame

REPORT_TYPES = [
    "Daily Attendance Report",
    "Weekly Attendance Report",
    "Monthly Attendance Report",
    "Student-Wise Attendance Report",
    "Department-Wise Attendance Report",
    "Absent Student Report",
    "Late Arrival Report",
    "Entry and Exit Report",
    "Attendance Percentage Report",
]


class ReportGenerator:
    """Queries SQLite to build filtered tables and summary statistics for all 9 reports."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def generate(
        self,
        report_type: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        student_id: Optional[int] = None,
        department_id: Optional[int] = None,
    ) -> tuple[TableFrame, dict[str, Any]]:
        """Generate a (TableFrame, summary_dict) pair for the requested report type."""
        today = datetime.now().strftime("%Y-%m-%d")
        eff_end = end_date or today

        if report_type == "Daily Attendance Report":
            eff_start = start_date or today
            eff_end = start_date or today
            df = self._fetch_attendance_df(eff_start, eff_end, student_id, department_id)
        elif report_type == "Weekly Attendance Report":
            eff_start = start_date or (datetime.now().date() - timedelta(days=6)).isoformat()
            df = self._fetch_attendance_df(eff_start, eff_end, student_id, department_id)
        elif report_type == "Monthly Attendance Report":
            eff_start = start_date or datetime.now().strftime("%Y-%m-01")
            df = self._fetch_attendance_df(eff_start, eff_end, student_id, department_id)
        elif report_type == "Student-Wise Attendance Report":
            eff_start = start_date or (datetime.now().date() - timedelta(days=30)).isoformat()
            df = self._fetch_attendance_df(eff_start, eff_end, student_id, department_id)
        elif report_type == "Department-Wise Attendance Report":
            eff_start = start_date or (datetime.now().date() - timedelta(days=30)).isoformat()
            df = self._build_department_report(eff_start, eff_end, department_id)
        elif report_type == "Absent Student Report":
            eff_start = start_date or (datetime.now().date() - timedelta(days=30)).isoformat()
            df = self._fetch_attendance_df(eff_start, eff_end, student_id, department_id, status="Absent")
        elif report_type == "Late Arrival Report":
            eff_start = start_date or (datetime.now().date() - timedelta(days=30)).isoformat()
            df = self._fetch_attendance_df(eff_start, eff_end, student_id, department_id, status="Late")
        elif report_type == "Entry and Exit Report":
            eff_start = start_date or today
            df = self._build_entry_exit_report(eff_start, eff_end, student_id, department_id)
        elif report_type == "Attendance Percentage Report":
            eff_start = start_date or (datetime.now().date() - timedelta(days=30)).isoformat()
            df = self._build_percentage_report(eff_start, eff_end, student_id, department_id)
        else:
            raise ValueError(f"Unsupported report type: {report_type}")

        summary = self._build_summary(report_type, eff_start, eff_end, df)
        return df, summary

    def _fetch_attendance_df(
        self,
        start_date: str,
        end_date: str,
        student_id: Optional[int],
        department_id: Optional[int],
        status: Optional[str] = None,
    ) -> TableFrame:
        clauses = ["a.date >= ?", "a.date <= ?"]
        params: list[Any] = [start_date, end_date]

        if student_id is not None:
            clauses.append("a.student_id = ?")
            params.append(int(student_id))
        if department_id is not None:
            clauses.append("s.department_id = ?")
            params.append(int(department_id))
        if status is not None:
            clauses.append("a.status = ?")
            params.append(status)

        where_sql = " AND ".join(clauses)
        rows = self.db.fetchall(
            f"""
            SELECT a.student_id AS "Student ID",
                   s.full_name AS "Student Name",
                   COALESCE(d.name, 'General') AS "Department",
                   s.academic_year AS "Year",
                   s.section AS "Section",
                   COALESCE(sess.name, 'Default') AS "Session",
                   a.date AS "Date",
                   a.time AS "Time",
                   a.mode AS "Mode",
                   a.status AS "Status",
                   CASE WHEN a.is_manual_override = 1 THEN 'Manual' ELSE 'Auto' END AS "Source"
            FROM attendance a
            JOIN students s ON a.student_id = s.student_id
            LEFT JOIN departments d ON s.department_id = d.dept_id
            LEFT JOIN attendance_sessions sess ON a.session_id = sess.session_id
            WHERE {where_sql}
            ORDER BY a.date DESC, a.time DESC, a.student_id ASC
            """,
            tuple(params),
        )
        cols = [
            "Student ID", "Student Name", "Department", "Year", "Section",
            "Session", "Date", "Time", "Mode", "Status", "Source",
        ]
        return TableFrame(rows, columns=cols)

    def _build_department_report(
        self,
        start_date: str,
        end_date: str,
        department_id: Optional[int],
    ) -> TableFrame:
        clauses = ["a.date >= ?", "a.date <= ?"]
        params: list[Any] = [start_date, end_date]
        if department_id is not None:
            clauses.append("s.department_id = ?")
            params.append(int(department_id))
        where_sql = " AND ".join(clauses)

        rows = self.db.fetchall(
            f"""
            SELECT COALESCE(d.name, 'General') AS "Department",
                   COUNT(DISTINCT s.student_id) AS "Active Students",
                   SUM(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) AS "Present Records",
                   SUM(CASE WHEN a.status = 'Late' THEN 1 ELSE 0 END) AS "Late Records",
                   SUM(CASE WHEN a.status = 'Absent' THEN 1 ELSE 0 END) AS "Absent Records",
                   SUM(CASE WHEN a.status = 'Leave' THEN 1 ELSE 0 END) AS "Leave Records"
            FROM attendance a
            JOIN students s ON a.student_id = s.student_id
            LEFT JOIN departments d ON s.department_id = d.dept_id
            WHERE {where_sql}
            GROUP BY COALESCE(d.name, 'General')
            ORDER BY "Department" ASC
            """,
            tuple(params),
        )
        for row in rows:
            p = int(row.get("Present Records") or 0)
            l = int(row.get("Late Records") or 0)
            a = int(row.get("Absent Records") or 0)
            denom = p + l + a
            row["Attendance %"] = round(((p + l) / denom) * 100.0, 2) if denom > 0 else 0.0

        cols = [
            "Department", "Active Students", "Present Records",
            "Late Records", "Absent Records", "Leave Records", "Attendance %",
        ]
        return TableFrame(rows, columns=cols)

    def _build_entry_exit_report(
        self,
        start_date: str,
        end_date: str,
        student_id: Optional[int],
        department_id: Optional[int],
    ) -> TableFrame:
        clauses = ["a.date >= ?", "a.date <= ?", "a.mode IN ('Entry', 'Exit')"]
        params: list[Any] = [start_date, end_date]
        if student_id is not None:
            clauses.append("a.student_id = ?")
            params.append(int(student_id))
        if department_id is not None:
            clauses.append("s.department_id = ?")
            params.append(int(department_id))
        where_sql = " AND ".join(clauses)

        rows = self.db.fetchall(
            f"""
            SELECT a.date AS "Date",
                   a.student_id AS "Student ID",
                   s.full_name AS "Student Name",
                   COALESCE(d.name, 'General') AS "Department",
                   MIN(CASE WHEN a.mode = 'Entry' THEN a.time END) AS "Entry Time",
                   MAX(CASE WHEN a.mode = 'Exit' THEN a.time END) AS "Exit Time",
                   MAX(CASE WHEN a.mode = 'Entry' THEN a.status ELSE '' END) AS "Entry Status"
            FROM attendance a
            JOIN students s ON a.student_id = s.student_id
            LEFT JOIN departments d ON s.department_id = d.dept_id
            WHERE {where_sql}
            GROUP BY a.date, a.student_id, s.full_name, COALESCE(d.name, 'General')
            ORDER BY a.date DESC, a.student_id ASC
            """,
            tuple(params),
        )
        cols = ["Date", "Student ID", "Student Name", "Department", "Entry Time", "Exit Time", "Entry Status"]
        return TableFrame(rows, columns=cols)

    def _build_percentage_report(
        self,
        start_date: str,
        end_date: str,
        student_id: Optional[int],
        department_id: Optional[int],
    ) -> TableFrame:
        clauses = ["s.is_active = 1"]
        params: list[Any] = [start_date, end_date]
        if student_id is not None:
            clauses.append("s.student_id = ?")
            params.append(int(student_id))
        if department_id is not None:
            clauses.append("s.department_id = ?")
            params.append(int(department_id))
        where_sql = " AND ".join(clauses)

        rows = self.db.fetchall(
            f"""
            SELECT s.student_id AS "Student ID",
                   s.full_name AS "Student Name",
                   COALESCE(d.name, 'General') AS "Department",
                   SUM(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) AS "Present",
                   SUM(CASE WHEN a.status = 'Late' THEN 1 ELSE 0 END) AS "Late",
                   SUM(CASE WHEN a.status = 'Absent' THEN 1 ELSE 0 END) AS "Absent",
                   SUM(CASE WHEN a.status = 'Leave' THEN 1 ELSE 0 END) AS "Leave"
            FROM students s
            LEFT JOIN departments d ON s.department_id = d.dept_id
            LEFT JOIN attendance a
                ON a.student_id = s.student_id
               AND a.date >= ?
               AND a.date <= ?
               AND a.mode IN ('Entry', 'Manual', 'Leave')
            WHERE {where_sql}
            GROUP BY s.student_id, s.full_name, COALESCE(d.name, 'General')
            ORDER BY s.student_id ASC
            """,
            tuple(params),
        )
        for row in rows:
            p = int(row.get("Present") or 0)
            l = int(row.get("Late") or 0)
            a = int(row.get("Absent") or 0)
            lv = int(row.get("Leave") or 0)
            denom = p + l + a
            row["Present"] = p
            row["Late"] = l
            row["Absent"] = a
            row["Leave"] = lv
            row["Counted Days"] = denom
            row["Attendance %"] = round(((p + l) / denom) * 100.0, 2) if denom > 0 else 0.0

        cols = ["Student ID", "Student Name", "Department", "Present", "Late", "Absent", "Leave", "Counted Days", "Attendance %"]
        return TableFrame(rows, columns=cols)

    def _build_summary(
        self,
        report_type: str,
        start_date: str,
        end_date: str,
        df: TableFrame,
    ) -> dict[str, Any]:
        institution = self.db.get_setting("institution_name", config.DEFAULT_INSTITUTION_NAME)
        summary: dict[str, Any] = {
            "institution_name": institution,
            "report_title": report_type,
            "date_range": f"{start_date} to {end_date}",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_rows": len(df),
            "attendance_percentage": None,
        }
        if not df.empty and "Status" in df.columns:
            statuses = df["Status"].tolist()
            p = sum(1 for s in statuses if s == "Present")
            l = sum(1 for s in statuses if s == "Late")
            a = sum(1 for s in statuses if s == "Absent")
            denom = p + l + a
            summary["present_count"] = p
            summary["late_count"] = l
            summary["absent_count"] = a
            if denom > 0:
                summary["attendance_percentage"] = round(((p + l) / denom) * 100.0, 2)
        elif not df.empty and "Attendance %" in df.columns:
            vals = [float(v) for v in df["Attendance %"].tolist() if v is not None]
            if vals:
                summary["attendance_percentage"] = round(sum(vals) / len(vals), 2)
        return summary

    @staticmethod
    def export_csv(df: TableFrame, output_path: Path | str) -> Path:
        """Write report table to CSV."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(df.to_csv_bytes())
        return out
