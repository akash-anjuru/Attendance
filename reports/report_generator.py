"""Generates the 9 attendance report types with filters and CSV export (biometric-free)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import pandas as pd

import config
from dashboard.analytics import AttendanceAnalytics
from database.database import DatabaseManager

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
    """Queries SQLite to build filtered DataFrames and summary statistics for all 9 reports."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.analytics = AttendanceAnalytics(db)

    def generate(
        self,
        report_type: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        student_id: Optional[int] = None,
        department_id: Optional[int] = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Generate a (DataFrame, summary_dict) pair for the requested report type."""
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
    ) -> pd.DataFrame:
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
        return pd.DataFrame(rows)

    def _build_department_report(
        self,
        start_date: str,
        end_date: str,
        department_id: Optional[int],
    ) -> pd.DataFrame:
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
        df = pd.DataFrame(rows)
        if not df.empty:
            denom = (df["Present Records"] + df["Late Records"] + df["Absent Records"]).replace(0, 1)
            df["Attendance %"] = ((df["Present Records"] + df["Late Records"]) / denom * 100.0).round(2)
        return df

    def _build_entry_exit_report(
        self,
        start_date: str,
        end_date: str,
        student_id: Optional[int],
        department_id: Optional[int],
    ) -> pd.DataFrame:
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
        return pd.DataFrame(rows)

    def _build_percentage_report(
        self,
        start_date: str,
        end_date: str,
        student_id: Optional[int],
        department_id: Optional[int],
    ) -> pd.DataFrame:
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
        df = pd.DataFrame(rows)
        if not df.empty:
            for col in ("Present", "Late", "Absent", "Leave"):
                df[col] = df[col].fillna(0).astype(int)
            denom = df["Present"] + df["Late"] + df["Absent"]
            df["Counted Days"] = denom
            df["Attendance %"] = [
                round(((p + l) / d) * 100.0, 2) if d > 0 else 0.0
                for p, l, d in zip(df["Present"], df["Late"], denom)
            ]
        return df

    def _build_summary(
        self,
        report_type: str,
        start_date: str,
        end_date: str,
        df: pd.DataFrame,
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
            p = int((df["Status"] == "Present").sum())
            l = int((df["Status"] == "Late").sum())
            a = int((df["Status"] == "Absent").sum())
            denom = p + l + a
            summary["present_count"] = p
            summary["late_count"] = l
            summary["absent_count"] = a
            if denom > 0:
                summary["attendance_percentage"] = round(((p + l) / denom) * 100.0, 2)
        elif not df.empty and "Attendance %" in df.columns:
            summary["attendance_percentage"] = round(float(df["Attendance %"].mean()), 2)
        return summary

    @staticmethod
    def export_csv(df: pd.DataFrame, output_path: Path | str) -> Path:
        """Write report DataFrame to CSV."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, encoding="utf-8-sig")
        return out
