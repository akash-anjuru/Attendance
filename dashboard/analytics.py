"""Pandas-backed attendance KPIs, trends, and low-attendance analytics."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional

import pandas as pd

from attendance.attendance_rules import AttendanceRules
from database.database import DatabaseManager


class AttendanceAnalytics:
    """Computes live metrics and time-series tables from the SQLite database."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.rules = AttendanceRules(db)

    def get_dashboard_kpis(self, target_date: Optional[str] = None) -> dict[str, Any]:
        """Compute KPI summary cards for today (or target_date)."""
        today = target_date or datetime.now().strftime("%Y-%m-%d")

        total_students_row = self.db.fetchone(
            "SELECT COUNT(*) AS cnt FROM students WHERE is_active = 1"
        )
        total_students = int(total_students_row["cnt"]) if total_students_row else 0

        enrolled_row = self.db.fetchone(
            "SELECT COUNT(*) AS cnt FROM students WHERE is_active = 1 AND face_enrolled = 1"
        )
        enrolled_students = int(enrolled_row["cnt"]) if enrolled_row else 0

        rows = self.db.fetchall(
            "SELECT student_id, mode, status FROM attendance WHERE date = ?",
            (today,),
        )
        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["student_id", "mode", "status"])

        if df.empty:
            present_ids: set[int] = set()
            late_ids: set[int] = set()
            leave_ids: set[int] = set()
            explicit_absent_ids: set[int] = set()
            total_entries = 0
            total_exits = 0
        else:
            present_ids = set(df[df["status"].isin(["Present", "Late"])]["student_id"].tolist())
            late_ids = set(df[df["status"] == "Late"]["student_id"].tolist())
            leave_ids = set(df[df["status"] == "Leave"]["student_id"].tolist())
            explicit_absent_ids = set(df[df["status"] == "Absent"]["student_id"].tolist())
            total_entries = int((df["mode"] == "Entry").sum())
            total_exits = int((df["mode"] == "Exit").sum())

        # Only count unrecorded students as absent if all active sessions have ended
        active_sessions = self.rules.list_sessions(only_active=True)
        all_sessions_ended = bool(active_sessions) and all(
            self.rules.has_session_ended(s, today) for s in active_sessions
        )
        if all_sessions_ended:
            accounted = present_ids | leave_ids | explicit_absent_ids
            absent_today = len(explicit_absent_ids) + max(0, total_students - len(accounted))
        else:
            absent_today = len(explicit_absent_ids)

        present_today = len(present_ids)
        overall_pct = self.get_overall_attendance_percentage()

        return {
            "date": today,
            "total_students": total_students,
            "enrolled_students": enrolled_students,
            "present_today": present_today,
            "late_today": len(late_ids),
            "leave_today": len(leave_ids),
            "absent_today": absent_today,
            "sessions_ended": all_sessions_ended,
            "total_entries": total_entries,
            "total_exits": total_exits,
            "overall_attendance_pct": overall_pct,
        }

    def get_overall_attendance_percentage(self) -> float:
        """Compute overall attendance percentage across recorded daily student statuses."""
        rows = self.db.fetchall(
            """
            SELECT date, student_id,
                   MAX(CASE WHEN status IN ('Present', 'Late') THEN 1 ELSE 0 END) AS attended,
                   MAX(CASE WHEN status IN ('Present', 'Late', 'Absent') THEN 1 ELSE 0 END) AS countable
            FROM attendance
            GROUP BY date, student_id
            """
        )
        if not rows:
            return 0.0
        df = pd.DataFrame(rows)
        countable_df = df[df["countable"] == 1]
        if countable_df.empty:
            return 0.0
        return round(float(countable_df["attended"].mean()) * 100.0, 2)

    def get_recent_activity(self, limit: int = 15) -> pd.DataFrame:
        """Return recent check-ins and attendance events."""
        rows = self.db.fetchall(
            """
            SELECT a.date AS Date, a.time AS Time, a.student_id AS "Student ID",
                   s.full_name AS Name, COALESCE(d.name, 'General') AS Department,
                   a.mode AS Mode, a.status AS Status,
                   CASE WHEN a.liveness_verified = 1 THEN 'Yes' ELSE 'No' END AS Liveness
            FROM attendance a
            JOIN students s ON a.student_id = s.student_id
            LEFT JOIN departments d ON s.department_id = d.dept_id
            ORDER BY a.date DESC, a.time DESC, a.rec_id DESC
            LIMIT ?
            """,
            (limit,),
        )
        return pd.DataFrame(rows)

    def _load_daily_student_statuses(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Collapse multiple Entry/Exit rows into one daily status per student per date."""
        clauses = ["1=1"]
        params: list[Any] = []
        if start_date:
            clauses.append("a.date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("a.date <= ?")
            params.append(end_date)
        where_sql = " AND ".join(clauses)

        rows = self.db.fetchall(
            f"""
            SELECT a.date, a.student_id, s.full_name,
                   COALESCE(d.name, 'General') AS department_name,
                   CASE
                       WHEN MAX(CASE WHEN a.status = 'Present' THEN 1 ELSE 0 END) = 1 THEN 'Present'
                       WHEN MAX(CASE WHEN a.status = 'Late' THEN 1 ELSE 0 END) = 1 THEN 'Late'
                       WHEN MAX(CASE WHEN a.status = 'Leave' THEN 1 ELSE 0 END) = 1 THEN 'Leave'
                       ELSE 'Absent'
                   END AS daily_status
            FROM attendance a
            JOIN students s ON a.student_id = s.student_id
            LEFT JOIN departments d ON s.department_id = d.dept_id
            WHERE {where_sql}
            GROUP BY a.date, a.student_id, s.full_name, department_name
            """,
            tuple(params),
        )
        return pd.DataFrame(rows)

    def get_daily_trend(self, days: int = 14) -> pd.DataFrame:
        """Daily counts by status over the last `days` calendar days."""
        end_dt = datetime.now().date()
        start_dt = end_dt - timedelta(days=days - 1)
        df = self._load_daily_student_statuses(start_dt.isoformat(), end_dt.isoformat())
        if df.empty:
            return pd.DataFrame(columns=["date", "Present", "Late", "Absent", "Leave"])

        pivot = (
            df.groupby(["date", "daily_status"])["student_id"]
            .nunique()
            .unstack(fill_value=0)
            .reset_index()
        )
        for col in ("Present", "Late", "Absent", "Leave"):
            if col not in pivot.columns:
                pivot[col] = 0
        return pivot.sort_values("date")

    def get_weekly_trend(self, weeks: int = 8) -> pd.DataFrame:
        """Weekly aggregated counts by status."""
        end_dt = datetime.now().date()
        start_dt = end_dt - timedelta(weeks=weeks)
        df = self._load_daily_student_statuses(start_dt.isoformat(), end_dt.isoformat())
        if df.empty:
            return pd.DataFrame(columns=["week", "Present", "Late", "Absent", "Leave"])

        df["dt"] = pd.to_datetime(df["date"])
        df["week"] = df["dt"].dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))
        pivot = (
            df.groupby(["week", "daily_status"])["student_id"]
            .count()
            .unstack(fill_value=0)
            .reset_index()
        )
        for col in ("Present", "Late", "Absent", "Leave"):
            if col not in pivot.columns:
                pivot[col] = 0
        return pivot.sort_values("week")

    def get_monthly_trend(self, months: int = 6) -> pd.DataFrame:
        """Monthly aggregated counts by status."""
        end_dt = datetime.now().date()
        start_dt = (end_dt.replace(day=1) - timedelta(days=31 * max(1, months - 1))).replace(day=1)
        df = self._load_daily_student_statuses(start_dt.isoformat(), end_dt.isoformat())
        if df.empty:
            return pd.DataFrame(columns=["month", "Present", "Late", "Absent", "Leave"])

        df["month"] = df["date"].str.slice(0, 7)
        pivot = (
            df.groupby(["month", "daily_status"])["student_id"]
            .count()
            .unstack(fill_value=0)
            .reset_index()
        )
        for col in ("Present", "Late", "Absent", "Leave"):
            if col not in pivot.columns:
                pivot[col] = 0
        return pivot.sort_values("month")

    def get_department_summary(self) -> pd.DataFrame:
        """Attendance percentage grouped by department."""
        df = self._load_daily_student_statuses()
        if df.empty:
            return pd.DataFrame(columns=["department_name", "Present", "Late", "Absent", "Attendance %"])

        grp = df.groupby(["department_name", "daily_status"])["student_id"].count().unstack(fill_value=0).reset_index()
        for col in ("Present", "Late", "Absent", "Leave"):
            if col not in grp.columns:
                grp[col] = 0
        denom = (grp["Present"] + grp["Late"] + grp["Absent"]).replace(0, 1)
        grp["Attendance %"] = ((grp["Present"] + grp["Late"]) / denom * 100.0).round(2)
        return grp.sort_values("Attendance %", ascending=False)

    def get_student_percentages(self, low_threshold: float = 75.0) -> pd.DataFrame:
        """Compute attendance percentage per active student and flag low attendance."""
        students = self.db.fetchall(
            """
            SELECT s.student_id, s.full_name, COALESCE(d.name, 'General') AS department_name
            FROM students s
            LEFT JOIN departments d ON s.department_id = d.dept_id
            WHERE s.is_active = 1
            ORDER BY s.student_id ASC
            """
        )
        if not students:
            return pd.DataFrame(
                columns=[
                    "Student ID",
                    "Name",
                    "Department",
                    "Present",
                    "Late",
                    "Absent",
                    "Leave",
                    "Total Sessions",
                    "Attendance %",
                    "Low Alert",
                ]
            )

        df_status = self._load_daily_student_statuses()
        rows_out: list[dict[str, Any]] = []
        for stu in students:
            sid = stu["student_id"]
            sub = df_status[df_status["student_id"] == sid] if not df_status.empty else pd.DataFrame()
            p = int((sub["daily_status"] == "Present").sum()) if not sub.empty else 0
            l = int((sub["daily_status"] == "Late").sum()) if not sub.empty else 0
            a = int((sub["daily_status"] == "Absent").sum()) if not sub.empty else 0
            lv = int((sub["daily_status"] == "Leave").sum()) if not sub.empty else 0
            denom = p + l + a
            pct = round(((p + l) / denom) * 100.0, 2) if denom > 0 else 100.0
            rows_out.append(
                {
                    "Student ID": sid,
                    "Name": stu["full_name"],
                    "Department": stu["department_name"],
                    "Present": p,
                    "Late": l,
                    "Absent": a,
                    "Leave": lv,
                    "Total Sessions": denom,
                    "Attendance %": pct,
                    "Low Alert": denom > 0 and pct < low_threshold,
                }
            )
        return pd.DataFrame(rows_out)
