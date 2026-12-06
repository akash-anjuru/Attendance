"""SQLite + pure-Python attendance KPIs, trends, and low-attendance analytics."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Optional

from attendance.attendance_rules import AttendanceRules
from database.database import DatabaseManager
from reports.table_frame import TableFrame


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

        present_ids: set[int] = set()
        late_ids: set[int] = set()
        leave_ids: set[int] = set()
        explicit_absent_ids: set[int] = set()
        total_entries = 0
        total_exits = 0

        for row in rows:
            sid = int(row["student_id"])
            status = row["status"]
            mode = row["mode"]
            if status in ("Present", "Late"):
                present_ids.add(sid)
            if status == "Late":
                late_ids.add(sid)
            if status == "Leave":
                leave_ids.add(sid)
            if status == "Absent":
                explicit_absent_ids.add(sid)
            if mode == "Entry":
                total_entries += 1
            elif mode == "Exit":
                total_exits += 1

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
        countable = [int(r["attended"]) for r in rows if int(r["countable"]) == 1]
        if not countable:
            return 0.0
        return round((sum(countable) / len(countable)) * 100.0, 2)

    def get_recent_activity(self, limit: int = 15) -> TableFrame:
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
        return TableFrame(
            rows,
            columns=["Date", "Time", "Student ID", "Name", "Department", "Mode", "Status", "Liveness"],
        )

    def _load_daily_student_statuses(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> list[dict[str, Any]]:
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

        return self.db.fetchall(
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

    @staticmethod
    def _pivot_buckets(rows: list[dict[str, Any]], key_fn, key_name: str) -> TableFrame:
        buckets: dict[str, dict[str, int]] = defaultdict(
            lambda: {"Present": 0, "Late": 0, "Absent": 0, "Leave": 0}
        )
        for row in rows:
            b_key = key_fn(row["date"])
            st_val = row["daily_status"]
            if st_val in buckets[b_key]:
                buckets[b_key][st_val] += 1

        out = []
        for k in sorted(buckets.keys()):
            item = {key_name: k}
            item.update(buckets[k])
            out.append(item)
        return TableFrame(out, columns=[key_name, "Present", "Late", "Absent", "Leave"])

    def get_daily_trend(self, days: int = 14) -> TableFrame:
        """Daily counts by status over the last `days` calendar days."""
        end_dt = datetime.now().date()
        start_dt = end_dt - timedelta(days=days - 1)
        rows = self._load_daily_student_statuses(start_dt.isoformat(), end_dt.isoformat())
        return self._pivot_buckets(rows, lambda d: d, "date")

    def get_weekly_trend(self, weeks: int = 8) -> TableFrame:
        """Weekly aggregated counts by status."""
        end_dt = datetime.now().date()
        start_dt = end_dt - timedelta(weeks=weeks)
        rows = self._load_daily_student_statuses(start_dt.isoformat(), end_dt.isoformat())

        def week_start(date_str: str) -> str:
            dt = datetime.strptime(date_str, "%Y-%m-%d").date()
            return (dt - timedelta(days=dt.weekday())).isoformat()

        return self._pivot_buckets(rows, week_start, "week")

    def get_monthly_trend(self, months: int = 6) -> TableFrame:
        """Monthly aggregated counts by status."""
        end_dt = datetime.now().date()
        start_dt = (end_dt.replace(day=1) - timedelta(days=31 * max(1, months - 1))).replace(day=1)
        rows = self._load_daily_student_statuses(start_dt.isoformat(), end_dt.isoformat())
        return self._pivot_buckets(rows, lambda d: d[:7], "month")

    def get_department_summary(self) -> TableFrame:
        """Attendance percentage grouped by department."""
        rows = self._load_daily_student_statuses()
        if not rows:
            return TableFrame([], columns=["department_name", "Present", "Late", "Absent", "Leave", "Attendance %"])

        grp: dict[str, dict[str, int]] = defaultdict(
            lambda: {"Present": 0, "Late": 0, "Absent": 0, "Leave": 0}
        )
        for row in rows:
            dept = row["department_name"]
            st_val = row["daily_status"]
            if st_val in grp[dept]:
                grp[dept][st_val] += 1

        out = []
        for dept, counts in grp.items():
            denom = counts["Present"] + counts["Late"] + counts["Absent"]
            pct = round(((counts["Present"] + counts["Late"]) / denom) * 100.0, 2) if denom > 0 else 0.0
            out.append(
                {
                    "department_name": dept,
                    "Present": counts["Present"],
                    "Late": counts["Late"],
                    "Absent": counts["Absent"],
                    "Leave": counts["Leave"],
                    "Attendance %": pct,
                }
            )
        out.sort(key=lambda r: r["Attendance %"], reverse=True)
        return TableFrame(out, columns=["department_name", "Present", "Late", "Absent", "Leave", "Attendance %"])

    def get_student_percentages(self, low_threshold: float = 75.0) -> TableFrame:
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
        cols = [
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
        if not students:
            return TableFrame([], columns=cols)

        daily_rows = self._load_daily_student_statuses()
        by_student: dict[int, list[str]] = defaultdict(list)
        for r in daily_rows:
            by_student[int(r["student_id"])].append(r["daily_status"])

        out = []
        for stu in students:
            sid = int(stu["student_id"])
            statuses = by_student.get(sid, [])
            p = sum(1 for s in statuses if s == "Present")
            l = sum(1 for s in statuses if s == "Late")
            a = sum(1 for s in statuses if s == "Absent")
            lv = sum(1 for s in statuses if s == "Leave")
            denom = p + l + a
            pct = round(((p + l) / denom) * 100.0, 2) if denom > 0 else 100.0
            out.append(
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
        return TableFrame(out, columns=cols)
