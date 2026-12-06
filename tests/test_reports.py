"""Tests for dashboard analytics, all 9 reports, and CSV/Excel/PDF exports."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from openpyxl import load_workbook

from attendance import AttendanceManager, AttendanceRules
from authentication import AuthService
from dashboard import AttendanceAnalytics
from database import initialize_database
from reports import (
    REPORT_TYPES,
    ReportGenerator,
    export_dataframe_to_excel,
    export_dataframe_to_pdf,
)
from students import StudentManager


def test_analytics_and_all_nine_reports_and_exports(tmp_path: Path) -> None:
    db = initialize_database(tmp_path / "rep.db", tmp_path / "bkp")
    auth = AuthService(db)
    admin = auth.authenticate("admin", "Admin@123")
    sm = StudentManager(db, dataset_dir=tmp_path / "dataset", profiles_dir=tmp_path / "profiles")
    mgr = AttendanceManager(db)
    rules = AttendanceRules(db)
    session = rules.get_session()
    sid_sess = session["session_id"]

    depts = sm.list_departments()
    sm.register_student(admin, 1, "Ananya Rao", department_id=depts[0]["dept_id"], enrollment_date="2026-01-01")
    sm.register_student(admin, 2, "Vikram Singh", department_id=depts[1]["dept_id"], enrollment_date="2026-01-01")

    today = datetime.now().strftime("%Y-%m-%d")
    now_on_time = datetime.now().replace(hour=9, minute=5, second=0)
    now_late = datetime.now().replace(hour=9, minute=30, second=0)
    now_exit = datetime.now().replace(hour=16, minute=50, second=0)

    mgr.mark_recognition_attendance(1, "Entry", sid_sess, liveness_verified=True, now_dt=now_on_time)
    mgr.mark_recognition_attendance(1, "Exit", sid_sess, liveness_verified=True, now_dt=now_exit)
    mgr.mark_recognition_attendance(2, "Entry", sid_sess, liveness_verified=True, now_dt=now_late)

    analytics = AttendanceAnalytics(db)
    kpis = analytics.get_dashboard_kpis(target_date=today)
    assert kpis["total_students"] == 2
    assert kpis["present_today"] == 2
    assert kpis["late_today"] == 1
    assert kpis["total_entries"] == 2
    assert kpis["total_exits"] == 1
    assert not analytics.get_daily_trend().empty
    assert not analytics.get_department_summary().empty

    rep_gen = ReportGenerator(db)
    for r_type in REPORT_TYPES:
        df, summary = rep_gen.generate(r_type, start_date=today, end_date=today)
        assert summary["report_title"] == r_type
        # Privacy check: never leak biometric fields into reports
        lower_cols = {c.lower() for c in df.columns}
        assert "embedding" not in lower_cols
        assert "sample_path" not in lower_cols

    # Export Entry and Exit Report to CSV, XLSX, PDF
    df_ee, sum_ee = rep_gen.generate("Entry and Exit Report", start_date=today, end_date=today)
    assert len(df_ee) == 2

    csv_path = rep_gen.export_csv(df_ee, tmp_path / "exports" / "report.csv")
    assert csv_path.exists() and csv_path.stat().st_size > 0

    xlsx_path = export_dataframe_to_excel(df_ee, sum_ee, tmp_path / "exports" / "report.xlsx")
    assert xlsx_path.exists()
    wb = load_workbook(xlsx_path)
    assert "Report Data" in wb.sheetnames
    assert "Summary" in wb.sheetnames

    pdf_path = export_dataframe_to_pdf(df_ee, sum_ee, tmp_path / "exports" / "report.pdf")
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF-")
