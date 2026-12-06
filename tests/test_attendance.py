"""Tests for attendance rules, Entry/Exit validation, liveness gate, and Absent finalization."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from attendance import AttendanceManager, AttendanceRules
from authentication import AuthService
from database import initialize_database
from students import StudentManager


def _setup_env(tmp_path: Path):
    db = initialize_database(tmp_path / "att.db", tmp_path / "bkp")
    auth = AuthService(db)
    admin = auth.authenticate("admin", "Admin@123")
    sm = StudentManager(db, dataset_dir=tmp_path / "dataset", profiles_dir=tmp_path / "profiles")
    depts = sm.list_departments()
    sm.register_student(admin, 101, "Karan Mehta", department_id=depts[0]["dept_id"], enrollment_date="2026-01-01")
    sm.register_student(admin, 102, "Sneha Nair", department_id=depts[0]["dept_id"], enrollment_date="2026-01-01")
    return db, admin, AttendanceManager(db), AttendanceRules(db)


def test_entry_exit_late_and_duplicate_rules(tmp_path: Path) -> None:
    db, _, mgr, rules = _setup_env(tmp_path)
    session = rules.get_session()
    assert session is not None
    sid_sess = session["session_id"]

    # Liveness required but not verified -> blocked
    ok_live, msg_live, _ = mgr.mark_recognition_attendance(
        student_id=101,
        mode="Entry",
        session_id=sid_sess,
        liveness_verified=False,
        require_liveness=True,
        now_dt=datetime(2026, 12, 6, 9, 5, 0),
    )
    assert not ok_live
    assert "liveness" in msg_live.lower()

    # Exit before Entry -> blocked
    ok_early_exit, msg_exit, _ = mgr.mark_recognition_attendance(
        student_id=101,
        mode="Exit",
        session_id=sid_sess,
        liveness_verified=True,
        require_liveness=True,
        now_dt=datetime(2026, 12, 6, 9, 5, 0),
    )
    assert not ok_early_exit
    assert "before entry" in msg_exit.lower()

    # On-time Entry -> Present
    ok_in, _, rec_in = mgr.mark_recognition_attendance(
        student_id=101,
        mode="Entry",
        session_id=sid_sess,
        confidence=0.68,
        liveness_verified=True,
        now_dt=datetime(2026, 12, 6, 9, 5, 0),
    )
    assert ok_in
    assert rec_in is not None
    assert rec_in["status"] == "Present"

    # Duplicate Entry -> blocked
    ok_dup, msg_dup, _ = mgr.mark_recognition_attendance(
        student_id=101,
        mode="Entry",
        session_id=sid_sess,
        liveness_verified=True,
        now_dt=datetime(2026, 12, 6, 9, 10, 0),
    )
    assert not ok_dup
    assert "already recorded" in msg_dup.lower()

    # Valid Exit after Entry
    ok_out, _, _ = mgr.mark_recognition_attendance(
        student_id=101,
        mode="Exit",
        session_id=sid_sess,
        liveness_verified=True,
        now_dt=datetime(2026, 12, 6, 16, 50, 0),
    )
    assert ok_out

    # Student 102 arrives after 09:15:00 -> Late
    ok_late, _, rec_late = mgr.mark_recognition_attendance(
        student_id=102,
        mode="Entry",
        session_id=sid_sess,
        liveness_verified=True,
        now_dt=datetime(2026, 12, 6, 9, 25, 0),
    )
    assert ok_late
    assert rec_late is not None
    assert rec_late["status"] == "Late"


def test_absent_finalization_waits_for_session_end_and_manual_override(tmp_path: Path) -> None:
    db, admin, mgr, rules = _setup_env(tmp_path)
    session = rules.get_session()
    sid_sess = session["session_id"]

    # Student 101 checked in
    mgr.mark_recognition_attendance(
        student_id=101,
        mode="Entry",
        session_id=sid_sess,
        liveness_verified=True,
        now_dt=datetime(2026, 12, 6, 9, 5, 0),
    )

    # Before 17:00:00 -> refuse marking absent
    ok_early, _, count_early = mgr.finalize_absent_students(
        admin,
        target_date="2026-12-06",
        session_id=sid_sess,
        now_dt=datetime(2026, 12, 6, 12, 0, 0),
    )
    assert not ok_early
    assert count_early == 0

    # After 17:00:00 -> Student 102 marked Absent
    ok_end, _, count_end = mgr.finalize_absent_students(
        admin,
        target_date="2026-12-06",
        session_id=sid_sess,
        now_dt=datetime(2026, 12, 6, 17, 5, 0),
    )
    assert ok_end
    assert count_end == 1

    # Manual correction to Leave
    ok_ov, _ = mgr.manual_attendance_override(
        actor=admin,
        student_id=102,
        date_str="2026-12-06",
        status="Leave",
        session_id=sid_sess,
        reason="Approved medical leave",
    )
    assert ok_ov

    # Unknown face logging
    log_id = mgr.log_unknown_face(camera_index=0, best_score=0.22, model_name="sface")
    assert log_id > 0
    assert len(mgr.get_unknown_face_logs()) == 1
