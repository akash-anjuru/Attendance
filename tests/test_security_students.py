"""Tests for Argon2id authentication, RBAC, audit logs, and student management."""

from __future__ import annotations

from pathlib import Path

from authentication import AuthService, has_permission, hash_password, verify_password
from database import initialize_database
from students import StudentManager


def test_argon2_password_hashing_and_auth(tmp_path: Path) -> None:
    hashed = hash_password("SecurePass99")
    assert hashed != "SecurePass99"
    assert hashed.startswith("$argon2")
    assert verify_password("SecurePass99", hashed)
    assert not verify_password("WrongPass", hashed)

    db = initialize_database(tmp_path / "auth.db", tmp_path / "bkp")
    auth = AuthService(db)

    assert auth.authenticate("admin", "WrongPassword") is None
    user = auth.authenticate("admin", "Admin@123")
    assert user is not None
    assert user["role"] == "super_admin"

    ok, _ = auth.change_password(user["admin_id"], "Admin@123", "NewStrong@456")
    assert ok
    assert auth.authenticate("admin", "Admin@123") is None
    assert auth.authenticate("admin", "NewStrong@456") is not None

    logs = auth.get_audit_logs(limit=20)
    actions = {log["action"] for log in logs}
    assert "LOGIN_FAILED" in actions
    assert "LOGIN_SUCCESS" in actions
    assert "CHANGE_PASSWORD" in actions


def test_rbac_and_student_crud_with_biometric_cleanup(tmp_path: Path) -> None:
    db = initialize_database(tmp_path / "stu.db", tmp_path / "bkp")
    auth = AuthService(db)
    sm = StudentManager(db, dataset_dir=tmp_path / "dataset", profiles_dir=tmp_path / "profiles")

    super_admin = auth.authenticate("admin", "Admin@123")
    assert super_admin is not None

    ok, _ = auth.create_admin(super_admin, "viewer1", "Viewer User", "Viewer@123", "viewer")
    assert ok
    viewer = auth.authenticate("viewer1", "Viewer@123")
    assert viewer is not None
    assert not has_permission(viewer["role"], "register_student")

    # Viewer cannot register student
    ok_v, _ = sm.register_student(viewer, 201, "Blocked Student")
    assert not ok_v

    # Super admin registers student with profile photo and consent
    depts = sm.list_departments()
    ok_reg, _ = sm.register_student(
        actor=super_admin,
        student_id=201,
        full_name="Riya Verma",
        department_id=depts[0]["dept_id"],
        academic_year="4th Year",
        section="B",
        email="riya@college.edu",
        contact_number="9876543210",
        biometric_consent=True,
        profile_photo_bytes=b"fakejpegbytes",
        profile_photo_ext=".jpg",
    )
    assert ok_reg

    # Simulate enrolled face files + embedding row
    stu_folder = tmp_path / "dataset" / "201"
    stu_folder.mkdir(parents=True, exist_ok=True)
    (stu_folder / "sample_000.jpg").write_bytes(b"img")
    db.execute(
        "INSERT INTO face_embeddings (student_id, model_name, embedding, sample_path, quality_score, created_at) "
        "VALUES (201, 'sface_2021dec', ?, ?, 80.0, '2026-12-06T10:00:00')",
        (b"\x00" * 512, str(stu_folder / "sample_000.jpg")),
    )
    sm.update_face_enrollment_status(201, sample_count=1, face_enrolled=True)

    found = sm.search_students(query="Riya")
    assert len(found) == 1
    assert found[0]["face_enrolled"] == 1

    # Delete biometrics only preserves student row
    ok_bio, _ = sm.delete_biometrics(super_admin, 201)
    assert ok_bio
    assert not stu_folder.exists()
    stu_after = sm.get_student(201)
    assert stu_after is not None
    assert stu_after["face_enrolled"] == 0

    # Full delete removes student and profile photo
    photo_path = Path(stu_after["profile_photo_path"])
    assert photo_path.exists()
    ok_del, _ = sm.delete_student(super_admin, 201)
    assert ok_del
    assert sm.get_student(201) is None
    assert not photo_path.exists()
