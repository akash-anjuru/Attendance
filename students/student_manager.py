"""Student CRUD, search, department helpers, and biometric privacy controls."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import config
from authentication.security import has_permission
from database.database import DatabaseManager


class StudentManager:
    """Manages student profiles, departments, biometric consent, and face data deletion."""

    def __init__(
        self,
        db: DatabaseManager,
        dataset_dir: Path | str | None = None,
        profiles_dir: Path | str | None = None,
    ) -> None:
        self.db = db
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else config.DATASET_DIR
        self.profiles_dir = Path(profiles_dir) if profiles_dir is not None else config.PROFILES_DIR
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------- Departments ----------------------------
    def list_departments(self) -> list[dict[str, Any]]:
        """Return all configured departments."""
        return self.db.fetchall("SELECT dept_id, code, name FROM departments ORDER BY name ASC")

    def create_department(
        self,
        actor: dict[str, Any],
        code: str,
        name: str,
    ) -> tuple[bool, str]:
        """Add a new department (admin/super_admin only)."""
        if not has_permission(actor.get("role", ""), "manage_settings"):
            return False, "Permission denied."
        clean_code = code.strip().upper()
        clean_name = name.strip()
        if not clean_code or not clean_name:
            return False, "Department code and name are required."
        existing = self.db.fetchone(
            "SELECT 1 FROM departments WHERE code = ? OR LOWER(name) = LOWER(?)",
            (clean_code, clean_name),
        )
        if existing is not None:
            return False, "Department code or name already exists."

        now = datetime.now().isoformat(timespec="seconds")
        dept_id = self.db.execute(
            "INSERT INTO departments (code, name, created_at) VALUES (?, ?, ?)",
            (clean_code, clean_name, now),
        )
        self.db.log_audit(
            username=actor["username"],
            action="CREATE_DEPARTMENT",
            target_type="department",
            target_id=str(dept_id),
            details=f"Added department {clean_code} - {clean_name}",
            admin_id=actor.get("admin_id"),
        )
        return True, f"Department '{clean_name}' added."

    # ----------------------------- Validation -----------------------------
    @staticmethod
    def validate_student_fields(
        student_id: Any,
        full_name: str,
        email: str = "",
        contact_number: str = "",
    ) -> tuple[bool, str, int]:
        """Validate student inputs and return normalized numeric student_id."""
        try:
            sid = int(str(student_id).strip())
        except (TypeError, ValueError):
            return False, "Student ID must be a positive integer.", 0
        if sid <= 0:
            return False, "Student ID must be greater than zero.", 0

        clean_name = full_name.strip()
        if not clean_name:
            return False, "Full name is required.", 0

        clean_email = email.strip()
        if clean_email and ("@" not in clean_email or "." not in clean_email.split("@")[-1]):
            return False, "Invalid email address format.", 0

        clean_phone = contact_number.strip()
        if clean_phone:
            digits = [c for c in clean_phone if c.isdigit()]
            if len(digits) < 7:
                return False, "Contact number must contain at least 7 digits.", 0

        return True, "OK", sid

    # ------------------------------- CRUD -------------------------------
    def register_student(
        self,
        actor: dict[str, Any],
        student_id: Any,
        full_name: str,
        department_id: Optional[int] = None,
        academic_year: str = "",
        section: str = "",
        email: str = "",
        contact_number: str = "",
        enrollment_date: Optional[str] = None,
        biometric_consent: bool = False,
        profile_photo_bytes: Optional[bytes] = None,
        profile_photo_ext: str = ".jpg",
    ) -> tuple[bool, str]:
        """Register a new student record (requires register_student permission)."""
        if not has_permission(actor.get("role", ""), "register_student"):
            return False, "Permission denied: authorized administrator required."

        ok, msg, sid = self.validate_student_fields(student_id, full_name, email, contact_number)
        if not ok:
            return False, msg

        if self.db.fetchone("SELECT 1 FROM students WHERE student_id = ?", (sid,)) is not None:
            return False, f"Student ID {sid} already exists."

        now = datetime.now().isoformat(timespec="seconds")
        enroll_dt = enrollment_date or datetime.now().strftime("%Y-%m-%d")
        consent_ts = now if biometric_consent else None

        photo_path = ""
        if profile_photo_bytes:
            ext = profile_photo_ext if profile_photo_ext.startswith(".") else f".{profile_photo_ext}"
            target_photo = self.profiles_dir / f"student_{sid}{ext.lower()}"
            from recognition.face_detector import decode_image_bytes
            decoded_bgr = decode_image_bytes(profile_photo_bytes)
            if decoded_bgr is not None:
                import cv2
                cv2.imwrite(str(target_photo), decoded_bgr)
            else:
                target_photo.write_bytes(profile_photo_bytes)
            photo_path = str(target_photo)

        self.db.execute(
            """
            INSERT INTO students (
                student_id, full_name, department_id, academic_year, section,
                email, contact_number, enrollment_date, profile_photo_path,
                biometric_consent, consent_timestamp, face_enrolled, sample_count,
                is_active, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 1, ?)
            """,
            (
                sid,
                full_name.strip(),
                department_id,
                academic_year.strip(),
                section.strip(),
                email.strip(),
                contact_number.strip(),
                enroll_dt,
                photo_path,
                1 if biometric_consent else 0,
                consent_ts,
                now,
            ),
        )
        self.db.log_audit(
            username=actor["username"],
            action="REGISTER_STUDENT",
            target_type="student",
            target_id=str(sid),
            details=f"Registered '{full_name.strip()}' (consent={biometric_consent}).",
            admin_id=actor.get("admin_id"),
        )
        return True, f"Student {full_name.strip()} (ID {sid}) registered."

    def update_student(
        self,
        actor: dict[str, Any],
        student_id: int,
        full_name: str,
        department_id: Optional[int] = None,
        academic_year: str = "",
        section: str = "",
        email: str = "",
        contact_number: str = "",
        biometric_consent: Optional[bool] = None,
        is_active: Optional[bool] = None,
        profile_photo_bytes: Optional[bytes] = None,
        profile_photo_ext: str = ".jpg",
    ) -> tuple[bool, str]:
        """Update an existing student's profile details."""
        if not has_permission(actor.get("role", ""), "edit_student"):
            return False, "Permission denied: authorized administrator required."

        existing = self.get_student(student_id)
        if existing is None:
            return False, f"Student ID {student_id} not found."

        ok, msg, sid = self.validate_student_fields(student_id, full_name, email, contact_number)
        if not ok:
            return False, msg

        now = datetime.now().isoformat(timespec="seconds")
        photo_path = existing["profile_photo_path"]
        if profile_photo_bytes:
            ext = profile_photo_ext if profile_photo_ext.startswith(".") else f".{profile_photo_ext}"
            target_photo = self.profiles_dir / f"student_{sid}{ext.lower()}"
            from recognition.face_detector import decode_image_bytes
            decoded_bgr = decode_image_bytes(profile_photo_bytes)
            if decoded_bgr is not None:
                import cv2
                cv2.imwrite(str(target_photo), decoded_bgr)
            else:
                target_photo.write_bytes(profile_photo_bytes)
            photo_path = str(target_photo)

        consent_val = existing["biometric_consent"]
        consent_ts = existing["consent_timestamp"]
        if biometric_consent is not None:
            consent_val = 1 if biometric_consent else 0
            if biometric_consent and not existing["biometric_consent"]:
                consent_ts = now
            elif not biometric_consent:
                consent_ts = None

        active_val = existing["is_active"] if is_active is None else (1 if is_active else 0)

        self.db.execute(
            """
            UPDATE students
            SET full_name = ?, department_id = ?, academic_year = ?, section = ?,
                email = ?, contact_number = ?, profile_photo_path = ?,
                biometric_consent = ?, consent_timestamp = ?, is_active = ?, updated_at = ?
            WHERE student_id = ?
            """,
            (
                full_name.strip(),
                department_id,
                academic_year.strip(),
                section.strip(),
                email.strip(),
                contact_number.strip(),
                photo_path,
                consent_val,
                consent_ts,
                active_val,
                now,
                sid,
            ),
        )
        self.db.log_audit(
            username=actor["username"],
            action="UPDATE_STUDENT",
            target_type="student",
            target_id=str(sid),
            details=f"Updated profile for '{full_name.strip()}'.",
            admin_id=actor.get("admin_id"),
        )
        return True, f"Student ID {sid} updated."

    def update_face_enrollment_status(
        self,
        student_id: int,
        sample_count: int,
        face_enrolled: bool,
    ) -> None:
        """Update stored face sample count and enrollment status."""
        now = datetime.now().isoformat(timespec="seconds")
        self.db.execute(
            """
            UPDATE students
            SET sample_count = ?, face_enrolled = ?, updated_at = ?
            WHERE student_id = ?
            """,
            (max(0, int(sample_count)), 1 if face_enrolled else 0, now, int(student_id)),
        )

    def delete_biometrics(
        self,
        actor: dict[str, Any],
        student_id: int,
    ) -> tuple[bool, str]:
        """Delete a student's face samples and stored embeddings while preserving profile."""
        if not has_permission(actor.get("role", ""), "delete_biometrics"):
            return False, "Permission denied: cannot delete biometric records."

        student = self.get_student(student_id)
        if student is None:
            return False, f"Student ID {student_id} not found."

        with self.db.transaction() as conn:
            conn.execute("DELETE FROM face_embeddings WHERE student_id = ?", (student_id,))
            conn.execute(
                """
                UPDATE students
                SET face_enrolled = 0, sample_count = 0, updated_at = ?
                WHERE student_id = ?
                """,
                (datetime.now().isoformat(timespec="seconds"), student_id),
            )

        folder = self.dataset_dir / str(student_id)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)

        self.db.log_audit(
            username=actor["username"],
            action="DELETE_BIOMETRICS",
            target_type="student",
            target_id=str(student_id),
            details=f"Purged biometric samples and embeddings for '{student['full_name']}'.",
            admin_id=actor.get("admin_id"),
        )
        return True, f"Biometric records removed for {student['full_name']} (ID {student_id})."

    def delete_student(
        self,
        actor: dict[str, Any],
        student_id: int,
    ) -> tuple[bool, str]:
        """Permanently delete a student, their face dataset, profile photo, and embeddings."""
        if not has_permission(actor.get("role", ""), "delete_student"):
            return False, "Permission denied: authorized administrator required."

        student = self.get_student(student_id)
        if student is None:
            return False, f"Student ID {student_id} not found."

        # Remove profile photo and face samples from disk
        folder = self.dataset_dir / str(student_id)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)

        photo_path = student.get("profile_photo_path") or ""
        if photo_path:
            try:
                p = Path(photo_path)
                if p.exists():
                    p.unlink()
            except OSError:
                pass

        # Cascade removes face_embeddings and attendance rows via foreign keys
        self.db.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
        self.db.log_audit(
            username=actor["username"],
            action="DELETE_STUDENT",
            target_type="student",
            target_id=str(student_id),
            details=f"Deleted student '{student['full_name']}' and associated biometric data.",
            admin_id=actor.get("admin_id"),
        )
        return True, f"Deleted student '{student['full_name']}' (ID {student_id})."

    # ------------------------------- Queries -------------------------------
    def get_student(self, student_id: int) -> Optional[dict[str, Any]]:
        """Fetch a single student with department info."""
        return self.db.fetchone(
            """
            SELECT s.*, d.name AS department_name, d.code AS department_code
            FROM students s
            LEFT JOIN departments d ON s.department_id = d.dept_id
            WHERE s.student_id = ?
            """,
            (int(student_id),),
        )

    def search_students(
        self,
        query: str = "",
        department_id: Optional[int] = None,
        only_active: bool = False,
    ) -> list[dict[str, Any]]:
        """Search students by numeric ID, partial name, and optional department."""
        clauses = ["1=1"]
        params: list[Any] = []

        clean_q = query.strip()
        if clean_q:
            clauses.append("(CAST(s.student_id AS TEXT) LIKE ? OR LOWER(s.full_name) LIKE ?)")
            like_q = f"%{clean_q.lower()}%"
            params.extend([f"%{clean_q}%", like_q])

        if department_id is not None:
            clauses.append("s.department_id = ?")
            params.append(int(department_id))

        if only_active:
            clauses.append("s.is_active = 1")

        where_sql = " AND ".join(clauses)
        return self.db.fetchall(
            f"""
            SELECT s.*, COALESCE(d.name, 'Unassigned') AS department_name,
                   COALESCE(d.code, '-') AS department_code,
                   (SELECT COUNT(*) FROM face_embeddings fe WHERE fe.student_id = s.student_id) AS embedding_count
            FROM students s
            LEFT JOIN departments d ON s.department_id = d.dept_id
            WHERE {where_sql}
            ORDER BY s.student_id ASC
            """,
            tuple(params),
        )

    def get_student_attendance_history(
        self,
        student_id: int,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch recent attendance records for a specific student."""
        return self.db.fetchall(
            """
            SELECT a.rec_id, a.date, a.time, a.mode, a.status, a.confidence,
                   a.recognition_model, a.liveness_verified, a.is_manual_override,
                   a.override_reason, COALESCE(sess.name, 'Default') AS session_name
            FROM attendance a
            LEFT JOIN attendance_sessions sess ON a.session_id = sess.session_id
            WHERE a.student_id = ?
            ORDER BY a.date DESC, a.time DESC, a.rec_id DESC
            LIMIT ?
            """,
            (int(student_id), limit),
        )
