"""AI-Powered Smart Attendance Management System — FastAPI Backend & Vercel Entrypoint."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from attendance import AttendanceManager, AttendanceRules
from authentication import AuthService, ROLE_PERMISSIONS, has_permission
from dashboard import AttendanceAnalytics
from database import create_backup, initialize_database, list_backups, restore_backup
from recognition import (
    FaceDetector,
    FaceRecognizer,
    ModelTrainer,
    ensure_models_available,
    get_model_status,
)
from recognition.face_capture import FaceCaptureSession
from recognition.face_detector import decode_image_bytes
from recognition.liveness import LIVENESS_LIMITATIONS
from reports import (
    REPORT_TYPES,
    ReportGenerator,
    export_dataframe_to_excel,
    export_dataframe_to_pdf,
)
from students import StudentManager

COOKIE_NAME = "sa_session"
_LAST_UNKNOWN_LOG_TS = 0.0

app = FastAPI(
    title="AI Smart Attendance Management System",
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url=None,
)

# Initialize database & services lazily per process (Vercel-safe /tmp fallback)
_SERVICES: Optional[dict[str, Any]] = None


def get_services() -> dict[str, Any]:
    """Return initialized database and domain service managers."""
    global _SERVICES
    if _SERVICES is None:
        db = initialize_database()
        _SERVICES = {
            "db": db,
            "auth": AuthService(db),
            "students": StudentManager(db),
            "attendance": AttendanceManager(db),
            "rules": AttendanceRules(db),
            "analytics": AttendanceAnalytics(db),
            "reports": ReportGenerator(db),
            "trainer": ModelTrainer(db),
        }
    return _SERVICES


def _get_session_secret(db) -> str:
    """Return persistent HMAC secret for signed session cookies."""
    import os

    env_secret = os.environ.get("APP_SECRET_KEY", "").strip()
    if env_secret:
        return env_secret
    stored = db.get_setting("session_secret", "")
    if stored:
        return stored
    generated = secrets.token_hex(32)
    db.set_setting("session_secret", generated)
    return generated


def _sign_session_token(payload: dict[str, Any], secret: str) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(secret.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def _verify_session_token(token: str, secret: str) -> Optional[dict[str, Any]]:
    if not token or "." not in token:
        return None
    b64, sig = token.split(".", 1)
    expected_sig = hmac.new(secret.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None
    try:
        padded = b64 + "=" * (-len(b64) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        return data
    except Exception:
        return None


def get_current_admin(request: Request) -> dict[str, Any]:
    """FastAPI dependency validating signed session cookie and active admin record."""
    services = get_services()
    db = services["db"]
    token = request.cookies.get(COOKIE_NAME, "")
    secret = _get_session_secret(db)
    data = _verify_session_token(token, secret)
    if data is None:
        raise HTTPException(status_code=401, detail="Authentication required.")

    admin = db.fetchone(
        """
        SELECT admin_id, username, full_name, role, is_active, created_at, last_login_at
        FROM admins
        WHERE admin_id = ?
        """,
        (int(data["admin_id"]),),
    )
    if admin is None or not admin["is_active"]:
        raise HTTPException(status_code=401, detail="Session expired or account disabled.")
    return admin


def require_perm(permission: str):
    """Dependency factory enforcing RBAC permission checks."""

    def _checker(admin: dict[str, Any] = Depends(get_current_admin)) -> dict[str, Any]:
        if not has_permission(admin.get("role", ""), permission):
            raise HTTPException(status_code=403, detail=f"Permission denied ({permission} required).")
        return admin

    return _checker


def _load_vision_engine(services: dict[str, Any]) -> tuple[FaceDetector, FaceRecognizer]:
    """Load detector & recognizer, ensuring models and pending profile enrollments are synced."""
    db = services["db"]
    backend = db.get_setting("recognition_backend", "sface")
    if backend == "sface":
        ensure_models_available(("yunet", "sface"))

    sface_thresh = float(db.get_setting("sface_cosine_threshold", str(config.SFACE_COSINE_THRESHOLD)))
    lbph_thresh = float(db.get_setting("lbph_confidence_threshold", str(config.LBPH_CONFIDENCE_THRESHOLD)))

    detector = FaceDetector(prefer_yunet=(backend == "sface"))
    recognizer = FaceRecognizer(
        db,
        prefer_backend=backend,
        sface_threshold=sface_thresh,
        lbph_threshold=lbph_thresh,
    )

    # Auto-heal: if consented students have un-indexed profile photos or dataset folders, train now
    pending_sync = db.fetchone(
        """
        SELECT 1 FROM students s
        WHERE s.is_active = 1
          AND s.biometric_consent = 1
          AND (s.profile_photo_path != '' OR s.face_enrolled = 1)
          AND NOT EXISTS (
              SELECT 1 FROM face_embeddings fe WHERE fe.student_id = s.student_id
          )
        LIMIT 1
        """
    )
    if pending_sync is not None:
        services["trainer"].train_all()
        recognizer.reload_gallery()

    return detector, recognizer


def _decode_base64_image(data_url_or_b64: str) -> Optional[Any]:
    """Decode a base64 image string (optionally with data:image/... prefix)."""
    if not data_url_or_b64:
        return None
    raw_b64 = data_url_or_b64.split(",", 1)[-1].strip()
    try:
        raw_bytes = base64.b64decode(raw_b64)
    except Exception:
        return None
    return decode_image_bytes(raw_bytes)


# Mount static directories when present
if config.STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")
if config.ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(config.ASSETS_DIR)), name="assets")


# =============================== Pydantic Schemas =============================
class LoginPayload(BaseModel):
    username: str
    password: str


class ChangePasswordPayload(BaseModel):
    current_password: str
    new_password: str


class CreateAdminPayload(BaseModel):
    username: str
    full_name: str
    password: str
    role: str


class AdminActivePayload(BaseModel):
    is_active: bool


class DepartmentPayload(BaseModel):
    code: str
    name: str


class RecognitionFramePayload(BaseModel):
    image_base64: str
    mode: str = "Entry"
    session_id: Optional[int] = None
    require_liveness: bool = True
    liveness_verified: bool = False
    liveness_failed: bool = False
    blink_count: int = 0
    yaw_deg: float = 0.0


class EnrollBase64Payload(BaseModel):
    images_base64: list[str]
    replace_existing: bool = True


class OverridePayload(BaseModel):
    student_id: int
    date_str: str
    status: str
    mode: str = "Manual"
    session_id: Optional[int] = None
    time_str: Optional[str] = None
    reason: str


class FinalizePayload(BaseModel):
    target_date: str
    session_id: Optional[int] = None


class SessionPayload(BaseModel):
    session_id: Optional[int] = None
    name: str
    start_time: str
    late_cutoff_time: str
    end_time: str
    require_entry_before_exit: bool = True
    is_active: bool = True


class RestorePayload(BaseModel):
    backup_path: str


# ================================= Frontend ===================================
@app.get("/", response_class=HTMLResponse)
def serve_frontend() -> HTMLResponse:
    """Serve the modern dark-glassmorphism web dashboard."""
    index_path = config.STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Smart Attendance AI</h1><p>Frontend static/index.html missing.</p>")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Health check endpoint."""
    services = get_services()
    inst = services["db"].get_setting("institution_name", config.DEFAULT_INSTITUTION_NAME)
    return {
        "status": "ok",
        "environment": "vercel" if config.IS_VERCEL else "local",
        "institution_name": inst,
    }


# ================================== Auth API ==================================
@app.post("/api/auth/login")
def api_login(payload: LoginPayload, response: Response) -> dict[str, Any]:
    services = get_services()
    user = services["auth"].authenticate(payload.username, payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid username, inactive account, or incorrect password.")

    secret = _get_session_secret(services["db"])
    token = _sign_session_token(
        {"admin_id": user["admin_id"], "username": user["username"], "exp": int(time.time()) + 43200},
        secret,
    )
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=43200,
    )
    return {
        "user": user,
        "permissions": sorted(ROLE_PERMISSIONS.get(user["role"], set())),
    }


@app.post("/api/auth/logout")
def api_logout(request: Request, response: Response) -> dict[str, str]:
    services = get_services()
    token = request.cookies.get(COOKIE_NAME, "")
    secret = _get_session_secret(services["db"])
    data = _verify_session_token(token, secret)
    if data:
        admin = services["db"].fetchone("SELECT * FROM admins WHERE admin_id = ?", (int(data["admin_id"]),))
        services["auth"].logout(admin)
    response.delete_cookie(COOKIE_NAME)
    return {"message": "Signed out."}


@app.get("/api/auth/me")
def api_me(admin: dict[str, Any] = Depends(get_current_admin)) -> dict[str, Any]:
    services = get_services()
    return {
        "user": admin,
        "permissions": sorted(ROLE_PERMISSIONS.get(admin["role"], set())),
        "institution_name": services["db"].get_setting("institution_name", config.DEFAULT_INSTITUTION_NAME),
        "is_vercel": config.IS_VERCEL,
    }


@app.post("/api/auth/change-password")
def api_change_password(
    payload: ChangePasswordPayload,
    admin: dict[str, Any] = Depends(get_current_admin),
) -> dict[str, str]:
    ok, msg = get_services()["auth"].change_password(
        admin["admin_id"], payload.current_password, payload.new_password
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg}


@app.get("/api/admins")
def api_list_admins(admin: dict[str, Any] = Depends(require_perm("manage_admins"))) -> list[dict[str, Any]]:
    return get_services()["auth"].list_admins()


@app.post("/api/admins")
def api_create_admin(
    payload: CreateAdminPayload,
    admin: dict[str, Any] = Depends(require_perm("manage_admins")),
) -> dict[str, str]:
    ok, msg = get_services()["auth"].create_admin(
        admin, payload.username, payload.full_name, payload.password, payload.role
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg}


@app.patch("/api/admins/{target_id}")
def api_toggle_admin(
    target_id: int,
    payload: AdminActivePayload,
    admin: dict[str, Any] = Depends(require_perm("manage_admins")),
) -> dict[str, str]:
    ok, msg = get_services()["auth"].set_admin_active(admin, target_id, payload.is_active)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg}


@app.get("/api/audit-logs")
def api_audit_logs(
    limit: int = Query(150, ge=1, le=500),
    admin: dict[str, Any] = Depends(require_perm("view_audit_logs")),
) -> list[dict[str, Any]]:
    return get_services()["auth"].get_audit_logs(limit=limit)


# ================================ Dashboard API ===============================
@app.get("/api/dashboard/overview")
def api_dashboard_overview(admin: dict[str, Any] = Depends(require_perm("view_dashboard"))) -> dict[str, Any]:
    services = get_services()
    db = services["db"]
    analytics: AttendanceAnalytics = services["analytics"]

    kpis = analytics.get_dashboard_kpis()
    low_thresh = float(db.get_setting("low_attendance_threshold", str(config.DEFAULT_LOW_ATTENDANCE_PCT)))
    pct_table = analytics.get_student_percentages(low_threshold=low_thresh).to_records()
    alerts = [r for r in pct_table if r["Low Alert"]]

    return {
        "kpis": kpis,
        "low_threshold": low_thresh,
        "daily_trend": analytics.get_daily_trend(days=14).to_records(),
        "weekly_trend": analytics.get_weekly_trend(weeks=8).to_records(),
        "monthly_trend": analytics.get_monthly_trend(months=6).to_records(),
        "department_summary": analytics.get_department_summary().to_records(),
        "low_attendance_alerts": alerts,
        "recent_activity": analytics.get_recent_activity(limit=12).to_records(),
        "pending_biometrics_count": max(0, kpis["total_students"] - kpis["enrolled_students"]),
    }


# ============================= Recognition API ================================
@app.get("/api/recognition/status")
def api_recognition_status(admin: dict[str, Any] = Depends(require_perm("run_recognition"))) -> dict[str, Any]:
    services = get_services()
    db = services["db"]
    detector, recognizer = _load_vision_engine(services)
    sessions = services["rules"].list_sessions(only_active=True)
    pending = db.fetchall(
        """
        SELECT student_id, full_name, biometric_consent, sample_count, profile_photo_path
        FROM students
        WHERE is_active = 1 AND face_enrolled = 0
        ORDER BY student_id ASC
        """
    )
    return {
        "detector_backend": detector.active_backend,
        "recognizer_backend": recognizer.active_backend,
        "enrolled_count": recognizer.enrolled_student_count,
        "sface_threshold": recognizer.sface_threshold,
        "lbph_threshold": recognizer.lbph_threshold,
        "liveness_enabled": db.get_setting("liveness_enabled", "1") == "1",
        "liveness_limitations": LIVENESS_LIMITATIONS,
        "sessions": sessions,
        "pending_students": pending,
        "models": get_model_status(),
    }


@app.post("/api/recognition/frame")
def api_recognition_frame(
    payload: RecognitionFramePayload,
    admin: dict[str, Any] = Depends(require_perm("run_recognition")),
) -> dict[str, Any]:
    global _LAST_UNKNOWN_LOG_TS
    services = get_services()
    db = services["db"]
    attendance_mgr: AttendanceManager = services["attendance"]

    frame_bgr = _decode_base64_image(payload.image_base64)
    if frame_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable camera frame.")

    detector, recognizer = _load_vision_engine(services)
    fh, fw = frame_bgr.shape[:2]
    faces = detector.detect(frame_bgr)
    results = [recognizer.recognize(frame_bgr, f) for f in faces]

    session = services["rules"].get_session(payload.session_id)
    session_id = int(session["session_id"]) if session else None
    save_unknown_snap = db.get_setting("save_unknown_snapshots", "0") == "1"
    cam_index = int(db.get_setting("camera_index", str(config.CAMERA_INDEX)))

    holo_state = "scanning"
    if payload.liveness_failed:
        holo_state = "liveness_failed"
    elif faces:
        holo_state = "detected"

    detections_out: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    primary_subject: Optional[dict[str, Any]] = None
    best_confidence_pct = 0.0
    best_score_text = f"BACKEND: {recognizer.active_backend.upper()}"

    for face_obj, res in zip(faces, results):
        if res.metric_name == "cosine_similarity":
            conf_pct = round(max(0.0, min(100.0, float(res.score) * 100.0)), 1)
            score_text = f"Cosine Similarity: {res.score:.3f} (min {recognizer.sface_threshold:.2f})"
        elif res.metric_name == "lbph_distance":
            conf_pct = round(max(0.0, min(100.0, ((120.0 - float(res.score)) / 120.0) * 100.0)), 1)
            score_text = f"LBPH Distance: {res.score:.1f} (max {recognizer.lbph_threshold:.1f})"
        else:
            conf_pct = 0.0
            score_text = "No recognition model loaded"

        if conf_pct >= best_confidence_pct:
            best_confidence_pct = conf_pct
            best_score_text = score_text

        det_item = {
            "bbox": list(res.bbox),
            "landmarks_5pt": face_obj.landmarks_5pt,
            "recognized": res.recognized,
            "student_id": res.student_id,
            "full_name": res.full_name,
            "department_name": res.department_name,
            "score": res.score,
            "metric_name": res.metric_name,
            "confidence_pct": conf_pct,
            "score_text": score_text,
        }
        detections_out.append(det_item)

        if payload.liveness_failed:
            continue

        if res.recognized and res.student_id is not None:
            if payload.require_liveness and not payload.liveness_verified:
                primary_subject = det_item
                holo_state = "detected"
                continue

            holo_state = "verified"
            ok, msg, rec = attendance_mgr.mark_recognition_attendance(
                student_id=res.student_id,
                mode=payload.mode,
                session_id=session_id,
                confidence=res.score,
                recognition_model=res.backend,
                liveness_verified=payload.liveness_verified,
                require_liveness=payload.require_liveness,
            )
            det_item["attendance_status"] = (rec or {}).get("status", "Verified")
            det_item["attendance_message"] = msg
            primary_subject = det_item
            level = "success" if ok else ("info" if "already recorded" in msg.lower() else "warning")
            events.append({"level": level, "message": msg, "marked": ok})
        else:
            if holo_state != "verified":
                holo_state = "unknown"
            now_ts = time.time()
            if now_ts - _LAST_UNKNOWN_LOG_TS >= 8.0:
                _LAST_UNKNOWN_LOG_TS = now_ts
                snap_path = ""
                if save_unknown_snap:
                    config.UNKNOWN_SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                    snap_file = config.UNKNOWN_SNAPSHOTS_DIR / f"unknown_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    cv2.imwrite(str(snap_file), frame_bgr)
                    snap_path = str(snap_file)
                attendance_mgr.log_unknown_face(
                    camera_index=cam_index,
                    best_score=res.score,
                    model_name=res.backend,
                    snapshot_path=snap_path,
                )
            events.append(
                {
                    "level": "warning",
                    "message": (
                        f"Unknown face detected ({score_text}). "
                        + (
                            "No faces are enrolled yet — enroll & train first."
                            if recognizer.enrolled_student_count == 0
                            else "Attendance not marked."
                        )
                    ),
                    "marked": False,
                }
            )

    return {
        "frame_width": fw,
        "frame_height": fh,
        "holo_state": holo_state,
        "detections": detections_out,
        "primary_subject": primary_subject,
        "confidence_pct": best_confidence_pct,
        "score_text": best_score_text,
        "enrolled_count": recognizer.enrolled_student_count,
        "detector_backend": detector.active_backend,
        "recognizer_backend": recognizer.active_backend,
        "events": events,
    }


@app.post("/api/recognition/train")
def api_train_models(admin: dict[str, Any] = Depends(require_perm("train_model"))) -> dict[str, Any]:
    services = get_services()
    return services["trainer"].train_all(actor=admin)


# =============================== Students API =================================
@app.get("/api/departments")
def api_list_departments(admin: dict[str, Any] = Depends(get_current_admin)) -> list[dict[str, Any]]:
    return get_services()["students"].list_departments()


@app.post("/api/departments")
def api_create_department(
    payload: DepartmentPayload,
    admin: dict[str, Any] = Depends(require_perm("manage_settings")),
) -> dict[str, str]:
    ok, msg = get_services()["students"].create_department(admin, payload.code, payload.name)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg}


@app.get("/api/students")
def api_search_students(
    q: str = "",
    department_id: Optional[int] = None,
    only_active: bool = True,
    admin: dict[str, Any] = Depends(get_current_admin),
) -> list[dict[str, Any]]:
    return get_services()["students"].search_students(
        query=q, department_id=department_id, only_active=only_active
    )


@app.get("/api/students/{student_id}")
def api_get_student(
    student_id: int,
    admin: dict[str, Any] = Depends(get_current_admin),
) -> dict[str, Any]:
    sm: StudentManager = get_services()["students"]
    stu = sm.get_student(student_id)
    if stu is None:
        raise HTTPException(status_code=404, detail="Student not found.")
    photo_data_url = ""
    photo_path = stu.get("profile_photo_path") or ""
    if photo_path and Path(photo_path).exists():
        b64 = base64.b64encode(Path(photo_path).read_bytes()).decode("ascii")
        photo_data_url = f"data:image/jpeg;base64,{b64}"
    history = sm.get_student_attendance_history(student_id, limit=40)
    return {"student": stu, "profile_photo_data_url": photo_data_url, "history": history}


@app.post("/api/students")
async def api_register_student(
    student_id: str = Form(...),
    full_name: str = Form(...),
    department_id: Optional[int] = Form(None),
    academic_year: str = Form(""),
    section: str = Form(""),
    email: str = Form(""),
    contact_number: str = Form(""),
    enrollment_date: Optional[str] = Form(None),
    biometric_consent: bool = Form(False),
    profile_photo: Optional[UploadFile] = File(None),
    admin: dict[str, Any] = Depends(require_perm("register_student")),
) -> dict[str, Any]:
    services = get_services()
    sm: StudentManager = services["students"]

    photo_bytes = await profile_photo.read() if profile_photo is not None else None
    photo_ext = Path(profile_photo.filename).suffix if (profile_photo and profile_photo.filename) else ".jpg"

    ok, msg = sm.register_student(
        actor=admin,
        student_id=student_id,
        full_name=full_name,
        department_id=department_id,
        academic_year=academic_year,
        section=section,
        email=email,
        contact_number=contact_number,
        enrollment_date=enrollment_date or datetime.now().strftime("%Y-%m-%d"),
        biometric_consent=biometric_consent,
        profile_photo_bytes=photo_bytes,
        profile_photo_ext=photo_ext,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)

    # Auto-enroll profile photo & update embeddings immediately if consent granted
    train_summary = None
    if biometric_consent and photo_bytes:
        train_summary = services["trainer"].train_all(actor=admin)

    return {"message": msg, "train_summary": train_summary}


@app.put("/api/students/{student_id}")
async def api_update_student(
    student_id: int,
    full_name: str = Form(...),
    department_id: Optional[int] = Form(None),
    academic_year: str = Form(""),
    section: str = Form(""),
    email: str = Form(""),
    contact_number: str = Form(""),
    biometric_consent: bool = Form(False),
    is_active: bool = Form(True),
    profile_photo: Optional[UploadFile] = File(None),
    admin: dict[str, Any] = Depends(require_perm("edit_student")),
) -> dict[str, Any]:
    services = get_services()
    sm: StudentManager = services["students"]
    photo_bytes = await profile_photo.read() if profile_photo is not None else None
    photo_ext = Path(profile_photo.filename).suffix if (profile_photo and profile_photo.filename) else ".jpg"

    ok, msg = sm.update_student(
        actor=admin,
        student_id=student_id,
        full_name=full_name,
        department_id=department_id,
        academic_year=academic_year,
        section=section,
        email=email,
        contact_number=contact_number,
        biometric_consent=biometric_consent,
        is_active=is_active,
        profile_photo_bytes=photo_bytes,
        profile_photo_ext=photo_ext,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)

    if biometric_consent:
        services["trainer"].train_all(actor=admin)
    return {"message": msg}


@app.post("/api/students/{student_id}/enroll")
def api_enroll_student_faces(
    student_id: int,
    payload: EnrollBase64Payload,
    admin: dict[str, Any] = Depends(require_perm("register_student")),
) -> dict[str, Any]:
    services = get_services()
    sm: StudentManager = services["students"]
    stu = sm.get_student(student_id)
    if stu is None:
        raise HTTPException(status_code=404, detail="Student not found.")
    if not stu["biometric_consent"]:
        raise HTTPException(status_code=400, detail="Biometric consent must be granted before face enrollment.")

    ensure_models_available(("yunet", "sface"))
    detector = FaceDetector(prefer_yunet=True)
    imgs = []
    for item in payload.images_base64:
        decoded = _decode_base64_image(item)
        if decoded is not None:
            imgs.append(decoded)

    if not imgs:
        raise HTTPException(status_code=400, detail="No valid face images provided.")

    cap = FaceCaptureSession(
        db=services["db"],
        student_id=student_id,
        target_samples=max(len(imgs), config.SAMPLES_NEEDED),
        replace_existing=payload.replace_existing,
    )
    saved, rejected, msgs = cap.save_uploaded_images(imgs, detector)
    train_summary = None
    if saved > 0:
        train_summary = services["trainer"].train_all(actor=admin)
    else:
        raise HTTPException(status_code=400, detail="All frames failed face detection or quality checks: " + "; ".join(msgs[:3]))

    return {
        "saved": saved,
        "rejected": rejected,
        "messages": msgs,
        "train_summary": train_summary,
    }


@app.delete("/api/students/{student_id}/biometrics")
def api_delete_biometrics(
    student_id: int,
    admin: dict[str, Any] = Depends(require_perm("delete_biometrics")),
) -> dict[str, Any]:
    services = get_services()
    ok, msg = services["students"].delete_biometrics(admin, student_id)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    services["trainer"].train_all(actor=admin)
    return {"message": msg}


@app.delete("/api/students/{student_id}")
def api_delete_student(
    student_id: int,
    admin: dict[str, Any] = Depends(require_perm("delete_student")),
) -> dict[str, Any]:
    services = get_services()
    ok, msg = services["students"].delete_student(admin, student_id)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    services["trainer"].train_all(actor=admin)
    return {"message": msg}


# =============================== Attendance API ===============================
@app.get("/api/attendance")
def api_get_attendance(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    department_id: Optional[int] = None,
    mode: Optional[str] = None,
    status: Optional[str] = None,
    admin: dict[str, Any] = Depends(get_current_admin),
) -> list[dict[str, Any]]:
    return get_services()["attendance"].get_attendance_records(
        start_date=start_date,
        end_date=end_date,
        department_id=department_id,
        mode=mode,
        status=status,
        limit=500,
    )


@app.post("/api/attendance/override")
def api_manual_override(
    payload: OverridePayload,
    admin: dict[str, Any] = Depends(require_perm("manual_override")),
) -> dict[str, str]:
    ok, msg = get_services()["attendance"].manual_attendance_override(
        actor=admin,
        student_id=payload.student_id,
        date_str=payload.date_str,
        status=payload.status,
        mode=payload.mode,
        session_id=payload.session_id,
        time_str=payload.time_str,
        reason=payload.reason,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg}


@app.post("/api/attendance/finalize")
def api_finalize_absent(
    payload: FinalizePayload,
    admin: dict[str, Any] = Depends(require_perm("manage_attendance")),
) -> dict[str, Any]:
    ok, msg, count = get_services()["attendance"].finalize_absent_students(
        actor=admin,
        target_date=payload.target_date,
        session_id=payload.session_id,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg, "absent_marked": count}


@app.get("/api/attendance/unknown")
def api_unknown_logs(admin: dict[str, Any] = Depends(get_current_admin)) -> list[dict[str, Any]]:
    return get_services()["attendance"].get_unknown_face_logs(limit=100)


@app.get("/api/sessions")
def api_list_sessions(admin: dict[str, Any] = Depends(get_current_admin)) -> list[dict[str, Any]]:
    return get_services()["rules"].list_sessions(only_active=False)


@app.post("/api/sessions")
def api_save_session(
    payload: SessionPayload,
    admin: dict[str, Any] = Depends(require_perm("manage_settings")),
) -> dict[str, str]:
    ok, msg = get_services()["rules"].save_session(
        actor=admin,
        name=payload.name,
        start_time=payload.start_time,
        late_cutoff_time=payload.late_cutoff_time,
        end_time=payload.end_time,
        require_entry_before_exit=payload.require_entry_before_exit,
        session_id=payload.session_id,
        is_active=payload.is_active,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg}


# ================================ Reports API =================================
@app.get("/api/reports/types")
def api_report_types(admin: dict[str, Any] = Depends(get_current_admin)) -> list[str]:
    return REPORT_TYPES


@app.get("/api/reports/preview")
def api_report_preview(
    report_type: str = Query(...),
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    student_id: Optional[int] = None,
    department_id: Optional[int] = None,
    admin: dict[str, Any] = Depends(require_perm("export_reports")),
) -> dict[str, Any]:
    df, summary = get_services()["reports"].generate(
        report_type=report_type,
        start_date=start_date,
        end_date=end_date,
        student_id=student_id,
        department_id=department_id,
    )
    return {
        "columns": df.columns,
        "rows": df.to_records(),
        "summary": summary,
    }


@app.get("/api/reports/export")
def api_report_export(
    report_type: str = Query(...),
    format: str = Query("csv", pattern="^(csv|xlsx|pdf)$"),
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    student_id: Optional[int] = None,
    department_id: Optional[int] = None,
    admin: dict[str, Any] = Depends(require_perm("export_reports")),
):
    services = get_services()
    df, summary = services["reports"].generate(
        report_type=report_type,
        start_date=start_date,
        end_date=end_date,
        student_id=student_id,
        department_id=department_id,
    )
    slug = report_type.lower().replace(" ", "_").replace("-", "_")
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if format == "csv":
        out = services["reports"].export_csv(df, config.EXPORTS_DIR / f"{slug}_{ts_tag}.csv")
        return FileResponse(str(out), filename=out.name, media_type="text/csv")
    if format == "xlsx":
        out = export_dataframe_to_excel(df, summary, config.EXPORTS_DIR / f"{slug}_{ts_tag}.xlsx")
        return FileResponse(
            str(out),
            filename=out.name,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    out = export_dataframe_to_pdf(df, summary, config.EXPORTS_DIR / f"{slug}_{ts_tag}.pdf")
    return FileResponse(str(out), filename=out.name, media_type="application/pdf")


# =========================== Settings & Backups API ===========================
@app.get("/api/settings")
def api_get_settings(admin: dict[str, Any] = Depends(get_current_admin)) -> dict[str, Any]:
    settings = get_services()["db"].get_all_settings()
    settings.pop("session_secret", None)
    return {"settings": settings, "models": get_model_status()}


@app.put("/api/settings")
def api_update_settings(
    payload: dict[str, Any],
    admin: dict[str, Any] = Depends(require_perm("manage_settings")),
) -> dict[str, str]:
    db = get_services()["db"]
    allowed = {
        "institution_name",
        "recognition_backend",
        "sface_cosine_threshold",
        "lbph_confidence_threshold",
        "liveness_enabled",
        "save_unknown_snapshots",
        "low_attendance_threshold",
        "camera_index",
        "samples_needed",
    }
    for k, v in payload.items():
        if k in allowed:
            db.set_setting(k, str(v))
    db.log_audit(
        username=admin["username"],
        action="UPDATE_SETTINGS",
        target_type="app_settings",
        details=f"Updated settings keys: {sorted(set(payload.keys()) & allowed)}",
        admin_id=admin["admin_id"],
    )
    return {"message": "System settings updated."}


@app.post("/api/models/download")
def api_download_models(admin: dict[str, Any] = Depends(require_perm("manage_settings"))) -> dict[str, Any]:
    res = ensure_models_available(("yunet", "sface"))
    return {"results": {k: {"ok": v[0], "message": v[1]} for k, v in res.items()}, "models": get_model_status()}


@app.get("/api/backups")
def api_list_backups(admin: dict[str, Any] = Depends(require_perm("manage_backups"))) -> list[dict[str, Any]]:
    return list_backups()


@app.post("/api/backups")
def api_create_backup(admin: dict[str, Any] = Depends(require_perm("manage_backups"))) -> dict[str, str]:
    bkp = create_backup()
    get_services()["db"].log_audit(
        username=admin["username"],
        action="CREATE_BACKUP",
        target_type="database",
        target_id=bkp.name,
        details="Database backup created via API.",
        admin_id=admin["admin_id"],
    )
    return {"message": f"Backup created: {bkp.name}", "filename": bkp.name}


@app.post("/api/backups/restore")
def api_restore_backup(
    payload: RestorePayload,
    admin: dict[str, Any] = Depends(require_perm("manage_backups")),
) -> dict[str, str]:
    safety = restore_backup(payload.backup_path)
    get_services()["db"].log_audit(
        username=admin["username"],
        action="RESTORE_BACKUP",
        target_type="database",
        target_id=Path(payload.backup_path).name,
        details=f"Restored backup; pre-restore snapshot: {safety.name}",
        admin_id=admin["admin_id"],
    )
    return {"message": f"Restored database from {Path(payload.backup_path).name}."}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
