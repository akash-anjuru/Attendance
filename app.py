"""AI-Powered Smart Attendance Management System — Futuristic Glassmorphism UI."""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from attendance import AttendanceManager, AttendanceRules
from authentication import AuthService, has_permission
from dashboard import (
    AttendanceAnalytics,
    build_daily_trend_chart,
    build_department_chart,
    build_monthly_trend_chart,
    build_status_breakdown_chart,
    build_weekly_trend_chart,
)
from database import create_backup, initialize_database, list_backups, restore_backup
from recognition import (
    FaceDetector,
    FaceRecognizer,
    LivenessVerifier,
    ModelTrainer,
    ensure_models_available,
    get_model_status,
)
from recognition.camera_stream import CameraStream, annotate_recognition_frame
from recognition.face_capture import FaceCaptureSession
from recognition.liveness import LIVENESS_LIMITATIONS
from reports import (
    REPORT_TYPES,
    ReportGenerator,
    export_dataframe_to_excel,
    export_dataframe_to_pdf,
)
from students import StudentManager
from ui import (
    add_notification,
    apply_custom_styles,
    ensure_session_notifications,
    render_camera_status_pill,
    render_hologram_scanner,
    render_kpi_card,
    render_notification_panel,
    render_page_header,
    render_recognized_subject_card,
)

st.set_page_config(
    page_title="AI Smart Attendance Management System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_services() -> dict[str, Any]:
    """Initialize database and core service managers once per server process."""
    print(
        "\n[Smart Attendance AI] Live Frontend Preview Enabled (runOnSave=true).\n"
        "  - Normal UI edits (app.py, ui/*.py, dashboard/dashboard.py) reload automatically on save.\n"
        "  - Restart required (Ctrl+C, then 'python -m streamlit run app.py') ONLY if you edit:\n"
        "    .streamlit/config.toml, config.py, @st.cache_resource services, or backend modules.\n",
        flush=True,
    )
    db = initialize_database()
    return {
        "db": db,
        "auth": AuthService(db),
        "students": StudentManager(db),
        "attendance": AttendanceManager(db),
        "rules": AttendanceRules(db),
        "analytics": AttendanceAnalytics(db),
        "reports": ReportGenerator(db),
        "trainer": ModelTrainer(db),
    }


def _load_vision_engine(db) -> tuple[FaceDetector, FaceRecognizer]:
    """Instantiate detector and recognizer using current admin settings."""
    backend = db.get_setting("recognition_backend", "sface")
    sface_thresh = float(db.get_setting("sface_cosine_threshold", str(config.SFACE_COSINE_THRESHOLD)))
    lbph_thresh = float(db.get_setting("lbph_confidence_threshold", str(config.LBPH_CONFIDENCE_THRESHOLD)))
    detector = FaceDetector(prefer_yunet=(backend == "sface"))
    recognizer = FaceRecognizer(
        db,
        prefer_backend=backend,
        sface_threshold=sface_thresh,
        lbph_threshold=lbph_thresh,
    )
    return detector, recognizer


# =============================== Authentication ===============================
def render_login_screen(auth: AuthService, db) -> None:
    """Render futuristic glassmorphism administrator login gate."""
    institution = db.get_setting("institution_name", config.DEFAULT_INSTITUTION_NAME)
    _, col_mid, _ = st.columns([0.9, 1.35, 0.9])
    with col_mid:
        render_hologram_scanner(
            state="scanning",
            liveness_text="BIOMETRIC ACCESS CONTROL // AUTHENTICATION REQUIRED",
            height=225,
        )
        st.markdown(
            f"""
            <div class="page-banner" style="text-align:center; justify-content:center; border-left:none; border-top:3px solid {config.THEME['cyan']};">
                <div>
                    <h2>AI Smart Attendance Management System</h2>
                    <p>{institution}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("admin_login_form", clear_on_submit=False):
            username = st.text_input("Administrator Username", placeholder="Enter admin username")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Sign In to Command Center", type="primary", use_container_width=True)

            if submitted:
                user = auth.authenticate(username, password)
                if user is not None:
                    st.session_state["admin_user"] = user
                    add_notification(f"Signed in as {user['username']} ({user['role']})", "success")
                    st.rerun()
                else:
                    st.error("Invalid username, inactive account, or incorrect password.")

        st.info("Default initial account: `admin` / `Admin@123`. Change your password in Admin Settings after login.")


# =============================== 1. Dashboard =================================
def render_dashboard_page(services: dict[str, Any]) -> None:
    db = services["db"]
    analytics: AttendanceAnalytics = services["analytics"]
    render_page_header(
        "Executive AI Command Dashboard",
        "Live biometric attendance telemetry, daily/weekly/monthly trends, and department analytics.",
        badge_text="LIVE TELEMETRY",
    )

    kpis = analytics.get_dashboard_kpis()
    low_thresh = float(db.get_setting("low_attendance_threshold", str(config.DEFAULT_LOW_ATTENDANCE_PCT)))

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Registered Students",
            str(kpis["total_students"]),
            f"{kpis['enrolled_students']} face-enrolled",
            config.THEME["accent"],
        )
    with c2:
        render_kpi_card(
            "Present Today",
            str(kpis["present_today"]),
            f"{kpis['late_today']} late arrival(s)",
            config.THEME["success"],
        )
    with c3:
        absent_note = "Session ended" if kpis["sessions_ended"] else "Session in progress"
        render_kpi_card(
            "Absent Today",
            str(kpis["absent_today"]),
            absent_note,
            config.THEME["danger"],
        )
    with c4:
        render_kpi_card(
            "Entry / Exit Today",
            f"{kpis['total_entries']} / {kpis['total_exits']}",
            f"{kpis['leave_today']} on leave",
            config.THEME["cyan"],
        )
    with c5:
        render_kpi_card(
            "Attendance Rate",
            f"{kpis['overall_attendance_pct']:.1f}%",
            f"Alert threshold < {low_thresh:.0f}%",
            config.THEME["warn"],
        )

    col_a, col_b = st.columns([1.5, 1])
    with col_a:
        daily_df = analytics.get_daily_trend(days=14)
        st.plotly_chart(build_daily_trend_chart(daily_df), use_container_width=True)
    with col_b:
        st.plotly_chart(build_status_breakdown_chart(kpis), use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        weekly_df = analytics.get_weekly_trend(weeks=8)
        st.plotly_chart(build_weekly_trend_chart(weekly_df), use_container_width=True)
    with col_d:
        monthly_df = analytics.get_monthly_trend(months=6)
        st.plotly_chart(build_monthly_trend_chart(monthly_df), use_container_width=True)

    col_e, col_f = st.columns([1.1, 1.2])
    with col_e:
        dept_df = analytics.get_department_summary()
        st.plotly_chart(build_department_chart(dept_df), use_container_width=True)
    with col_f:
        st.subheader("Low Attendance Alerts")
        pct_df = analytics.get_student_percentages(low_threshold=low_thresh)
        if pct_df.empty:
            st.caption("No active students registered yet.")
        else:
            alerts_df = pct_df[pct_df["Low Alert"] == True]  # noqa: E712
            if alerts_df.empty:
                st.success(f"All students with recorded sessions meet >= {low_thresh:.0f}% attendance.")
            else:
                st.warning(f"{len(alerts_df)} student(s) below {low_thresh:.0f}% attendance threshold.")
                st.dataframe(
                    alerts_df[["Student ID", "Name", "Department", "Attendance %", "Absent"]],
                    use_container_width=True,
                    hide_index=True,
                )

    st.subheader("Live Attendance Activity")
    recent_df = analytics.get_recent_activity(limit=15)
    if recent_df.empty:
        st.info("No attendance records yet. Run Face Recognition or record manual attendance.")
    else:
        st.dataframe(recent_df, use_container_width=True, hide_index=True)


# =========================== 2. Face Recognition ==============================
def _process_recognition_frame(
    frame_bgr: np.ndarray,
    detector: FaceDetector,
    recognizer: FaceRecognizer,
    liveness_verifier: Optional[LivenessVerifier],
    attendance_mgr: AttendanceManager,
    mode: str,
    session_id: int,
    require_liveness: bool,
    camera_index: int,
    save_unknown_snapshot: bool,
    last_unknown_ts: dict[str, float],
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Run detection, recognition, liveness check, and return frame + events + HUD telemetry."""
    faces = detector.detect(frame_bgr)
    results = [recognizer.recognize(frame_bgr, f) for f in faces]

    liveness_status = None
    if liveness_verifier is not None and require_liveness:
        primary_face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3]) if faces else None
        liveness_status = liveness_verifier.process_frame(frame_bgr, primary_face)

    events: list[str] = []
    liveness_ok = True if not require_liveness else bool(liveness_status and liveness_status.verified)

    telemetry: dict[str, Any] = {
        "holo_state": "scanning" if not faces else "detected",
        "student_name": "",
        "student_id": None,
        "department": "",
        "score_text": "",
        "confidence_pct": 0.0,
        "liveness_msg": liveness_status.message if liveness_status else "Scanning facial geometry...",
        "blinks": liveness_status.blink_count if liveness_status else 0,
        "yaw_deg": liveness_status.yaw_range_deg if liveness_status else 0.0,
        "attendance_status": "",
        "attendance_mode": mode,
        "attendance_msg": "",
    }

    if liveness_status is not None and liveness_status.failed:
        telemetry["holo_state"] = "liveness_failed"

    for res in results:
        if res.metric_name == "cosine_similarity":
            conf_pct = max(0.0, min(1.0, float(res.score)))
            score_label = f"Cosine Similarity: {res.score:.3f} (threshold >= {recognizer.sface_threshold:.2f})"
        elif res.metric_name == "lbph_distance":
            conf_pct = max(0.0, min(1.0, (120.0 - float(res.score)) / 120.0))
            score_label = f"LBPH Distance: {res.score:.1f} (threshold < {recognizer.lbph_threshold:.1f})"
        else:
            conf_pct = 0.0
            score_label = "No model loaded"

        if conf_pct > telemetry["confidence_pct"]:
            telemetry["confidence_pct"] = conf_pct
            telemetry["score_text"] = score_label

        if res.recognized and res.student_id is not None:
            telemetry["student_name"] = res.full_name
            telemetry["student_id"] = res.student_id
            telemetry["department"] = res.department_name

            if not liveness_ok:
                if not (liveness_status and liveness_status.failed):
                    telemetry["holo_state"] = "detected"
                continue

            telemetry["holo_state"] = "verified"
            ok, msg, rec = attendance_mgr.mark_recognition_attendance(
                student_id=res.student_id,
                mode=mode,
                session_id=session_id,
                confidence=res.score,
                recognition_model=res.backend,
                liveness_verified=bool(liveness_status and liveness_status.verified),
                require_liveness=require_liveness,
            )
            telemetry["attendance_msg"] = msg
            telemetry["attendance_status"] = (rec or {}).get("status", "Verified")
            if ok:
                events.append(f"SUCCESS: {msg}")
                add_notification(msg, "success", show_toast=True)
            elif "already recorded" in msg.lower():
                if f"dup_{res.student_id}" not in st.session_state:
                    st.session_state[f"dup_{res.student_id}"] = True
                    add_notification(msg, "warning", show_toast=False)
                events.append(f"INFO: {msg}")
            else:
                events.append(f"WARN: {msg}")
        else:
            if not (liveness_status and liveness_status.failed):
                telemetry["holo_state"] = "unknown"
            now_ts = time.time()
            if now_ts - last_unknown_ts.get("ts", 0.0) >= 8.0:
                last_unknown_ts["ts"] = now_ts
                snap_path = ""
                if save_unknown_snapshot:
                    config.UNKNOWN_SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                    snap_file = config.UNKNOWN_SNAPSHOTS_DIR / f"unknown_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    cv2.imwrite(str(snap_file), frame_bgr)
                    snap_path = str(snap_file)
                attendance_mgr.log_unknown_face(
                    camera_index=camera_index,
                    best_score=res.score,
                    model_name=res.backend,
                    snapshot_path=snap_path,
                )
                add_notification("Unknown face detected on camera.", "warning", show_toast=False)
            events.append("ALERT: Unknown face detected (attendance not marked).")

    annotated = annotate_recognition_frame(
        frame_bgr,
        results,
        liveness=liveness_status,
        detected_faces=faces,
    )
    return annotated, events, telemetry


def _render_holo_in_slot(holo_slot, telemetry: dict[str, Any]) -> None:
    """Render 3D hologram inside a placeholder slot."""
    with holo_slot.container():
        render_hologram_scanner(
            state=telemetry["holo_state"],
            student_name=telemetry["student_name"],
            student_id=telemetry["student_id"],
            department=telemetry["department"],
            score_text=telemetry["score_text"],
            liveness_text=telemetry["liveness_msg"],
            height=340,
        )


def render_recognition_page(services: dict[str, Any], admin_user: dict[str, Any]) -> None:
    db = services["db"]
    rules: AttendanceRules = services["rules"]
    attendance_mgr: AttendanceManager = services["attendance"]
    trainer: ModelTrainer = services["trainer"]

    render_page_header(
        "3D AI Face Recognition Studio",
        "Real-time YuNet + SFace recognition (with Haar + LBPH fallback), facial landmark mesh, and 3D holographic telemetry.",
        badge_text="VISION ENGINE READY",
    )

    if not has_permission(admin_user["role"], "run_recognition"):
        st.warning("Your role (`viewer`) does not have permission to operate live attendance capture.")
        return

    detector, recognizer = _load_vision_engine(db)
    sessions = rules.list_sessions(only_active=True)
    if not sessions:
        st.error("No active attendance sessions found. Configure one in Admin Settings.")
        return

    # Top HUD Telemetry Strip
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Detector Backend", detector.active_backend.upper())
    m2.metric("Recognizer Backend", recognizer.active_backend.upper())
    m3.metric("Enrolled Gallery", f"{recognizer.enrolled_student_count} student(s)")
    thresh_txt = (
        f"Cosine >= {recognizer.sface_threshold:.2f}"
        if recognizer.active_backend == "sface"
        else f"LBPH < {recognizer.lbph_threshold:.1f}"
    )
    m4.metric("Active Threshold", thresh_txt)

    if recognizer.enrolled_student_count == 0:
        st.warning("No enrolled face embeddings/models loaded yet. Enroll a student and train the model first.")

    with st.expander("Experimental Liveness Notice & Known Limitations", expanded=False):
        st.info(LIVENESS_LIMITATIONS)

    if "recog_running" not in st.session_state:
        st.session_state["recog_running"] = False

    cam_col, hud_col = st.columns([1.65, 1.0])

    # Controls inside HUD column (top)
    with hud_col:
        st.subheader("3D Biometric Hologram")
        holo_slot = st.empty()
        subject_slot = st.empty()

        st.markdown("#### Session & Scanner Controls")
        session_map = {f"{s['name']} ({s['start_time']}–{s['end_time']})": s["session_id"] for s in sessions}
        selected_session_label = st.selectbox("Attendance Session", list(session_map.keys()))
        session_id = session_map[selected_session_label]

        mode = st.radio("Attendance Mode", ["Entry", "Exit"], horizontal=True)
        default_liveness = db.get_setting("liveness_enabled", "1") == "1"
        require_liveness = st.checkbox("Require Experimental Liveness Check", value=default_liveness)
        cam_index = int(db.get_setting("camera_index", str(config.CAMERA_INDEX)))
        save_unknown_snap = db.get_setting("save_unknown_snapshots", "0") == "1"

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Start Camera", type="primary", use_container_width=True):
                st.session_state["recog_running"] = True
        with b2:
            if st.button("Stop Camera", use_container_width=True):
                st.session_state["recog_running"] = False

        if has_permission(admin_user["role"], "train_model"):
            if st.button("Train / Rebuild Recognizer", use_container_width=True):
                with st.spinner("Extracting SFace embeddings, training LBPH fallback & evaluating..."):
                    report = trainer.train_all(actor=admin_user)
                add_notification(
                    f"Model training complete ({report['students_trained']} students, {report['total_samples']} samples).",
                    "success",
                )
                st.success(
                    f"Trained {report['students_trained']} student(s), {report['total_samples']} samples "
                    f"(SFace: {report['sface_embeddings']}, LBPH: {report['lbph_trained']})."
                )
                ev = report["evaluation"]
                if ev["holdout_accuracy_pct"] is not None:
                    st.caption(
                        f"Holdout Accuracy: **{ev['holdout_accuracy_pct']}%** "
                        f"({ev['evaluated_samples']} probes) | "
                        f"Intra: {ev['mean_intra_similarity']} vs Inter: {ev['mean_inter_similarity']}"
                    )
                else:
                    st.caption(ev["note"])

    # Camera Stage Column
    with cam_col:
        status_pill_slot = st.empty()
        border_slot = st.empty()
        frame_slot = st.empty()
        conf_bar_slot = st.empty()
        liveness_slot = st.empty()
        events_slot = st.empty()

        idle_telemetry = {
            "holo_state": "idle",
            "student_name": "",
            "student_id": None,
            "department": "",
            "score_text": f"BACKEND: {recognizer.active_backend.upper()}",
            "confidence_pct": 0.0,
            "liveness_msg": "Click Start Camera to activate real-time webcam scanning.",
        }

        if st.session_state["recog_running"]:
            stream = CameraStream(camera_index=cam_index)
            if not stream.open():
                st.session_state["recog_running"] = False
                add_notification("Camera disconnected or could not be opened.", "error")
                with status_pill_slot.container():
                    render_camera_status_pill("disconnected", f"Index {cam_index}")
                _render_holo_in_slot(holo_slot, idle_telemetry)
                st.error(
                    f"Could not open webcam at index {cam_index}. "
                    "Check camera permissions/connection or test with a photo below."
                )
            else:
                liveness_verifier = LivenessVerifier() if require_liveness else None
                last_unknown_ts: dict[str, float] = {"ts": 0.0}
                last_holo_key = None
                try:
                    for _ in range(450):
                        if not st.session_state.get("recog_running", False):
                            break
                        ok, frame = stream.read_frame(mirror=True)
                        if not ok or frame is None:
                            with status_pill_slot.container():
                                render_camera_status_pill("reconnecting")
                            liveness_slot.warning("Camera signal interrupted. Attempting reconnect...")
                            if not stream.reconnect():
                                add_notification("Camera disconnected during recognition.", "error")
                                st.session_state["recog_running"] = False
                                break
                            continue

                        annotated, events, telemetry = _process_recognition_frame(
                            frame,
                            detector,
                            recognizer,
                            liveness_verifier,
                            attendance_mgr,
                            mode,
                            session_id,
                            require_liveness,
                            cam_index,
                            save_unknown_snap,
                            last_unknown_ts,
                        )

                        with status_pill_slot.container():
                            render_camera_status_pill("scanning", f"{mode} Mode")

                        border_slot.markdown(
                            f'<div class="cam-hud-shell cam-state-{telemetry["holo_state"]}">'
                            f'<strong style="color:{config.THEME["cyan"]};">BIOMETRIC CAMERA FEED</strong>'
                            f' &nbsp;|&nbsp; <span style="color:{config.THEME["secondary"]};">'
                            f'{telemetry["liveness_msg"]}</span></div>',
                            unsafe_allow_html=True,
                        )

                        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        frame_slot.image(rgb, channels="RGB", use_container_width=True)

                        conf_bar_slot.progress(
                            telemetry["confidence_pct"],
                            text=telemetry["score_text"] or "Scanning for biometric match...",
                        )
                        liveness_slot.caption(
                            f"Liveness Telemetry — Blinks: {telemetry['blinks']} | "
                            f"Head Yaw Δ: {telemetry['yaw_deg']}° | State: {telemetry['holo_state'].upper()}"
                        )

                        # Only refresh the 3D hologram iframe when recognition state changes (preserves high FPS!)
                        holo_key = (
                            telemetry["holo_state"],
                            telemetry["student_id"],
                            telemetry["liveness_msg"],
                        )
                        if holo_key != last_holo_key:
                            last_holo_key = holo_key
                            _render_holo_in_slot(holo_slot, telemetry)
                            if telemetry["holo_state"] == "verified" and telemetry["student_id"] is not None:
                                with subject_slot.container():
                                    render_recognized_subject_card(
                                        telemetry["student_name"],
                                        telemetry["student_id"],
                                        telemetry["department"],
                                        telemetry["attendance_mode"],
                                        telemetry["attendance_status"] or "Verified",
                                        telemetry["score_text"],
                                    )
                            elif telemetry["holo_state"] in ("unknown", "liveness_failed"):
                                subject_slot.warning(
                                    "Unrecognized or unverified face — attendance will not be marked."
                                )

                        if events:
                            events_slot.info(" | ".join(events[:3]))
                        time.sleep(0.03)
                finally:
                    stream.release()
                    if liveness_verifier is not None:
                        liveness_verifier.close()
        else:
            with status_pill_slot.container():
                render_camera_status_pill("idle", f"Camera Index {cam_index}")
            border_slot.markdown(
                '<div class="cam-hud-shell cam-state-idle">'
                '<strong>CAMERA STANDBY</strong> — Click <em>Start Camera</em> to begin live AI recognition.'
                '</div>',
                unsafe_allow_html=True,
            )
            _render_holo_in_slot(holo_slot, idle_telemetry)

        with st.expander("Single-Frame Recognition Diagnostic (Photo Upload Fallback)", expanded=False):
            st.caption("Use this diagnostic only when testing without a physical webcam attached.")
            uploaded_test = st.file_uploader("Upload an image to verify YuNet/SFace matching", type=["jpg", "jpeg", "png"])
            if uploaded_test is not None:
                file_bytes = np.frombuffer(uploaded_test.read(), dtype=np.uint8)
                test_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if test_bgr is None:
                    st.error("Invalid image file.")
                else:
                    annotated, events, telemetry = _process_recognition_frame(
                        test_bgr,
                        detector,
                        recognizer,
                        None,
                        attendance_mgr,
                        mode,
                        session_id,
                        False,
                        cam_index,
                        save_unknown_snap,
                        {"ts": 0.0},
                    )
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                    _render_holo_in_slot(holo_slot, telemetry)
                    if telemetry["holo_state"] == "verified" and telemetry["student_id"] is not None:
                        with subject_slot.container():
                            render_recognized_subject_card(
                                telemetry["student_name"],
                                telemetry["student_id"],
                                telemetry["department"],
                                telemetry["attendance_mode"],
                                telemetry["attendance_status"] or "Verified",
                                telemetry["score_text"],
                            )
                    if events:
                        st.write("\n".join(f"- {e}" for e in events))
                    else:
                        st.warning("No faces detected in uploaded image.")


# =========================== 3. Student Management ============================
def render_student_page(services: dict[str, Any], admin_user: dict[str, Any]) -> None:
    db = services["db"]
    student_mgr: StudentManager = services["students"]
    trainer: ModelTrainer = services["trainer"]

    render_page_header(
        "Student & Biometric Registry",
        "Register students, inspect profiles, enforce informed consent, capture face datasets, and manage privacy.",
        badge_text="BIOMETRIC REGISTRY",
    )

    all_active = student_mgr.search_students(only_active=True)
    enrolled_cnt = sum(1 for s in all_active if s["face_enrolled"])
    consent_cnt = sum(1 for s in all_active if s["biometric_consent"])
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card("Active Students", str(len(all_active)), "Registered profiles", config.THEME["accent"])
    with s2:
        render_kpi_card("Face Enrolled", str(enrolled_cnt), "Ready for recognition", config.THEME["success"])
    with s3:
        render_kpi_card("Consent Recorded", str(consent_cnt), "Privacy verified", config.THEME["cyan"])
    with s4:
        render_kpi_card(
            "Pending Biometrics",
            str(max(0, len(all_active) - enrolled_cnt)),
            "Needs sample capture",
            config.THEME["warn"],
        )

    depts = student_mgr.list_departments()
    dept_options = {f"{d['name']} ({d['code']})": d["dept_id"] for d in depts}

    tab_dir, tab_reg, tab_enroll, tab_edit = st.tabs(
        ["Directory & Profiles", "Register Student", "Biometric Enrollment", "Edit / Delete & Privacy"]
    )

    with tab_dir:
        f1, f2, f3 = st.columns([2, 1.2, 0.8])
        with f1:
            search_q = st.text_input("Search by Student ID or Name", placeholder="e.g. 101 or Aarav")
        with f2:
            dept_filter_label = st.selectbox("Filter Department", ["All"] + list(dept_options.keys()))
            dept_filter_id = dept_options.get(dept_filter_label)
        with f3:
            only_active = st.checkbox("Active only", value=True)

        students = student_mgr.search_students(
            query=search_q,
            department_id=dept_filter_id,
            only_active=only_active,
        )
        if not students:
            st.info("No students match your search criteria.")
        else:
            df_stu = pd.DataFrame(students)[
                [
                    "student_id",
                    "full_name",
                    "department_name",
                    "academic_year",
                    "section",
                    "email",
                    "contact_number",
                    "enrollment_date",
                    "biometric_consent",
                    "face_enrolled",
                    "sample_count",
                    "embedding_count",
                ]
            ]
            df_stu.columns = [
                "ID",
                "Full Name",
                "Department",
                "Year",
                "Section",
                "Email",
                "Contact",
                "Enrolled On",
                "Consent",
                "Face Ready",
                "Samples",
                "Embeddings",
            ]
            st.dataframe(df_stu, use_container_width=True, hide_index=True)

            st.subheader("Student Profile Inspector")
            id_map = {f"{s['student_id']} — {s['full_name']}": s["student_id"] for s in students}
            sel_label = st.selectbox("Select Student to Inspect", list(id_map.keys()))
            sel_stu = student_mgr.get_student(id_map[sel_label])
            if sel_stu is not None:
                p_col, info_col = st.columns([1, 2.5])
                with p_col:
                    photo_path = sel_stu.get("profile_photo_path") or ""
                    if photo_path and Path(photo_path).exists():
                        st.image(photo_path, width=170, caption=sel_stu["full_name"])
                    else:
                        st.info("No profile photo saved.")
                with info_col:
                    st.markdown(
                        f"""
                        <div class="glass-panel">
                            <h4 style="margin:0;">{sel_stu['full_name']} <span style="color:{config.THEME['cyan']};">#{sel_stu['student_id']}</span></h4>
                            <p style="color:{config.THEME['secondary']}; margin:6px 0;">
                                <strong>Department:</strong> {sel_stu.get('department_name') or 'General'} &nbsp;|&nbsp;
                                <strong>Year / Section:</strong> {sel_stu['academic_year'] or '-'} / {sel_stu['section'] or '-'}<br/>
                                <strong>Email:</strong> {sel_stu['email'] or '-'} &nbsp;|&nbsp;
                                <strong>Contact:</strong> {sel_stu['contact_number'] or '-'}<br/>
                                <strong>Biometric Consent:</strong> {'Granted' if sel_stu['biometric_consent'] else 'Not Granted'} &nbsp;|&nbsp;
                                <strong>Face Enrolled:</strong> {'Yes' if sel_stu['face_enrolled'] else 'No'} ({sel_stu['sample_count']} samples)
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                hist = student_mgr.get_student_attendance_history(sel_stu["student_id"], limit=30)
                if hist:
                    st.dataframe(pd.DataFrame(hist), use_container_width=True, hide_index=True)
                else:
                    st.caption("No attendance records yet for this student.")

    with tab_reg:
        if not has_permission(admin_user["role"], "register_student"):
            st.warning("Permission denied: only administrators can register students.")
        else:
            with st.form("register_student_form"):
                c1, c2 = st.columns(2)
                with c1:
                    new_sid = st.text_input("Student ID (numeric)*")
                    new_name = st.text_input("Full Name*")
                    new_dept = st.selectbox("Department", list(dept_options.keys()))
                    new_year = st.text_input("Academic Year", placeholder="e.g. Final Year / 4th Year")
                with c2:
                    new_section = st.text_input("Section", placeholder="e.g. A")
                    new_email = st.text_input("Email Address", placeholder="student@college.edu")
                    new_phone = st.text_input("Contact Number", placeholder="+91 9876543210")
                    new_enroll_dt = st.date_input("Enrollment Date", value=datetime.now().date())

                profile_upload = st.file_uploader("Profile Photo (optional)", type=["jpg", "jpeg", "png"])
                consent_ok = st.checkbox(
                    "I confirm the student provided informed biometric consent for local facial attendance enrollment."
                )
                submit_reg = st.form_submit_button("Register Student", type="primary")

                if submit_reg:
                    photo_bytes = profile_upload.read() if profile_upload is not None else None
                    photo_ext = Path(profile_upload.name).suffix if profile_upload is not None else ".jpg"
                    ok, msg = student_mgr.register_student(
                        actor=admin_user,
                        student_id=new_sid,
                        full_name=new_name,
                        department_id=dept_options.get(new_dept),
                        academic_year=new_year,
                        section=new_section,
                        email=new_email,
                        contact_number=new_phone,
                        enrollment_date=new_enroll_dt.isoformat(),
                        biometric_consent=consent_ok,
                        profile_photo_bytes=photo_bytes,
                        profile_photo_ext=photo_ext,
                    )
                    if ok:
                        add_notification(msg, "success")
                        st.success(msg)
                    else:
                        st.error(msg)

    with tab_enroll:
        if not has_permission(admin_user["role"], "register_student"):
            st.warning("Permission denied: only administrators can enroll biometric face samples.")
        else:
            all_students = student_mgr.search_students(only_active=True)
            if not all_students:
                st.info("Register a student first before capturing face samples.")
            else:
                stu_map = {f"{s['student_id']} — {s['full_name']}": s for s in all_students}
                chosen_label = st.selectbox("Select Student for Face Capture", list(stu_map.keys()))
                chosen_stu = stu_map[chosen_label]

                if not chosen_stu["biometric_consent"]:
                    st.error(
                        "Biometric consent is NOT recorded for this student. "
                        "Update consent in 'Edit / Delete & Privacy' before capturing face data."
                    )
                else:
                    target_samples = int(db.get_setting("samples_needed", str(config.SAMPLES_NEEDED)))
                    cam_index = int(db.get_setting("camera_index", str(config.CAMERA_INDEX)))
                    replace_old = st.checkbox("Replace existing face samples for this student", value=True)

                    c_live, c_upload = st.columns([1.3, 1])
                    with c_live:
                        st.subheader("Live Webcam Sample Capture")
                        if st.button("Start Face Capture", type="primary"):
                            stream = CameraStream(camera_index=cam_index)
                            if not stream.open():
                                add_notification("Could not open camera for face capture.", "error")
                                st.error(f"Camera {cam_index} unavailable. You can upload photos on the right.")
                            else:
                                detector = FaceDetector(prefer_yunet=True)
                                cap_session = FaceCaptureSession(
                                    db=db,
                                    student_id=chosen_stu["student_id"],
                                    target_samples=target_samples,
                                    replace_existing=replace_old,
                                )
                                preview = st.empty()
                                prog = st.progress(0.0)
                                status_txt = st.empty()
                                try:
                                    for _ in range(400):
                                        ok, frame = stream.read_frame(mirror=True)
                                        if not ok or frame is None:
                                            continue
                                        saved, msg, _, face = cap_session.process_frame(frame, detector)
                                        disp = frame.copy()
                                        if face is not None:
                                            x, y, w, h = face.bbox
                                            box_col = (129, 185, 16) if saved else (238, 211, 34)
                                            cv2.rectangle(disp, (x, y), (x + w, y + h), box_col, 2)
                                        preview.image(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB), use_container_width=True)
                                        prog.progress(min(1.0, cap_session.captured_count / max(1, target_samples)))
                                        status_txt.info(
                                            f"{msg} | Rejected blurry/dark: {cap_session.rejected_count}"
                                        )
                                        if cap_session.captured_count >= target_samples:
                                            break
                                        time.sleep(0.03)
                                finally:
                                    stream.release()

                                if cap_session.captured_count > 0:
                                    with st.spinner("Updating face embeddings and recognizer..."):
                                        trainer.train_all(actor=admin_user)
                                    add_notification(
                                        f"Face enrollment completed for {chosen_stu['full_name']}.",
                                        "success",
                                    )
                                    st.success(f"Captured {cap_session.captured_count} samples and retrained recognizer.")

                    with c_upload:
                        st.subheader("Upload Face Photos")
                        uploads = st.file_uploader(
                            "Upload clear frontal/angled face photos",
                            type=["jpg", "jpeg", "png"],
                            accept_multiple_files=True,
                        )
                        if st.button("Process & Enroll Uploaded Photos") and uploads:
                            detector = FaceDetector(prefer_yunet=True)
                            cap_session = FaceCaptureSession(
                                db=db,
                                student_id=chosen_stu["student_id"],
                                target_samples=max(target_samples, len(uploads)),
                                replace_existing=replace_old,
                            )
                            imgs = []
                            for uf in uploads:
                                arr = np.frombuffer(uf.read(), dtype=np.uint8)
                                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                                if img is not None:
                                    imgs.append(img)
                            saved, rejected, msgs = cap_session.save_uploaded_images(imgs, detector)
                            if saved > 0:
                                trainer.train_all(actor=admin_user)
                                add_notification(
                                    f"Enrolled {saved} photo(s) for {chosen_stu['full_name']}.",
                                    "success",
                                )
                                st.success(f"Saved {saved} sample(s), rejected {rejected}.")
                            else:
                                st.error(f"All {rejected} photo(s) failed quality/detection checks.")
                            for m in msgs:
                                st.caption(f"- {m}")

    with tab_edit:
        all_students = student_mgr.search_students(only_active=False)
        if not all_students:
            st.info("No students registered.")
        else:
            stu_map = {f"{s['student_id']} — {s['full_name']}": s for s in all_students}
            sel_edit_label = st.selectbox("Select Student to Manage", list(stu_map.keys()))
            target = stu_map[sel_edit_label]

            if has_permission(admin_user["role"], "edit_student"):
                with st.form("edit_student_form"):
                    c1, c2 = st.columns(2)
                    with c1:
                        e_name = st.text_input("Full Name", value=target["full_name"])
                        dept_keys = list(dept_options.keys())
                        cur_dept_idx = 0
                        for idx, k in enumerate(dept_keys):
                            if dept_options[k] == target["department_id"]:
                                cur_dept_idx = idx
                                break
                        e_dept = st.selectbox("Department", dept_keys, index=cur_dept_idx)
                        e_year = st.text_input("Academic Year", value=target["academic_year"])
                    with c2:
                        e_sec = st.text_input("Section", value=target["section"])
                        e_email = st.text_input("Email", value=target["email"])
                        e_phone = st.text_input("Contact Number", value=target["contact_number"])

                    e_consent = st.checkbox("Biometric Consent Granted", value=bool(target["biometric_consent"]))
                    e_active = st.checkbox("Student Active", value=bool(target["is_active"]))
                    if st.form_submit_button("Save Changes", type="primary"):
                        ok, msg = student_mgr.update_student(
                            actor=admin_user,
                            student_id=target["student_id"],
                            full_name=e_name,
                            department_id=dept_options.get(e_dept),
                            academic_year=e_year,
                            section=e_sec,
                            email=e_email,
                            contact_number=e_phone,
                            biometric_consent=e_consent,
                            is_active=e_active,
                        )
                        if ok:
                            add_notification(msg, "success")
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

            st.divider()
            col_bio, col_del = st.columns(2)
            with col_bio:
                st.subheader("Biometric Privacy Removal")
                confirm_bio = st.checkbox(
                    f"Confirm deletion of face samples & embeddings only for {target['full_name']}"
                )
                if st.button("Delete Biometric Data Only", disabled=not confirm_bio):
                    ok, msg = student_mgr.delete_biometrics(admin_user, target["student_id"])
                    if ok:
                        trainer.train_all(actor=admin_user)
                        add_notification(msg, "warning")
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

            with col_del:
                st.subheader("Permanent Student Deletion")
                confirm_del = st.checkbox(
                    f"Confirm permanent deletion of {target['full_name']} (ID {target['student_id']}) & attendance history"
                )
                if st.button("Delete Student Permanently", type="primary", disabled=not confirm_del):
                    ok, msg = student_mgr.delete_student(admin_user, target["student_id"])
                    if ok:
                        trainer.train_all(actor=admin_user)
                        add_notification(msg, "warning")
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)


# ========================== 4. Attendance Management ==========================
def render_attendance_page(services: dict[str, Any], admin_user: dict[str, Any]) -> None:
    attendance_mgr: AttendanceManager = services["attendance"]
    rules: AttendanceRules = services["rules"]
    student_mgr: StudentManager = services["students"]
    analytics: AttendanceAnalytics = services["analytics"]

    render_page_header(
        "Smart Attendance Operations",
        "Monitor Entry/Exit logs, manage sessions, apply audited overrides, and finalize absent records.",
        badge_text="ATTENDANCE ENGINE",
    )

    kpis = analytics.get_dashboard_kpis()
    active_sess = rules.get_session()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Active Session", active_sess["name"] if active_sess else "None", f"Ends {active_sess['end_time']}" if active_sess else "", config.THEME["cyan"])
    with k2:
        render_kpi_card("Today's Entries", str(kpis["total_entries"]), f"{kpis['late_today']} late", config.THEME["success"])
    with k3:
        render_kpi_card("Today's Exits", str(kpis["total_exits"]), "Entry-before-Exit enforced", config.THEME["accent"])
    with k4:
        render_kpi_card("Leave / Absent", f"{kpis['leave_today']} / {kpis['absent_today']}", "Today's exceptions", config.THEME["warn"])

    tab_logs, tab_manual, tab_finalize, tab_unknown = st.tabs(
        ["Attendance History", "Manual Correction / Leave", "Session Finalization", "Unknown Face Alerts"]
    )

    depts = student_mgr.list_departments()
    dept_map = {"All": None}
    for d in depts:
        dept_map[d["name"]] = d["dept_id"]

    with tab_logs:
        f1, f2, f3, f4, f5 = st.columns(5)
        with f1:
            start_dt = st.date_input("From Date", value=datetime.now().date() - timedelta(days=7))
        with f2:
            end_dt = st.date_input("To Date", value=datetime.now().date())
        with f3:
            dept_lbl = st.selectbox("Department", list(dept_map.keys()), key="att_dept_filter")
        with f4:
            mode_lbl = st.selectbox("Mode", ["All", "Entry", "Exit", "Manual", "Leave"])
        with f5:
            status_lbl = st.selectbox("Status", ["All", "Present", "Late", "Absent", "Leave"])

        records = attendance_mgr.get_attendance_records(
            start_date=start_dt.isoformat(),
            end_date=end_dt.isoformat(),
            department_id=dept_map[dept_lbl],
            mode=mode_lbl,
            status=status_lbl,
            limit=500,
        )
        if not records:
            st.info("No attendance records found for the selected filters.")
        else:
            st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)

    with tab_manual:
        if not has_permission(admin_user["role"], "manual_override"):
            st.warning("Permission denied: manual overrides require Admin privileges.")
        else:
            students = student_mgr.search_students(only_active=True)
            sessions = rules.list_sessions(only_active=True)
            if not students:
                st.info("No active students registered.")
            else:
                stu_opts = {f"{s['student_id']} — {s['full_name']}": s["student_id"] for s in students}
                sess_opts = {s["name"]: s["session_id"] for s in sessions}
                with st.form("manual_override_form"):
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        sel_stu = st.selectbox("Student", list(stu_opts.keys()))
                        ov_date = st.date_input("Date", value=datetime.now().date())
                    with c2:
                        sel_sess = st.selectbox("Session", list(sess_opts.keys())) if sess_opts else None
                        ov_status = st.selectbox("Status", ["Present", "Late", "Leave", "Absent"])
                    with c3:
                        ov_mode = st.selectbox("Mode", ["Manual", "Entry", "Exit", "Leave"])
                        ov_time = st.text_input("Time (HH:MM:SS)", value=datetime.now().strftime("%H:%M:%S"))
                    ov_reason = st.text_input("Audit Reason*", placeholder="e.g., Medical leave / Camera maintenance")
                    if st.form_submit_button("Apply Correction", type="primary"):
                        ok, msg = attendance_mgr.manual_attendance_override(
                            actor=admin_user,
                            student_id=stu_opts[sel_stu],
                            date_str=ov_date.isoformat(),
                            status=ov_status,
                            mode=ov_mode,
                            session_id=sess_opts[sel_sess] if sel_sess else None,
                            time_str=ov_time,
                            reason=ov_reason,
                        )
                        if ok:
                            add_notification(msg, "success")
                            st.success(msg)
                        else:
                            st.error(msg)

    with tab_finalize:
        if not has_permission(admin_user["role"], "manage_attendance"):
            st.warning("Permission denied.")
        else:
            sessions = rules.list_sessions(only_active=True)
            if not sessions:
                st.info("No active sessions configured.")
            else:
                sess_opts = {f"{s['name']} (ends {s['end_time']})": s["session_id"] for s in sessions}
                c1, c2 = st.columns(2)
                with c1:
                    fin_date = st.date_input("Session Date", value=datetime.now().date(), key="fin_date")
                with c2:
                    fin_sess = st.selectbox("Session", list(sess_opts.keys()), key="fin_sess")

                st.caption("Students without Entry or Leave are marked Absent ONLY after the session end time has passed.")
                if st.button("Finalize Absent Students", type="primary"):
                    ok, msg, _ = attendance_mgr.finalize_absent_students(
                        actor=admin_user,
                        target_date=fin_date.isoformat(),
                        session_id=sess_opts[fin_sess],
                    )
                    if ok:
                        add_notification(msg, "info")
                        st.success(msg)
                    else:
                        st.warning(msg)

    with tab_unknown:
        unknowns = attendance_mgr.get_unknown_face_logs(limit=100)
        if not unknowns:
            st.info("No unknown face detections logged.")
        else:
            st.dataframe(pd.DataFrame(unknowns), use_container_width=True, hide_index=True)


# =========================== 5. Reports & Analytics ===========================
def _build_report_preview_chart(df: pd.DataFrame, report_type: str) -> Optional[go.Figure]:
    """Generate a high-contrast Plotly summary chart for the active report."""
    if df.empty:
        return None
    t = config.THEME
    fig = go.Figure()
    if "Status" in df.columns:
        counts = df["Status"].value_counts()
        colors = [
            {"Present": t["success"], "Late": t["warn"], "Absent": t["danger"], "Leave": t["purple"]}.get(k, t["cyan"])
            for k in counts.index
        ]
        fig.add_trace(go.Bar(x=list(counts.index), y=list(counts.values), marker_color=colors))
        fig.update_layout(xaxis_title="Status", yaxis_title="Records")
    elif "Attendance %" in df.columns and "Department" in df.columns:
        x_col = "Student Name" if "Student Name" in df.columns else "Department"
        fig.add_trace(go.Bar(x=df[x_col], y=df["Attendance %"], marker_color=t["cyan"]))
        fig.update_yaxes(range=[0, 108], title_text="Attendance %")
    else:
        return None

    fig.update_layout(
        title=dict(text=f"{report_type} — Visual Summary", font=dict(color=t["text"], size=15)),
        paper_bgcolor=t["panel"],
        plot_bgcolor=t["card_solid"],
        font=dict(color=t["text"]),
        margin=dict(l=30, r=20, t=50, b=35),
        xaxis=dict(gridcolor=t["border"], tickfont=dict(color=t["secondary"])),
        yaxis=dict(gridcolor=t["border"], tickfont=dict(color=t["secondary"])),
    )
    return fig


def render_reports_page(services: dict[str, Any], admin_user: dict[str, Any]) -> None:
    report_gen: ReportGenerator = services["reports"]
    student_mgr: StudentManager = services["students"]

    render_page_header(
        "Reports & Biometric-Free Analytics",
        "Generate all 9 institutional attendance reports and export to CSV, styled Excel (.xlsx), or PDF.",
        badge_text="REPORTING SUITE",
    )

    depts = student_mgr.list_departments()
    students = student_mgr.search_students(only_active=False)

    c1, c2, c3 = st.columns(3)
    with c1:
        report_type = st.selectbox("Report Type", REPORT_TYPES)
    with c2:
        start_dt = st.date_input("Start Date", value=datetime.now().date() - timedelta(days=30), key="rep_start")
    with c3:
        end_dt = st.date_input("End Date", value=datetime.now().date(), key="rep_end")

    c4, c5 = st.columns(2)
    with c4:
        dept_opts = {"All Departments": None}
        for d in depts:
            dept_opts[d["name"]] = d["dept_id"]
        sel_dept = st.selectbox("Department Filter", list(dept_opts.keys()))
    with c5:
        stu_opts = {"All Students": None}
        for s in students:
            stu_opts[f"{s['student_id']} — {s['full_name']}"] = s["student_id"]
        sel_stu = st.selectbox("Student Filter", list(stu_opts.keys()))

    df, summary = report_gen.generate(
        report_type=report_type,
        start_date=start_dt.isoformat(),
        end_date=end_dt.isoformat(),
        student_id=stu_opts[sel_stu],
        department_id=dept_opts[sel_dept],
    )

    s1, s2, s3 = st.columns(3)
    s1.metric("Institution", summary["institution_name"])
    s2.metric("Matching Rows", summary["total_rows"])
    pct_display = f"{summary['attendance_percentage']}%" if summary["attendance_percentage"] is not None else "N/A"
    s3.metric("Attendance %", pct_display)

    if df.empty:
        st.info("No records match the selected filters.")
    else:
        chart = _build_report_preview_chart(df, report_type)
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Export Report")
    slug = report_type.lower().replace(" ", "_").replace("-", "_")
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    e1, e2, e3 = st.columns(3)
    with e1:
        csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        if st.download_button(
            "Download CSV",
            data=csv_bytes,
            file_name=f"{slug}_{ts_tag}.csv",
            mime="text/csv",
            use_container_width=True,
        ):
            report_gen.export_csv(df, config.EXPORTS_DIR / f"{slug}_{ts_tag}.csv")
            add_notification("CSV report exported successfully.", "success")

    with e2:
        xlsx_path = config.EXPORTS_DIR / f"{slug}_{ts_tag}.xlsx"
        if st.button("Prepare Excel (.xlsx)", use_container_width=True):
            export_dataframe_to_excel(df, summary, xlsx_path)
            st.session_state["ready_xlsx"] = str(xlsx_path)
            add_notification("Excel report exported successfully.", "success")
        if st.session_state.get("ready_xlsx") and Path(st.session_state["ready_xlsx"]).exists():
            p_xlsx = Path(st.session_state["ready_xlsx"])
            st.download_button(
                "Download Excel (.xlsx)",
                data=p_xlsx.read_bytes(),
                file_name=p_xlsx.name,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    with e3:
        pdf_path = config.EXPORTS_DIR / f"{slug}_{ts_tag}.pdf"
        if st.button("Prepare PDF Report", use_container_width=True):
            export_dataframe_to_pdf(df, summary, pdf_path)
            st.session_state["ready_pdf"] = str(pdf_path)
            add_notification("PDF report exported successfully.", "success")
        if st.session_state.get("ready_pdf") and Path(st.session_state["ready_pdf"]).exists():
            p_pdf = Path(st.session_state["ready_pdf"])
            st.download_button(
                "Download PDF",
                data=p_pdf.read_bytes(),
                file_name=p_pdf.name,
                mime="application/pdf",
                use_container_width=True,
            )


# ============================= 6. Admin Settings ==============================
def render_settings_page(services: dict[str, Any], admin_user: dict[str, Any]) -> None:
    db = services["db"]
    auth: AuthService = services["auth"]
    rules: AttendanceRules = services["rules"]
    student_mgr: StudentManager = services["students"]

    render_page_header(
        "Admin Settings, Security & Backups",
        "Manage profile security, biometric privacy settings, session rules, models, and database backups.",
        badge_text=f"ROLE: {admin_user['role'].upper()}",
    )

    st.markdown(
        f"""
        <div class="glass-panel" style="border-left:4px solid {config.THEME['accent']};">
            <strong>Admin Profile:</strong> {admin_user['full_name']} &nbsp;|&nbsp;
            <strong>Username:</strong> <code>{admin_user['username']}</code> &nbsp;|&nbsp;
            <strong>Role:</strong> <code>{admin_user['role']}</code> &nbsp;|&nbsp;
            <strong>Last Login:</strong> {admin_user.get('last_login_at') or 'Current Session'}
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_cfg, tab_sess, tab_models, tab_bkp, tab_sec = st.tabs(
        ["General & Privacy", "Sessions & Rules", "AI Models", "Backup & Restore", "Authentication & Audit"]
    )

    with tab_cfg:
        if not has_permission(admin_user["role"], "manage_settings"):
            st.warning("Permission denied.")
        else:
            settings = db.get_all_settings()
            with st.form("system_settings_form"):
                inst_name = st.text_input("Institution / Department Name", value=settings.get("institution_name", config.DEFAULT_INSTITUTION_NAME))
                c1, c2 = st.columns(2)
                with c1:
                    backend = st.selectbox(
                        "Preferred Recognition Backend",
                        ["sface", "lbph"],
                        index=0 if settings.get("recognition_backend", "sface") == "sface" else 1,
                    )
                    sface_th = st.slider(
                        "SFace Cosine Threshold (higher = stricter)",
                        0.25,
                        0.75,
                        float(settings.get("sface_cosine_threshold", config.SFACE_COSINE_THRESHOLD)),
                        0.01,
                    )
                    lbph_th = st.slider(
                        "LBPH Fallback Distance Threshold (lower = stricter)",
                        30.0,
                        100.0,
                        float(settings.get("lbph_confidence_threshold", config.LBPH_CONFIDENCE_THRESHOLD)),
                        1.0,
                    )
                with c2:
                    cam_idx = st.number_input("Camera Index", min_value=0, max_value=10, value=int(settings.get("camera_index", 0)))
                    samples_n = st.number_input("Enrollment Samples Needed", min_value=5, max_value=50, value=int(settings.get("samples_needed", config.SAMPLES_NEEDED)))
                    low_pct = st.slider(
                        "Low Attendance Alert Threshold (%)",
                        50.0,
                        95.0,
                        float(settings.get("low_attendance_threshold", config.DEFAULT_LOW_ATTENDANCE_PCT)),
                        1.0,
                    )

                liveness_on = st.checkbox("Enable Experimental Liveness by Default", value=settings.get("liveness_enabled", "1") == "1")
                save_unk = st.checkbox("Save Unknown Face Snapshots Locally (off by default for privacy)", value=settings.get("save_unknown_snapshots", "0") == "1")

                if st.form_submit_button("Save Settings", type="primary"):
                    db.set_setting("institution_name", inst_name.strip())
                    db.set_setting("recognition_backend", backend)
                    db.set_setting("sface_cosine_threshold", f"{sface_th:.2f}")
                    db.set_setting("lbph_confidence_threshold", f"{lbph_th:.1f}")
                    db.set_setting("camera_index", str(int(cam_idx)))
                    db.set_setting("samples_needed", str(int(samples_n)))
                    db.set_setting("low_attendance_threshold", f"{low_pct:.1f}")
                    db.set_setting("liveness_enabled", "1" if liveness_on else "0")
                    db.set_setting("save_unknown_snapshots", "1" if save_unk else "0")
                    db.log_audit(
                        username=admin_user["username"],
                        action="UPDATE_SETTINGS",
                        target_type="app_settings",
                        details=f"backend={backend}, sface={sface_th:.2f}, liveness={liveness_on}",
                        admin_id=admin_user["admin_id"],
                    )
                    add_notification("System settings updated.", "success")
                    st.success("Settings saved.")

            st.divider()
            st.subheader("Add Department")
            with st.form("add_dept_form"):
                dc1, dc2 = st.columns(2)
                d_code = dc1.text_input("Department Code", placeholder="e.g. AI")
                d_name = dc2.text_input("Department Name", placeholder="e.g. Artificial Intelligence")
                if st.form_submit_button("Add Department"):
                    ok, msg = student_mgr.create_department(admin_user, d_code, d_name)
                    if ok:
                        add_notification(msg, "success")
                        st.success(msg)
                    else:
                        st.error(msg)

    with tab_sess:
        sessions = rules.list_sessions(only_active=False)
        if sessions:
            st.dataframe(pd.DataFrame(sessions), use_container_width=True, hide_index=True)

        if has_permission(admin_user["role"], "manage_settings"):
            st.subheader("Create / Update Attendance Session")
            sess_choices = {"+ Create New Session": None}
            for s in sessions:
                sess_choices[f"Edit: {s['name']}"] = s
            sel_s_lbl = st.selectbox("Action", list(sess_choices.keys()))
            cur_s = sess_choices[sel_s_lbl]

            with st.form("session_rule_form"):
                s_name = st.text_input("Session Name", value=cur_s["name"] if cur_s else "")
                c1, c2, c3 = st.columns(3)
                s_start = c1.text_input("Start Time (HH:MM:SS)", value=cur_s["start_time"] if cur_s else "09:00:00")
                s_late = c2.text_input("Late Cutoff (HH:MM:SS)", value=cur_s["late_cutoff_time"] if cur_s else "09:15:00")
                s_end = c3.text_input("End Time (HH:MM:SS)", value=cur_s["end_time"] if cur_s else "17:00:00")
                req_entry = st.checkbox("Require Entry before Exit", value=bool(cur_s["require_entry_before_exit"]) if cur_s else True)
                s_active = st.checkbox("Session Active", value=bool(cur_s["is_active"]) if cur_s else True)
                if st.form_submit_button("Save Session", type="primary"):
                    ok, msg = rules.save_session(
                        actor=admin_user,
                        name=s_name,
                        start_time=s_start,
                        late_cutoff_time=s_late,
                        end_time=s_end,
                        require_entry_before_exit=req_entry,
                        session_id=cur_s["session_id"] if cur_s else None,
                        is_active=s_active,
                    )
                    if ok:
                        add_notification(msg, "success")
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

    with tab_models:
        st.subheader("Open-Source Pretrained Models & Licenses")
        st.dataframe(pd.DataFrame(get_model_status()), use_container_width=True, hide_index=True)
        if has_permission(admin_user["role"], "manage_settings"):
            if st.button("Download / Verify Missing Models", type="primary"):
                with st.spinner("Checking/downloading YuNet, SFace, and MediaPipe FaceLandmarker..."):
                    res = ensure_models_available()
                for key, (ok, msg) in res.items():
                    if ok:
                        st.success(f"{key}: {msg}")
                    else:
                        st.error(f"{key}: {msg}")

    with tab_bkp:
        if not has_permission(admin_user["role"], "manage_backups"):
            st.warning("Permission denied.")
        else:
            if st.button("Create Database Backup Now", type="primary"):
                bkp_path = create_backup()
                db.log_audit(
                    username=admin_user["username"],
                    action="CREATE_BACKUP",
                    target_type="database",
                    target_id=bkp_path.name,
                    details="Manual SQLite backup created.",
                    admin_id=admin_user["admin_id"],
                )
                add_notification(f"Backup created: {bkp_path.name}", "success")
                st.success(f"Backup saved: `{bkp_path.name}`")

            backups = list_backups()
            if not backups:
                st.info("No database backups yet.")
            else:
                st.dataframe(pd.DataFrame(backups), use_container_width=True, hide_index=True)
                bkp_map = {b["filename"]: b["path"] for b in backups}
                sel_bkp = st.selectbox("Select Backup to Restore", list(bkp_map.keys()))
                confirm_res = st.checkbox("Confirm database restore (creates an automatic pre-restore backup first)")
                if st.button("Restore Selected Backup", disabled=not confirm_res):
                    safety = restore_backup(bkp_map[sel_bkp])
                    db.log_audit(
                        username=admin_user["username"],
                        action="RESTORE_BACKUP",
                        target_type="database",
                        target_id=sel_bkp,
                        details=f"Restored backup; pre-restore snapshot: {safety.name}",
                        admin_id=admin_user["admin_id"],
                    )
                    add_notification(f"Restored database from {sel_bkp}.", "warning")
                    st.success(f"Database restored from `{sel_bkp}`.")

    with tab_sec:
        st.subheader("Change Your Password")
        with st.form("change_pw_form"):
            cur_pw = st.text_input("Current Password", type="password")
            new_pw = st.text_input("New Password (min 8 chars, upper/lower/digit)", type="password")
            conf_pw = st.text_input("Confirm New Password", type="password")
            if st.form_submit_button("Update Password", type="primary"):
                if new_pw != conf_pw:
                    st.error("New passwords do not match.")
                else:
                    ok, msg = auth.change_password(admin_user["admin_id"], cur_pw, new_pw)
                    if ok:
                        add_notification(msg, "success")
                        st.success(msg)
                    else:
                        st.error(msg)

        if has_permission(admin_user["role"], "manage_admins"):
            st.divider()
            st.subheader("Administrator Accounts")
            st.dataframe(pd.DataFrame(auth.list_admins()), use_container_width=True, hide_index=True)
            with st.form("create_admin_form"):
                c1, c2, c3, c4 = st.columns(4)
                u_name = c1.text_input("Username")
                u_full = c2.text_input("Full Name")
                u_role = c3.selectbox("Role", ["admin", "operator", "viewer", "super_admin"])
                u_pw = c4.text_input("Initial Password", type="password")
                if st.form_submit_button("Create Account"):
                    ok, msg = auth.create_admin(admin_user, u_name, u_full, u_pw, u_role)
                    if ok:
                        add_notification(msg, "success")
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

        if has_permission(admin_user["role"], "view_audit_logs"):
            st.divider()
            st.subheader("Security & Administrative Audit Logs")
            logs = auth.get_audit_logs(limit=150)
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)


# ============================== 7. About Project ==============================
def render_about_page() -> None:
    render_page_header(
        "About Project & Biometric Privacy",
        "AI-Powered Smart Attendance Management System — Architecture, Licenses & Limitations",
        badge_text="DOCUMENTATION",
    )
    st.markdown(
        """
### System Architecture
- **Frontend & 3D AI Experience**: Streamlit dark glassmorphism UI, custom HTML5 Canvas 3D holographic wireframe scanner, Plotly interactive charts, Pandas analytics.
- **Computer Vision**: OpenCV **YuNet** (MIT License) for face detection, **SFace** (Apache 2.0) 128-D cosine-similarity embeddings for face recognition, with automatic **Haar Cascade + LBPH** fallback.
- **Experimental Liveness**: MediaPipe **Face Landmarker** (Apache 2.0) Eye Aspect Ratio blink check, head yaw tracking, and frame-to-frame static presentation variance checks.
- **Database & Security**: Relational SQLite schema (`WAL` + foreign keys + automated online backups) with **Argon2id** password hashing, role-based access control, and full audit logging.
- **Reporting**: 9 structured attendance reports exportable to CSV, styled Excel (`.xlsx`), and institutional PDF (ReportLab).

### Biometric Privacy & Retention Policy
1. **Informed Consent**: Face enrollment requires an explicit biometric consent flag per student.
2. **Local-Only Processing**: All face images and 128-D embeddings stay strictly on the local machine; no cloud face APIs are used.
3. **Biometric Erasure**: Administrators can purge a student's biometric dataset & embeddings independently or cascade-delete all data.
4. **Report Minimization**: Exported CSV, Excel, and PDF reports exclude biometric images and embeddings.

### Honest Technical Limitations
- **Liveness**: """ + LIVENESS_LIMITATIONS + """
- **Recognition Accuracy**: Performance depends on webcam resolution, lighting uniformity, and enrollment sample diversity. No biometric classifier is 100% accurate.
        """
    )


# =================================== Main =====================================
def main() -> None:
    apply_custom_styles()
    ensure_session_notifications()
    services = get_services()
    db = services["db"]
    auth: AuthService = services["auth"]

    admin_user = st.session_state.get("admin_user")
    if admin_user is None:
        render_login_screen(auth, db)
        return

    with st.sidebar:
        if config.LOGO_PATH.exists():
            st.image(str(config.LOGO_PATH), width=68)
        st.markdown("### Smart Attendance AI")
        st.caption(f"Signed in: **{admin_user['full_name']}** (`{admin_user['role']}`)")

        page = st.radio(
            "Navigation",
            [
                "Dashboard",
                "Face Recognition",
                "Student Management",
                "Attendance Management",
                "Reports & Analytics",
                "Admin Settings",
                "About Project",
            ],
            label_visibility="collapsed",
        )
        st.divider()

    render_notification_panel()

    with st.sidebar:
        if st.button("Logout", use_container_width=True):
            auth.logout(admin_user)
            st.session_state["recog_running"] = False
            st.session_state["admin_user"] = None
            st.rerun()

    if page == "Dashboard":
        render_dashboard_page(services)
    elif page == "Face Recognition":
        render_recognition_page(services, admin_user)
    elif page == "Student Management":
        render_student_page(services, admin_user)
    elif page == "Attendance Management":
        render_attendance_page(services, admin_user)
    elif page == "Reports & Analytics":
        render_reports_page(services, admin_user)
    elif page == "Admin Settings":
        render_settings_page(services, admin_user)
    else:
        render_about_page()


if __name__ == "__main__":
    main()
