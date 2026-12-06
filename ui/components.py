"""Reusable futuristic glassmorphism UI components and notification center."""

from __future__ import annotations

from datetime import datetime
from html import escape

import streamlit as st

import config

_LEVEL_COLORS = {
    "success": config.THEME["success"],
    "info": config.THEME["cyan"],
    "warning": config.THEME["warn"],
    "error": config.THEME["danger"],
}

_LEVEL_ICONS = {
    "success": "✅",
    "info": "💠",
    "warning": "⚠️",
    "error": "🚨",
}


def ensure_session_notifications() -> None:
    """Initialize the session notification history list."""
    if "notifications" not in st.session_state:
        st.session_state["notifications"] = []


def add_notification(message: str, level: str = "info", show_toast: bool = True) -> None:
    """Push a local in-app notification to the notification feed and optional toast."""
    ensure_session_notifications()
    ts = datetime.now().strftime("%H:%M:%S")
    entry = {"time": ts, "level": level, "message": message}
    st.session_state["notifications"].insert(0, entry)
    st.session_state["notifications"] = st.session_state["notifications"][:25]
    if show_toast:
        st.toast(message, icon=_LEVEL_ICONS.get(level, "💠"))


def render_page_header(title: str, subtitle: str, badge_text: str = "SYSTEM ONLINE") -> None:
    """Render a futuristic glassmorphism page banner with live status pill."""
    t = config.THEME
    st.markdown(
        f"""
        <div class="page-banner">
            <div>
                <h2>{escape(title)}</h2>
                <p>{escape(subtitle)}</p>
            </div>
            <span class="status-pill" style="border-color: {t['cyan']};">
                <span class="status-dot" style="background: {t['success']}; box-shadow: 0 0 8px {t['success']};"></span>
                {escape(badge_text)}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "", accent_color: str | None = None) -> None:
    """Render a dark glassmorphism dashboard metric card with hover glow."""
    color = accent_color or config.THEME["cyan"]
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid {color};">
            <div class="kpi-label">{escape(label)}</div>
            <div class="kpi-value">{escape(str(value))}</div>
            <div class="kpi-sub" style="color: {color};">{escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_camera_status_pill(status: str, detail: str = "") -> None:
    """Render a glowing camera status indicator badge."""
    t = config.THEME
    palette = {
        "connected": (t["success"], "CAMERA ONLINE"),
        "scanning": (t["cyan"], "SCANNING STREAM"),
        "reconnecting": (t["warn"], "RECONNECTING"),
        "disconnected": (t["danger"], "CAMERA OFFLINE"),
        "idle": (t["muted"], "CAMERA STANDBY"),
    }
    color, label = palette.get(status, (t["muted"], status.upper()))
    extra = f" — {detail}" if detail else ""
    st.markdown(
        f"""
        <span class="status-pill" style="border-color: {color}; margin-bottom: 8px;">
            <span class="status-dot" style="background: {color}; box-shadow: 0 0 8px {color};"></span>
            {escape(label + extra)}
        </span>
        """,
        unsafe_allow_html=True,
    )


def render_recognized_subject_card(
    student_name: str,
    student_id: int,
    department: str,
    mode: str,
    status: str,
    score_label: str,
) -> None:
    """Render a sleek dark-glass confirmation card for the recognized student."""
    t = config.THEME
    st.markdown(
        f"""
        <div class="glass-panel" style="border-left: 4px solid {t['success']};">
            <div style="font-size:0.75rem; font-weight:700; color:{t['success']}; letter-spacing:0.08em;">
                VERIFIED STUDENT PROFILE
            </div>
            <div style="font-size:1.15rem; font-weight:700; color:{t['text']}; margin-top:4px;">
                {escape(student_name)} &nbsp;<span style="color:{t['cyan']};">#{student_id}</span>
            </div>
            <div style="font-size:0.86rem; color:{t['secondary']}; margin-top:4px;">
                Department: <strong>{escape(department or 'General')}</strong> &nbsp;|&nbsp;
                Mode: <strong>{escape(mode)}</strong> &nbsp;|&nbsp;
                Status: <strong>{escape(status)}</strong>
            </div>
            <div style="font-size:0.80rem; color:{t['muted']}; margin-top:4px;">
                {escape(score_label)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notification_panel() -> None:
    """Render recent local notifications inside the sidebar."""
    ensure_session_notifications()
    items = st.session_state["notifications"]
    with st.sidebar.expander(f"Notifications ({len(items)})", expanded=False):
        if not items:
            st.caption("No notifications yet.")
            return
        if st.button("Clear Notifications", use_container_width=True, key="clear_notifs_btn"):
            st.session_state["notifications"] = []
            st.rerun()
        for item in items[:8]:
            color = _LEVEL_COLORS.get(item["level"], config.THEME["cyan"])
            icon = _LEVEL_ICONS.get(item["level"], "💠")
            st.markdown(
                f"""
                <div class="notif-item" style="border-left: 3px solid {color};">
                    <strong>{icon} {escape(item['time'])}</strong><br/>
                    <span>{escape(item['message'])}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
