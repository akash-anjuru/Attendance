"""Futuristic AI dark glassmorphism styling with WCAG AA high-contrast rules."""

from __future__ import annotations

import streamlit as st

import config


def apply_custom_styles() -> None:
    """Inject futuristic AI glassmorphism CSS and high-contrast widget overrides."""
    t = config.THEME
    st.markdown(
        f"""
        <style>
        /* ---------- Global App Background & Typography ---------- */
        .stApp {{
            background:
                radial-gradient(circle at 12% 10%, rgba(59, 130, 246, 0.14), transparent 38%),
                radial-gradient(circle at 88% 15%, rgba(34, 211, 238, 0.10), transparent 36%),
                linear-gradient(180deg, {t['bg']} 0%, #050914 100%);
            color: {t['text']};
        }}

        h1, h2, h3, h4, h5, h6, p, span, label, li, td, th {{
            color: {t['text']};
        }}

        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {t['secondary']} !important;
        }}

        /* ---------- Sidebar Glassmorphism ---------- */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {t['panel']} 0%, #0A1122 100%);
            border-right: 1px solid {t['border']};
        }}
        section[data-testid="stSidebar"] * {{
            color: {t['text']};
        }}
        section[data-testid="stSidebar"] .stRadio > div {{
            gap: 6px;
        }}
        section[data-testid="stSidebar"] .stRadio label {{
            background: rgba(22, 37, 62, 0.45);
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 9px 12px;
            transition: all 0.22s ease;
        }}
        section[data-testid="stSidebar"] .stRadio label:hover {{
            border-color: {t['cyan']};
            background: rgba(34, 211, 238, 0.10);
            transform: translateX(3px);
        }}

        /* ---------- Inputs, Selects, Forms & Labels (High Contrast) ---------- */
        .stTextInput label, .stNumberInput label, .stSelectbox label,
        .stDateInput label, .stSlider label, .stFileUploader label,
        .stRadio > label, .stCheckbox label {{
            color: {t['secondary']} !important;
            font-weight: 600 !important;
        }}
        .stTextInput input, .stNumberInput input, .stDateInput input,
        .stTextArea textarea {{
            background-color: {t['input']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 8px !important;
        }}
        .stTextInput input:focus, .stNumberInput input:focus, .stTextArea textarea:focus {{
            border-color: {t['cyan']} !important;
            box-shadow: 0 0 0 1px {t['cyan']} !important;
        }}
        div[data-baseweb="select"] > div {{
            background-color: {t['input']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 8px !important;
        }}
        div[data-baseweb="select"] span, div[data-baseweb="select"] input {{
            color: {t['text']} !important;
        }}
        ul[role="listbox"], ul[role="listbox"] li {{
            background-color: {t['panel']} !important;
            color: {t['text']} !important;
        }}
        ul[role="listbox"] li:hover {{
            background-color: {t['card_solid']} !important;
        }}
        div[data-testid="stForm"] {{
            background: {t['card']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 18px;
            backdrop-filter: blur(12px);
        }}

        /* ---------- Tabs, Expanders & Buttons ---------- */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: rgba(16, 26, 46, 0.75);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid {t['border']};
        }}
        .stTabs [data-baseweb="tab"] {{
            color: {t['secondary']} !important;
            border-radius: 8px;
            font-weight: 600;
            padding: 8px 14px;
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(90deg, {t['accent']}, #2563EB) !important;
            color: #FFFFFF !important;
        }}
        div[data-testid="stExpander"] {{
            background: {t['card']};
            border: 1px solid {t['border']};
            border-radius: 12px;
        }}
        .stButton > button, .stDownloadButton > button {{
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid {t['border']};
            background-color: {t['card_solid']};
            color: {t['text']} !important;
            transition: all 0.2s ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: {t['cyan']};
            box-shadow: 0 0 14px rgba(34, 211, 238, 0.25);
            transform: translateY(-1px);
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, {t['accent']} 0%, #0284C7 100%) !important;
            border: 1px solid rgba(34, 211, 238, 0.45) !important;
            color: #FFFFFF !important;
        }}

        /* ---------- Metrics & Tables ---------- */
        div[data-testid="stMetric"] {{
            background: {t['card']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 12px 16px;
            backdrop-filter: blur(10px);
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {t['muted']} !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stMetricValue"] {{
            color: {t['text']} !important;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid {t['border']};
            border-radius: 12px;
            overflow: hidden;
        }}

        /* ---------- Glassmorphism KPI Cards & Page Banners ---------- */
        @keyframes kpiFadeUp {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        .kpi-card {{
            background: {t['card']};
            backdrop-filter: blur(14px);
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 16px 18px;
            margin-bottom: 10px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.32);
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
            animation: kpiFadeUp 0.42s ease-out both;
        }}
        .kpi-card:hover {{
            transform: translateY(-3px);
            border-color: {t['cyan']};
            box-shadow: 0 10px 28px rgba(34, 211, 238, 0.16);
        }}
        .kpi-label {{
            color: {t['muted']};
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .kpi-value {{
            color: {t['text']};
            font-size: 1.95rem;
            font-weight: 800;
            margin-top: 6px;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-sub {{
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 8px;
        }}

        .page-banner {{
            background: linear-gradient(120deg, rgba(16, 26, 46, 0.92), rgba(22, 37, 62, 0.88));
            backdrop-filter: blur(14px);
            border: 1px solid {t['border']};
            border-left: 4px solid {t['cyan']};
            border-radius: 14px;
            padding: 16px 22px;
            margin-bottom: 18px;
            box-shadow: 0 8px 26px rgba(0, 0, 0, 0.28);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
            flex-wrap: wrap;
        }}
        .page-banner h2 {{
            margin: 0;
            font-size: 1.48rem;
            font-weight: 700;
            color: {t['text']};
            letter-spacing: 0.01em;
        }}
        .page-banner p {{
            margin: 4px 0 0 0;
            color: {t['secondary']};
            font-size: 0.92rem;
        }}

        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            background: rgba(16, 26, 46, 0.9);
            border: 1px solid {t['border']};
            color: {t['text']};
        }}
        .status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }}

        /* ---------- Futuristic Camera Container & Scanning Border ---------- */
        @keyframes scanGlow {{
            0%, 100% {{ box-shadow: 0 0 18px rgba(34, 211, 238, 0.22), inset 0 0 14px rgba(34, 211, 238, 0.08); }}
            50% {{ box-shadow: 0 0 32px rgba(34, 211, 238, 0.45), inset 0 0 22px rgba(59, 130, 246, 0.16); }}
        }}
        @keyframes verifiedPulse {{
            0%, 100% {{ box-shadow: 0 0 18px rgba(16, 185, 129, 0.30); }}
            50% {{ box-shadow: 0 0 36px rgba(16, 185, 129, 0.65); }}
        }}
        @keyframes alertPulse {{
            0%, 100% {{ box-shadow: 0 0 18px rgba(245, 158, 11, 0.30); }}
            50% {{ box-shadow: 0 0 34px rgba(239, 68, 68, 0.58); }}
        }}

        .cam-hud-shell {{
            background: {t['card']};
            backdrop-filter: blur(14px);
            border: 2px solid {t['border']};
            border-radius: 16px;
            padding: 12px 16px;
            margin-bottom: 12px;
            transition: border-color 0.25s ease, box-shadow 0.25s ease;
        }}
        .cam-state-idle {{ border-color: {t['border']}; }}
        .cam-state-scanning, .cam-state-detected {{
            border-color: {t['cyan']};
            animation: scanGlow 2.2s ease-in-out infinite;
        }}
        .cam-state-verified {{
            border-color: {t['success']};
            animation: verifiedPulse 1.8s ease-in-out infinite;
        }}
        .cam-state-unknown {{
            border-color: {t['warn']};
            animation: alertPulse 1.5s ease-in-out infinite;
        }}
        .cam-state-liveness_failed {{
            border-color: {t['danger']};
            animation: alertPulse 1.3s ease-in-out infinite;
        }}

        .glass-panel {{
            background: {t['card']};
            backdrop-filter: blur(14px);
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 16px 18px;
            margin-bottom: 12px;
        }}

        .notif-item {{
            background: {t['card']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 9px 12px;
            margin-bottom: 7px;
            font-size: 0.84rem;
            color: {t['text']};
        }}

        /* ---------- Reduced Motion Accessibility ---------- */
        @media (prefers-reduced-motion: reduce) {{
            .kpi-card, .cam-state-scanning, .cam-state-detected,
            .cam-state-verified, .cam-state-unknown, .cam-state-liveness_failed {{
                animation: none !important;
                transition: none !important;
            }}
            section[data-testid="stSidebar"] .stRadio label:hover,
            .kpi-card:hover, .stButton > button:hover {{
                transform: none !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
