"""Plotly chart builders styled for the futuristic AI glassmorphism dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

import config

_COLOR_MAP = {
    "Present": config.THEME["success"],
    "Late": config.THEME["warn"],
    "Absent": config.THEME["danger"],
    "Leave": config.THEME["purple"],
}


def _apply_dark_layout(fig: go.Figure, title: str) -> go.Figure:
    t = config.THEME
    fig.update_layout(
        title=dict(text=title, font=dict(color=t["text"], size=16)),
        paper_bgcolor=t["panel"],
        plot_bgcolor=t["card_solid"],
        font=dict(color=t["text"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=t["secondary"]),
        ),
        hoverlabel=dict(
            bgcolor=t["panel"],
            bordercolor=t["cyan"],
            font=dict(color=t["text"], size=12),
        ),
        margin=dict(l=32, r=20, t=58, b=38),
        xaxis=dict(
            gridcolor=t["border"],
            zeroline=False,
            tickfont=dict(color=t["secondary"]),
            title_font=dict(color=t["secondary"]),
        ),
        yaxis=dict(
            gridcolor=t["border"],
            zeroline=False,
            tickfont=dict(color=t["secondary"]),
            title_font=dict(color=t["secondary"]),
        ),
    )
    return fig


def _build_stacked_bar(df: pd.DataFrame, x_col: str, title: str, x_title: str) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        fig.add_annotation(
            text="No attendance data recorded yet",
            showarrow=False,
            font=dict(color=config.THEME["muted"], size=14),
        )
        return _apply_dark_layout(fig, title)

    for status in ("Present", "Late", "Leave", "Absent"):
        if status in df.columns:
            fig.add_trace(
                go.Bar(
                    name=status,
                    x=df[x_col],
                    y=df[status],
                    marker_color=_COLOR_MAP[status],
                )
            )
    fig.update_layout(barmode="stack", xaxis_title=x_title, yaxis_title="Students")
    return _apply_dark_layout(fig, title)


def build_daily_trend_chart(df: pd.DataFrame) -> go.Figure:
    """Create daily attendance bar chart."""
    return _build_stacked_bar(df, "date", "Daily Attendance Trend", "Date")


def build_weekly_trend_chart(df: pd.DataFrame) -> go.Figure:
    """Create weekly attendance bar chart."""
    return _build_stacked_bar(df, "week", "Weekly Attendance Analytics", "Week Starting")


def build_monthly_trend_chart(df: pd.DataFrame) -> go.Figure:
    """Create monthly attendance bar chart."""
    return _build_stacked_bar(df, "month", "Monthly Attendance Trend", "Month")


def build_department_chart(df: pd.DataFrame) -> go.Figure:
    """Create department-wise attendance percentage bar chart."""
    fig = go.Figure()
    if df.empty:
        fig.add_annotation(
            text="No department attendance data yet",
            showarrow=False,
            font=dict(color=config.THEME["muted"], size=14),
        )
        return _apply_dark_layout(fig, "Department-Wise Attendance %")

    fig.add_trace(
        go.Bar(
            x=df["department_name"],
            y=df["Attendance %"],
            marker=dict(color=config.THEME["cyan"], line=dict(color=config.THEME["accent"], width=1.2)),
            text=df["Attendance %"].apply(lambda v: f"{v:.1f}%"),
            textfont=dict(color=config.THEME["text"]),
            textposition="auto",
        )
    )
    fig.update_yaxes(range=[0, 108], title_text="Attendance %")
    fig.update_xaxes(title_text="Department")
    return _apply_dark_layout(fig, "Department-Wise Attendance %")


def build_status_breakdown_chart(kpis: dict) -> go.Figure:
    """Create today's status distribution donut chart."""
    labels = ["Present (On Time)", "Late", "Leave", "Absent"]
    on_time = max(0, int(kpis["present_today"]) - int(kpis["late_today"]))
    values = [on_time, int(kpis["late_today"]), int(kpis["leave_today"]), int(kpis["absent_today"])]
    colors = [
        config.THEME["success"],
        config.THEME["warn"],
        config.THEME["purple"],
        config.THEME["danger"],
    ]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                textfont=dict(color=config.THEME["text"]),
                marker=dict(colors=colors, line=dict(color=config.THEME["panel"], width=2)),
            )
        ]
    )
    return _apply_dark_layout(fig, f"Today's Status Distribution ({kpis['date']})")
