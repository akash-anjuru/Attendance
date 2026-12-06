"""Dashboard analytics and Plotly visualizations package."""

from dashboard.analytics import AttendanceAnalytics
from dashboard.dashboard import (
    build_daily_trend_chart,
    build_department_chart,
    build_monthly_trend_chart,
    build_status_breakdown_chart,
    build_weekly_trend_chart,
)

__all__ = [
    "AttendanceAnalytics",
    "build_daily_trend_chart",
    "build_department_chart",
    "build_monthly_trend_chart",
    "build_status_breakdown_chart",
    "build_weekly_trend_chart",
]
