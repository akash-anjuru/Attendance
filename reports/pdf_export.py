"""Institutional PDF report exporter built with ReportLab."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def export_dataframe_to_pdf(
    df: pd.DataFrame,
    summary: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Generate a formatted landscape PDF attendance report."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=landscape(A4),
        leftMargin=1.2 * cm,
        rightMargin=1.2 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "InstTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#0B1220"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "ReportSub",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1D4ED8"),
        spaceAfter=8,
    )
    meta_style = ParagraphStyle(
        "Meta",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#334155"),
        spaceAfter=10,
    )

    story = [
        Paragraph(str(summary.get("institution_name", "Smart Attendance Management System")), title_style),
        Paragraph(str(summary.get("report_title", "Attendance Report")), sub_style),
        Paragraph(
            f"<b>Date Range:</b> {summary.get('date_range', '')} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Generated:</b> {summary.get('generated_at', '')} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Records:</b> {summary.get('total_rows', 0)}",
            meta_style,
        ),
    ]

    summary_parts = []
    if summary.get("present_count") is not None:
        summary_parts.append(f"Present: {summary['present_count']}")
    if summary.get("late_count") is not None:
        summary_parts.append(f"Late: {summary['late_count']}")
    if summary.get("absent_count") is not None:
        summary_parts.append(f"Absent: {summary['absent_count']}")
    if summary.get("attendance_percentage") is not None:
        summary_parts.append(f"Attendance %: {summary['attendance_percentage']}%")

    if summary_parts:
        story.append(Paragraph("<b>Summary:</b> " + " &nbsp;|&nbsp; ".join(summary_parts), meta_style))

    story.append(Spacer(1, 0.25 * cm))

    if df.empty:
        story.append(Paragraph("No attendance records matched the selected filters.", styles["Normal"]))
    else:
        cell_style = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=8, leading=10)
        head_style = ParagraphStyle(
            "Head",
            parent=styles["Normal"],
            fontSize=8.5,
            leading=10,
            textColor=colors.white,
            fontName="Helvetica-Bold",
        )

        headers = [Paragraph(str(col), head_style) for col in df.columns]
        table_data = [headers]
        for _, row in df.iterrows():
            table_data.append([Paragraph(str(val), cell_style) for val in row.tolist()])

        avail_width = landscape(A4)[0] - 2.4 * cm
        col_width = avail_width / max(len(df.columns), 1)
        table = Table(table_data, colWidths=[col_width] * len(df.columns), repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#131C2E")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(table)

    doc.build(story)
    return out
