"""Styled Excel (.xlsx) report exporter using OpenPyXL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def export_dataframe_to_excel(
    df: pd.DataFrame,
    summary: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Export report summary and records to a formatted Excel workbook."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    ws_data = wb.active
    ws_data.title = "Report Data"

    header_fill = PatternFill(start_color="131C2E", end_color="131C2E", fill_type="solid")
    accent_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    zebra_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    thin_border = Border(
        left=Side(style="thin", color="CBD5E1"),
        right=Side(style="thin", color="CBD5E1"),
        top=Side(style="thin", color="CBD5E1"),
        bottom=Side(style="thin", color="CBD5E1"),
    )

    # Title banner
    col_count = max(len(df.columns), 4)
    ws_data.merge_cells(start_row=1, start_column=1, end_row=1, end_column=col_count)
    ws_data.cell(1, 1, summary.get("institution_name", "Smart Attendance System")).font = Font(
        bold=True, size=14, color="FFFFFF"
    )
    ws_data.cell(1, 1).fill = header_fill
    ws_data.cell(1, 1).alignment = Alignment(horizontal="center", vertical="center")
    ws_data.row_dimensions[1].height = 28

    ws_data.merge_cells(start_row=2, start_column=1, end_row=2, end_column=col_count)
    subtitle = f"{summary.get('report_title', 'Attendance Report')}  |  Range: {summary.get('date_range', '')}"
    ws_data.cell(2, 1, subtitle).font = Font(bold=True, size=11, color="1E293B")
    ws_data.cell(2, 1).alignment = Alignment(horizontal="center", vertical="center")
    ws_data.row_dimensions[2].height = 22

    start_row = 4
    if df.empty:
        ws_data.cell(start_row, 1, "No records matched the selected filters.")
    else:
        for col_idx, col_name in enumerate(df.columns, start=1):
            cell = ws_data.cell(start_row, col_idx, str(col_name))
            cell.font = Font(bold=True, color="FFFFFF", size=11)
            cell.fill = accent_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = thin_border
        ws_data.row_dimensions[start_row].height = 24

        for row_offset, (_, row) in enumerate(df.iterrows(), start=1):
            r_idx = start_row + row_offset
            for col_idx, val in enumerate(row.tolist(), start=1):
                cell = ws_data.cell(r_idx, col_idx, val)
                cell.border = thin_border
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if row_offset % 2 == 0:
                    cell.fill = zebra_fill

        # Auto-fit column widths
        for col_idx, col_name in enumerate(df.columns, start=1):
            max_len = len(str(col_name))
            for val in df[col_name].tolist():
                max_len = max(max_len, len(str(val)))
            ws_data.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 5, 42)

    # Summary sheet
    ws_sum = wb.create_sheet("Summary")
    ws_sum.cell(1, 1, "Metric").font = Font(bold=True, color="FFFFFF")
    ws_sum.cell(1, 2, "Value").font = Font(bold=True, color="FFFFFF")
    ws_sum.cell(1, 1).fill = header_fill
    ws_sum.cell(1, 2).fill = header_fill

    summary_rows = [
        ("Institution", summary.get("institution_name", "")),
        ("Report Title", summary.get("report_title", "")),
        ("Date Range", summary.get("date_range", "")),
        ("Generated At", summary.get("generated_at", "")),
        ("Total Records", summary.get("total_rows", 0)),
    ]
    if summary.get("present_count") is not None:
        summary_rows.append(("Present Count", summary["present_count"]))
    if summary.get("late_count") is not None:
        summary_rows.append(("Late Count", summary["late_count"]))
    if summary.get("absent_count") is not None:
        summary_rows.append(("Absent Count", summary["absent_count"]))
    if summary.get("attendance_percentage") is not None:
        summary_rows.append(("Attendance Percentage", f"{summary['attendance_percentage']}%"))

    for idx, (k, v) in enumerate(summary_rows, start=2):
        ws_sum.cell(idx, 1, k).border = thin_border
        ws_sum.cell(idx, 2, v).border = thin_border
    ws_sum.column_dimensions["A"].width = 26
    ws_sum.column_dimensions["B"].width = 40

    wb.save(str(out))
    return out
