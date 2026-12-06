"""Lightweight pure-Python tabular container replacing heavy pandas runtime dependency."""

from __future__ import annotations

import csv
import io
from typing import Any, Iterator


class _RowProxy:
    """Row adapter providing .tolist() and dict-like item access."""

    def __init__(self, columns: list[str], data: dict[str, Any]) -> None:
        self._columns = columns
        self._data = data

    def tolist(self) -> list[Any]:
        return [self._data.get(c) for c in self._columns]

    def __getitem__(self, key: str) -> Any:
        return self._data[key]


class _ColumnProxy:
    """Column adapter providing .tolist()."""

    def __init__(self, values: list[Any]) -> None:
        self._values = values

    def tolist(self) -> list[Any]:
        return list(self._values)


class TableFrame:
    """Zero-dependency tabular wrapper compatible with analytics, CSV, Excel, and PDF exporters."""

    def __init__(self, rows: list[dict[str, Any]] | None = None, columns: list[str] | None = None) -> None:
        self._rows: list[dict[str, Any]] = [dict(r) for r in (rows or [])]
        if columns is not None:
            self.columns: list[str] = list(columns)
        elif self._rows:
            self.columns = list(self._rows[0].keys())
        else:
            self.columns = []

    @property
    def empty(self) -> bool:
        return len(self._rows) == 0

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, col: str) -> _ColumnProxy:
        return _ColumnProxy([r.get(col) for r in self._rows])

    def iterrows(self) -> Iterator[tuple[int, _RowProxy]]:
        for idx, row in enumerate(self._rows):
            yield idx, _RowProxy(self.columns, row)

    def to_records(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows]

    def to_csv_bytes(self) -> bytes:
        buf = io.StringIO()
        writer = csv.writer(buf)
        if self.columns:
            writer.writerow(self.columns)
            for row in self._rows:
                writer.writerow([row.get(c, "") for c in self.columns])
        return buf.getvalue().encode("utf-8-sig")
