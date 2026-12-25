"""Deterministic Excel exporter and tamper-evident audit bundle generator.

Non-negotiable guardrails enforced here:
1. Pre-export source re-hashing: every original source file used to generate
   the preview is re-hashed before export. If any file changed or disappeared,
   export is refused with ``SourceHashMismatchError`` (HTTP 409).
2. Exact-value Excel formula protection: risky string cells (starting with
   ``=``, ``+``, ``-``, ``@``, or leading whitespace/tab/CR/LF followed by
   those characters) are written as text (``data_type = 's'``,
   ``number_format = '@'``) with Excel's ``quotePrefix = True`` style. The
   stored string value stays 100% exact (no literal ``'`` prepended), zero
   ``<f>`` formula XML tags are emitted, and numeric columns (including
   negative numbers like ``-42.5``) remain true Excel numbers.
3. Leading-zero & long-ID preservation: string and ID/phone/code/account
   columns are explicitly forced to text (``data_type = 's'``, ``'@'``).
4. Complete audit bundle: writes ``output.xlsx``, exact ``transform.py``,
   and ``audit.json`` (with output hashes, input SHA-256 hashes, stats,
   acknowledged warnings, and ``formula_cells_protected`` — zero secrets).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol, Sequence

import openpyxl
import pandas as pd
from openpyxl.styles import Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from app._version import VERSION
from app.agent.models import (
    AuditBundle,
    AuditInputEntry,
    ExportResult,
    PreviewRecord,
    RunRecord,
    StyleSpec,
)
from app.agent.profiler import (
    _LEADING_ZERO_CODE_RE,
    _LONG_DIGITS_RE,
    _is_id_like_column_name,
)
from app.agent.tools_local import compute_sha256, verify_staged_inputs_unchanged
from app.security import contains_any_secret

_FORMULA_TRIGGER_CHARS = frozenset({"=", "+", "-", "@"})
_ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")

_HEADER_FILL = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
_HEADER_FONT = Font(bold=True, color="1F2937")
_HEADER_BORDER = Border(bottom=Side(style="thin", color="CBD5E1"))


class ExportError(RuntimeError):
    """Base error for deterministic export failures."""


class SourceHashMismatchError(ExportError):
    """Raised when any source file changed or vanished since preview creation."""

    def __init__(self, drifts: Sequence[str]) -> None:
        self.drifts = list(drifts)
        super().__init__(
            "Export refused because source file(s) changed since preview:\n"
            + "\n".join(f"- {d}" for d in self.drifts)
        )


class StagingArtifactMissingError(ExportError):
    """Raised when the staged preview Parquet file cannot be found."""


class ExportSink(Protocol):
    """Pluggable export sink interface (Excel now, DatabaseExportSink in Phase 4)."""

    def export(
        self,
        preview: PreviewRecord,
        run: RunRecord,
        output_dir: Path,
        *,
        slug: str | None = None,
        recipe_id: str | None = None,
        secret_values_to_guard: Sequence[str] = (),
    ) -> ExportResult: ...


def needs_formula_protection(text: str) -> bool:
    """Return True if a string cell could be interpreted by Excel as a formula."""
    if not text:
        return False
    if text[0] in _FORMULA_TRIGGER_CHARS:
        return True
    stripped = text.lstrip(" \t\r\n")
    return bool(stripped) and stripped[0] in _FORMULA_TRIGGER_CHARS


def _strip_illegal_xml_chars(text: str) -> str:
    """Strip XML 1.0 illegal control characters while preserving tabs and newlines."""
    return _ILLEGAL_XML_CHARS_RE.sub("", text)


def _normalize_hex_rgb(color: str | None) -> str | None:
    if not color:
        return None
    m = _HEX_COLOR_RE.match(color.strip())
    return m.group(1).upper() if m else None


def _make_safe_slug(text: str, max_len: int = 36) -> str:
    cleaned = _SLUG_NON_ALNUM_RE.sub("_", text.lower()).strip("_")
    if not cleaned:
        return "export"
    return cleaned[:max_len].rstrip("_") or "export"


def _create_timestamped_export_dir(output_dir: Path, slug: str) -> Path:
    root = output_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    base_name = f"{stamp}_{slug}"
    candidate = root / base_name
    suffix = 1
    while candidate.exists():
        candidate = root / f"{base_name}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _detect_text_preserved_columns(
    df: pd.DataFrame, preview: PreviewRecord | None
) -> set[str]:
    """Identify columns that must be explicitly written as text cells in Excel."""
    text_cols: set[str] = set()

    if preview is not None:
        for summary in preview.diagnostics.column_summaries:
            if summary.is_text_preserved:
                text_cols.add(summary.name)

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        if (
            pd.api.types.is_string_dtype(series.dtype)
            or series.dtype == object
            or isinstance(series.dtype, pd.CategoricalDtype)
            or _is_id_like_column_name(col_name)
        ):
            text_cols.add(col_name)
            continue

        # Fallback scan on non-null values for leading-zero or >=12-digit codes.
        sample = series.dropna().astype(str).head(100)
        if any(_LEADING_ZERO_CODE_RE.match(v) or _LONG_DIGITS_RE.match(v) for v in sample):
            text_cols.add(col_name)

    return text_cols


def _write_text_cell(cell: openpyxl.cell.cell.Cell, raw_text: str) -> bool:
    """Write an exact string cell as text; enable ``quotePrefix`` if formula-like."""
    safe_text = _strip_illegal_xml_chars(raw_text)
    cell.value = safe_text
    cell.data_type = "s"
    cell.number_format = "@"
    if needs_formula_protection(safe_text):
        cell.quotePrefix = True
        return True
    return False


def _apply_style_spec(
    wb: openpyxl.Workbook,
    ws: Any,
    df: pd.DataFrame,
    style_spec: StyleSpec,
) -> None:
    """Apply declarative Phase 3 row/cell highlights without altering cell safety."""
    if not style_spec.rules:
        return

    col_index_by_name = {str(c): idx + 1 for idx, c in enumerate(df.columns)}
    n_cols = len(df.columns)

    for rule in style_spec.rules:
        rgb_fill = _normalize_hex_rgb(rule.fill_hex)
        rgb_font = _normalize_hex_rgb(rule.font_hex)
        if not rgb_fill and not rgb_font:
            continue

        col_idx = col_index_by_name.get(rule.column)
        if col_idx is None:
            continue

        fill = (
            PatternFill(start_color=rgb_fill, end_color=rgb_fill, fill_type="solid")
            if rgb_fill
            else None
        )
        font = Font(color=rgb_font) if rgb_font else None

        for row_offset in range(len(df)):
            excel_row = row_offset + 2
            raw_val = df.iloc[row_offset, col_idx - 1]
            cell_str = "" if pd.isna(raw_val) else str(raw_val)

            if rule.match_value is not None and cell_str != rule.match_value:
                continue

            target_cols = range(1, n_cols + 1) if rule.rule_type == "row_highlight" else [col_idx]
            for c_idx in target_cols:
                target_cell = ws.cell(row=excel_row, column=c_idx)
                if fill is not None:
                    target_cell.fill = fill
                if font is not None:
                    target_cell.font = font

    if style_spec.add_legend_sheet:
        legend_ws = wb.create_sheet("Legend")
        legend_ws.append(["Rule Type", "Column", "Match Value", "Label", "Color"])
        for c_idx in range(1, 6):
            hc = legend_ws.cell(row=1, column=c_idx)
            hc.fill = _HEADER_FILL
            hc.font = _HEADER_FONT
        for r_idx, rule in enumerate(style_spec.rules, start=2):
            _write_text_cell(legend_ws.cell(row=r_idx, column=1), rule.rule_type)
            _write_text_cell(legend_ws.cell(row=r_idx, column=2), rule.column)
            _write_text_cell(legend_ws.cell(row=r_idx, column=3), rule.match_value or "*")
            _write_text_cell(legend_ws.cell(row=r_idx, column=4), rule.label or "")
            color_cell = legend_ws.cell(row=r_idx, column=5)
            _write_text_cell(color_cell, rule.fill_hex)
            rgb_fill = _normalize_hex_rgb(rule.fill_hex)
            if rgb_fill:
                color_cell.fill = PatternFill(
                    start_color=rgb_fill, end_color=rgb_fill, fill_type="solid"
                )


def write_safe_excel(
    df: pd.DataFrame,
    output_xlsx_path: Path,
    *,
    text_preserved_columns: set[str] | None = None,
    style_spec: StyleSpec | None = None,
    sheet_name: str = "Result",
) -> int:
    """Deterministically write ``df`` to ``output_xlsx_path`` with full Excel safety.

    Returns the number of cells protected with ``quotePrefix = True``.
    """
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name

    text_cols = set(text_preserved_columns or set())
    columns = [str(c) for c in df.columns]
    formula_cells_protected = 0
    col_max_widths: list[int] = [max(10, len(c) + 3) for c in columns]

    # 1. Write formatted & formula-safe header row.
    for c_idx, col_name in enumerate(columns, start=1):
        cell = ws.cell(row=1, column=c_idx)
        if _write_text_cell(cell, col_name):
            formula_cells_protected += 1
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.border = _HEADER_BORDER

    # 2. Write data rows with strict type & safety handling.
    for r_offset, row_tuple in enumerate(df.itertuples(index=False, name=None)):
        excel_row = r_offset + 2
        for c_offset, val in enumerate(row_tuple):
            col_name = columns[c_offset]
            cell = ws.cell(row=excel_row, column=c_offset + 1)

            if val is None:
                continue
            if not isinstance(val, (str, bytes)):
                try:
                    if pd.isna(val):
                        continue
                except (TypeError, ValueError):
                    pass

            if col_name in text_cols or isinstance(val, str):
                text_val = val if isinstance(val, str) else str(val)
                if _write_text_cell(cell, text_val):
                    formula_cells_protected += 1
                display_len = len(text_val)
            elif isinstance(val, bool):
                cell.value = val
                display_len = 5
            elif isinstance(val, (int, float, Decimal)):
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    continue
                cell.value = float(val) if isinstance(val, Decimal) else val
                display_len = len(str(val))
            elif isinstance(val, pd.Timestamp):
                py_dt = val.to_pydatetime()
                if py_dt.tzinfo is not None:
                    py_dt = py_dt.replace(tzinfo=None)
                cell.value = py_dt
                cell.number_format = (
                    "yyyy-mm-dd"
                    if (py_dt.hour == 0 and py_dt.minute == 0 and py_dt.second == 0)
                    else "yyyy-mm-dd hh:mm:ss"
                )
                display_len = 19
            elif isinstance(val, dt.datetime):
                py_dt = val.replace(tzinfo=None) if val.tzinfo is not None else val
                cell.value = py_dt
                cell.number_format = "yyyy-mm-dd hh:mm:ss"
                display_len = 19
            elif isinstance(val, dt.date):
                cell.value = val
                cell.number_format = "yyyy-mm-dd"
                display_len = 12
            else:
                text_val = str(val)
                if _write_text_cell(cell, text_val):
                    formula_cells_protected += 1
                display_len = len(text_val)

            if r_offset < 200 and display_len + 2 > col_max_widths[c_offset]:
                col_max_widths[c_offset] = min(50, display_len + 2)

    # 3. Workplace ergonomics: freeze header, auto-filter, bounded widths.
    if columns:
        ws.freeze_panes = "A2"
        last_col_letter = get_column_letter(len(columns))
        last_row_num = max(1, len(df) + 1)
        ws.auto_filter.ref = f"A1:{last_col_letter}{last_row_num}"
        for c_offset, width in enumerate(col_max_widths, start=1):
            ws.column_dimensions[get_column_letter(c_offset)].width = min(50, max(10, width))

    # 4. Apply optional declarative StyleSpec (Phase 3 seam).
    if style_spec is not None:
        _apply_style_spec(wb, ws, df, style_spec)

    output_xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_xlsx_path)
    wb.close()
    return formula_cells_protected


class ExcelExportSink:
    """Default deterministic export sink writing ``output.xlsx``, ``transform.py``, and ``audit.json``."""

    def export(
        self,
        preview: PreviewRecord,
        run: RunRecord,
        output_dir: Path,
        *,
        slug: str | None = None,
        recipe_id: str | None = None,
        secret_values_to_guard: Sequence[str] = (),
    ) -> ExportResult:
        # 1. Pre-export integrity gate: re-hash every original source file.
        drifts = verify_staged_inputs_unchanged(preview.staged_inputs)
        if drifts:
            raise SourceHashMismatchError(drifts)

        # 2. Load staged preview Parquet.
        parquet_path = Path(preview.staging_parquet_path)
        if not parquet_path.exists():
            raise StagingArtifactMissingError(
                f"Staged preview artifact is missing: {parquet_path}"
            )
        df = pd.read_parquet(parquet_path, engine="pyarrow")

        # 3. Create timestamped output folder.
        folder_slug = _make_safe_slug(slug or run.user_prompt)
        export_dir = _create_timestamped_export_dir(output_dir, folder_slug)

        output_xlsx_path = export_dir / "output.xlsx"
        transform_py_path = export_dir / "transform.py"
        audit_json_path = export_dir / "audit.json"

        # 4. Deterministically write safe output.xlsx.
        text_cols = _detect_text_preserved_columns(df, preview)
        formula_cells_protected = write_safe_excel(
            df,
            output_xlsx_path,
            text_preserved_columns=text_cols,
            style_spec=preview.style_spec,
        )

        # 5. Write exact executed transform.py.
        transform_py_path.write_text(preview.transform_code, encoding="utf-8")

        # 6. Hash artifacts and write audit.json (zero secrets).
        output_xlsx_sha256 = compute_sha256(output_xlsx_path)
        transform_py_sha256 = compute_sha256(transform_py_path)

        audit_inputs = [
            AuditInputEntry(
                file_id=inp.file_id,
                filename=inp.filename,
                sheet=inp.sheet_name,
                modified_at_utc=inp.modified_at_utc,
                sha256=inp.sha256,
                input_rows=preview.diagnostics.input_row_counts.get(inp.file_id),
                source_type=inp.source_type,
                source_url=inp.source_url,
                drive_file_id=inp.drive_file_id,
            )
            for inp in preview.staged_inputs
        ]

        audit = AuditBundle(
            app_version=VERSION,
            run_id=run.run_id,
            preview_id=preview.preview_id,
            route_mode=preview.route_mode,
            recipe_id=recipe_id,
            user_prompt=run.user_prompt,
            clarifications=list(run.clarifications),
            refinements=list(run.refinements),
            inputs=audit_inputs,
            stats={
                "primary_file_id": preview.diagnostics.primary_file_id,
                "primary_input_rows": preview.diagnostics.primary_input_rows,
                "output_rows": int(len(df)),
                "output_columns": int(len(df.columns)),
                "row_expansion_detected": preview.diagnostics.row_expansion_detected,
                "row_expansion_ratio": preview.diagnostics.row_expansion_ratio,
                "join_match_rate": preview.diagnostics.join_match_rate,
                "unmatched_join_count": preview.diagnostics.unmatched_join_count,
                "numeric_totals": preview.diagnostics.numeric_totals,
                "execution_ms": preview.diagnostics.execution_ms,
                "attempt_count": preview.diagnostics.attempt_count,
            },
            formula_cells_protected=formula_cells_protected,
            warnings_acknowledged=list(preview.diagnostics.warnings),
            outputs={
                "output_xlsx_sha256": output_xlsx_sha256,
                "transform_py_sha256": transform_py_sha256,
            },
        )

        audit_text = json.dumps(audit.model_dump(mode="json"), indent=2) + "\n"
        if secret_values_to_guard and contains_any_secret(audit_text, secret_values_to_guard):
            raise ExportError("Refusing to write audit.json because a secret value was detected.")

        audit_json_path.write_text(audit_text, encoding="utf-8")

        return ExportResult(
            export_dir=str(export_dir),
            output_xlsx_path=str(output_xlsx_path),
            transform_py_path=str(transform_py_path),
            audit_json_path=str(audit_json_path),
            audit=audit,
        )

