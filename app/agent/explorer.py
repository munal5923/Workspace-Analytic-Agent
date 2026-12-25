"""Bounded read-only exploration tools for the Analyst / Explorer Agent.

All tools operate exclusively on **staged input copies** (never original folders),
enforce strict row/character caps, and sanitize cell values so full spreadsheets
never leak into LLM prompts.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from app.agent.models import StagedInput
from app.agent.profiler import (
    _ISO_DATE_RE,
    _SLASH_OR_DASH_DATE_RE,
    _TEXT_DATE_RE,
    detect_header_row,
    sanitize_cell_for_llm,
)
from app.agent.sandbox import create_hardened_duckdb

MAX_EXPLORE_DISTINCT = 30
MAX_EXPLORE_QUERY_ROWS = 30
MAX_EXPLORE_JSON_CHARS = 8_000
MAX_SAMPLE_UNMATCHED = 10

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(COPY|ATTACH|DETACH|EXPORT|IMPORT|INSTALL|LOAD|CREATE|INSERT|UPDATE|"
    r"DELETE|DROP|ALTER|TRUNCATE|PRAGMA|SET|CALL|EXECUTE)\b",
    re.IGNORECASE,
)


def _load_staged_dataframe_as_text(
    staged: StagedInput, *, header_row: int | None = None
) -> pd.DataFrame:
    """Load a staged CSV/Excel copy preserving raw strings for accurate key/date checks."""
    path = Path(staged.staged_path)
    ext = staged.extension.lower()

    if ext == ".csv":
        if header_row is None:
            raw_preview = pd.read_csv(
                path, dtype=str, header=None, nrows=20, keep_default_na=False
            )
            header_row = detect_header_row(raw_preview.values.tolist())
        df = pd.read_csv(
            path,
            dtype=str,
            header=header_row,
            keep_default_na=False,
        )
    elif ext in {".xlsx", ".xls"}:
        engine = "openpyxl" if ext == ".xlsx" else "xlrd"
        sheet = staged.sheet_name or 0
        if header_row is None:
            raw_preview = pd.read_excel(
                path,
                sheet_name=sheet,
                dtype=str,
                header=None,
                nrows=20,
                engine=engine,
            ).fillna("")
            header_row = detect_header_row(raw_preview.values.tolist())
        df = pd.read_excel(
            path,
            sheet_name=sheet,
            dtype=str,
            header=header_row,
            engine=engine,
        ).fillna("")
    else:
        raise ValueError(f"Unsupported extension for exploration: {ext}")

    df.columns = [str(c).strip() for c in df.columns]
    return df


class StagedExplorer:
    """Read-only analytical probe tools over a run's staged copies."""

    def __init__(
        self,
        staged_inputs: Sequence[StagedInput],
        staging_dir: Path,
        *,
        header_overrides: dict[str, int] | None = None,
    ) -> None:
        self._staged_by_id: dict[str, StagedInput] = {
            item.file_id: item for item in staged_inputs
        }
        self._staging_dir = staging_dir.resolve()
        self._header_overrides = dict(header_overrides or {})
        self._df_cache: dict[str, pd.DataFrame] = {}

    def _get_df(self, file_id: str) -> pd.DataFrame:
        if file_id not in self._staged_by_id:
            raise KeyError(
                f"Unknown staged file_id '{file_id}'. Available: {list(self._staged_by_id)}"
            )
        if file_id not in self._df_cache:
            staged = self._staged_by_id[file_id]
            self._df_cache[file_id] = _load_staged_dataframe_as_text(
                staged, header_row=self._header_overrides.get(file_id)
            )
        return self._df_cache[file_id]

    def _require_column(self, df: pd.DataFrame, file_id: str, column: str) -> str:
        if column in df.columns:
            return column
        lower_map = {c.lower(): c for c in df.columns}
        if column.lower() in lower_map:
            return lower_map[column.lower()]
        raise KeyError(
            f"Column '{column}' not found in '{file_id}'. Columns: {list(df.columns)}"
        )

    def sample_distinct_values(
        self, file_id: str, column: str, limit: int = 25
    ) -> dict[str, Any]:
        """Return bounded top distinct values with frequency and cleanliness notes."""
        df = self._get_df(file_id)
        col = self._require_column(df, file_id, column)
        clamped_limit = max(1, min(MAX_EXPLORE_DISTINCT, int(limit)))

        raw_series = df[col].astype(str)
        non_empty = [v for v in raw_series.tolist() if v.strip() != ""]
        null_count = len(raw_series) - len(non_empty)

        counts = Counter(non_empty)
        top_items = [
            {"value": sanitize_cell_for_llm(val), "count": cnt}
            for val, cnt in counts.most_common(clamped_limit)
        ]

        has_whitespace = any(v != v.strip() for v in non_empty)
        stripped_lower = {v.strip().lower() for v in non_empty}
        has_case_variants = len({v.strip() for v in non_empty}) > len(stripped_lower)

        return {
            "file_id": file_id,
            "column": col,
            "total_rows": len(raw_series),
            "null_count": null_count,
            "unique_count": len(counts),
            "has_whitespace_padding": has_whitespace,
            "has_case_variants": has_case_variants,
            "top_distinct_values": top_items,
        }

    def check_join_key_overlap(
        self,
        left_file_id: str,
        left_col: str,
        right_file_id: str,
        right_col: str,
    ) -> dict[str, Any]:
        """Measure exact, trimmed/lowercased, and zero-stripped key overlap + duplicates."""
        left_df = self._get_df(left_file_id)
        right_df = self._get_df(right_file_id)
        l_col = self._require_column(left_df, left_file_id, left_col)
        r_col = self._require_column(right_df, right_file_id, right_col)

        l_raw = left_df[l_col].astype(str).tolist()
        r_raw = right_df[r_col].astype(str).tolist()

        l_non_null = [v for v in l_raw if v.strip() != ""]
        r_non_null = [v for v in r_raw if v.strip() != ""]

        l_counts = Counter(l_non_null)
        r_counts = Counter(r_non_null)
        l_dups = sum(cnt - 1 for cnt in l_counts.values() if cnt > 1)
        r_dups = sum(cnt - 1 for cnt in r_counts.values() if cnt > 1)

        r_exact_set = set(r_non_null)
        r_norm_set = {v.strip().lower() for v in r_non_null}
        r_zero_set = {v.strip().lower().lstrip("0") or "0" for v in r_non_null}

        denom = len(l_non_null)
        exact_matches = sum(1 for v in l_non_null if v in r_exact_set)
        norm_matches = sum(1 for v in l_non_null if v.strip().lower() in r_norm_set)
        zero_matches = sum(
            1 for v in l_non_null if (v.strip().lower().lstrip("0") or "0") in r_zero_set
        )

        unmatched_left = [
            sanitize_cell_for_llm(v)
            for v in dict.fromkeys(v for v in l_non_null if v not in r_exact_set)
        ][:MAX_SAMPLE_UNMATCHED]

        l_exact_set = set(l_non_null)
        unmatched_right = [
            sanitize_cell_for_llm(v)
            for v in dict.fromkeys(v for v in r_non_null if v not in l_exact_set)
        ][:MAX_SAMPLE_UNMATCHED]

        return {
            "left": {"file_id": left_file_id, "column": l_col, "rows": len(l_raw)},
            "right": {"file_id": right_file_id, "column": r_col, "rows": len(r_raw)},
            "left_null_keys": len(l_raw) - len(l_non_null),
            "right_null_keys": len(r_raw) - len(r_non_null),
            "left_duplicate_key_rows": l_dups,
            "right_duplicate_key_rows": r_dups,
            "exact_match_rate_pct": round((exact_matches / denom) * 100.0, 2) if denom else 0.0,
            "normalized_match_rate_pct": round((norm_matches / denom) * 100.0, 2) if denom else 0.0,
            "leading_zero_stripped_match_rate_pct": (
                round((zero_matches / denom) * 100.0, 2) if denom else 0.0
            ),
            "many_to_many_risk": l_dups > 0 and r_dups > 0,
            "right_lookup_has_duplicates": r_dups > 0,
            "unmatched_left_samples": unmatched_left,
            "unmatched_right_samples": unmatched_right,
        }

    def inspect_date_formats(self, file_id: str, column: str) -> dict[str, Any]:
        """Classify date string patterns and detect ambiguous DD/MM vs MM/DD values."""
        df = self._get_df(file_id)
        col = self._require_column(df, file_id, column)
        values = [v.strip() for v in df[col].astype(str).tolist() if v.strip() != ""]

        iso_count = 0
        text_count = 0
        dmy_unambiguous = 0
        mdy_unambiguous = 0
        slash_ambiguous = 0
        unparsed = 0
        examples: list[str] = []

        for val in values:
            if len(examples) < 10 and val not in examples:
                cleaned = sanitize_cell_for_llm(val)
                if cleaned is not None:
                    examples.append(cleaned)

            if _ISO_DATE_RE.match(val):
                iso_count += 1
            elif _TEXT_DATE_RE.match(val):
                text_count += 1
            elif (m := _SLASH_OR_DASH_DATE_RE.match(val)) is not None:
                p1, p2 = int(m.group(1)), int(m.group(3))
                if p1 > 12 and 1 <= p2 <= 12:
                    dmy_unambiguous += 1
                elif p2 > 12 and 1 <= p1 <= 12:
                    mdy_unambiguous += 1
                elif 1 <= p1 <= 12 and 1 <= p2 <= 12:
                    slash_ambiguous += 1
                else:
                    unparsed += 1
            else:
                unparsed += 1

        is_ambiguous = (
            slash_ambiguous > 0 and dmy_unambiguous == 0 and mdy_unambiguous == 0
        )
        return {
            "file_id": file_id,
            "column": col,
            "non_null_count": len(values),
            "iso_count": iso_count,
            "dmy_unambiguous_count": dmy_unambiguous,
            "mdy_unambiguous_count": mdy_unambiguous,
            "slash_ambiguous_count": slash_ambiguous,
            "text_date_count": text_count,
            "unparsed_count": unparsed,
            "is_ambiguous_dmy_vs_mdy": is_ambiguous,
            "sample_values": examples,
        }

    def run_readonly_summary_query(
        self, sql: str, max_rows: int = MAX_EXPLORE_QUERY_ROWS
    ) -> dict[str, Any]:
        """Run a bounded read-only DuckDB SELECT query against registered staged views.

        Registered view names: ``<file_id>`` (e.g. ``f_abc123def456``) and
        positional aliases ``file_1``, ``file_2``, ...
        """
        cleaned_sql = sql.strip().rstrip(";").strip()
        if not cleaned_sql:
            raise ValueError("SQL query must not be empty.")
        if not re.match(r"^(SELECT|WITH)\b", cleaned_sql, re.IGNORECASE):
            raise ValueError("Only read-only SELECT / WITH queries are permitted.")
        if _FORBIDDEN_SQL_RE.search(cleaned_sql):
            raise ValueError("SQL query contains forbidden non-read-only keywords.")

        clamped_rows = max(1, min(MAX_EXPLORE_QUERY_ROWS, int(max_rows)))
        con = create_hardened_duckdb(
            allowed_dirs=[self._staging_dir / "inputs"],
            memory_limit_mb=512,
            threads=1,
        )
        try:
            view_map: dict[str, str] = {}
            for idx, (file_id, staged) in enumerate(self._staged_by_id.items(), start=1):
                df = self._get_df(file_id)
                con.register(file_id, df)
                alias = f"file_{idx}"
                con.register(alias, df)
                view_map[alias] = f"{file_id} ({staged.filename})"

            wrapped_sql = f"SELECT * FROM ({cleaned_sql}) AS _q LIMIT {clamped_rows}"
            cursor = con.execute(wrapped_sql)
            col_names = [desc[0] for desc in (cursor.description or [])]
            fetched = cursor.fetchall()
        finally:
            con.close()

        rows_out: list[dict[str, Any]] = []
        for row in fetched:
            rows_out.append(
                {
                    col_names[i]: sanitize_cell_for_llm(row[i])
                    for i in range(len(col_names))
                }
            )

        payload: dict[str, Any] = {
            "views": view_map,
            "columns": col_names,
            "row_count": len(rows_out),
            "rows": rows_out,
            "truncated": False,
        }
        # Enforce strict character ceiling for LLM context safety.
        if len(json.dumps(payload, default=str)) > MAX_EXPLORE_JSON_CHARS:
            while len(payload["rows"]) > 1 and len(json.dumps(payload, default=str)) > MAX_EXPLORE_JSON_CHARS:
                payload["rows"].pop()
            payload["row_count"] = len(payload["rows"])
            payload["truncated"] = True

        return payload

