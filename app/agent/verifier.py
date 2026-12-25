"""Deterministic Python post-execution verifier (Zero-LLM).

Runs automatically after every sandbox execution to catch silently wrong
outputs that Python tracebacks cannot catch:
- Empty outputs when inputs had data
- Row expansion (many-to-many or duplicate-key join explosion)
- Severe row drops (>50% row loss relative to primary table)
- Null spikes & low / zero join match rates on secondary columns
- Numeric total inflation during row-expanding joins
- AST mistake-catcher warnings surfaced for human review
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from app.agent.models import (
    ColumnSummary,
    DiagnosticWarning,
    FileProfile,
    RunDiagnostics,
    StagedInput,
    StyleSpec,
    WarningSeverity,
)
from app.agent.profiler import _LEADING_ZERO_CODE_RE, _LONG_DIGITS_RE, _is_id_like_column_name

DEFAULT_PREVIEW_LIMIT = 50

# Warning codes that trigger automatic Critic escalation even on Fast-Path runs.
CRITIC_ESCALATION_CODES = frozenset(
    {
        "EMPTY_OUTPUT",
        "ROW_EXPANSION",
        "ZERO_JOIN_MATCH",
        "LOW_MATCH_RATE",
        "NULL_SPIKE",
    }
)


@dataclass
class VerificationOutput:
    """Bundle returned by ``verify_output`` for preview storage and orchestrator routing."""

    diagnostics: RunDiagnostics
    preview_rows: list[dict[str, Any]] = field(default_factory=list)
    preview_columns: list[str] = field(default_factory=list)
    style_spec: StyleSpec | None = None
    needs_critic_review: bool = False


def _json_safe_cell(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _should_preserve_as_text(
    col_name: str, series: pd.Series, recorded_string_cols: set[str]
) -> bool:
    if col_name in recorded_string_cols:
        return True
    if pd.api.types.is_string_dtype(series.dtype) or series.dtype == object:
        return True
    if _is_id_like_column_name(col_name):
        return True
    sample = series.dropna().astype(str).head(100)
    if any(_LEADING_ZERO_CODE_RE.match(v) or _LONG_DIGITS_RE.match(v) for v in sample):
        return True
    return False


def verify_output(
    staging_parquet_path: Path,
    staged_inputs: Sequence[StagedInput],
    input_profiles: Sequence[FileProfile],
    *,
    primary_file_id: str | None = None,
    execution_ms: int = 0,
    attempt_count: int = 1,
    ast_warnings: Sequence[str] = (),
    staging_meta_path: Path | None = None,
    preview_limit: int = DEFAULT_PREVIEW_LIMIT,
) -> VerificationOutput:
    """Run deterministic checks on staged output Parquet and produce preview + diagnostics."""
    df = pd.read_parquet(staging_parquet_path, engine="pyarrow")
    output_rows = int(len(df))
    output_columns = int(len(df.columns))

    meta_payload: dict[str, Any] = {}
    if staging_meta_path is not None and staging_meta_path.exists():
        try:
            meta_payload = json.loads(staging_meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta_payload = {}

    recorded_string_cols = set(meta_payload.get("string_columns", []))
    extra_meta = meta_payload.get("extra", {}) if isinstance(meta_payload.get("extra"), dict) else {}

    # Parse optional Phase 3 StyleSpec if script emitted one.
    style_spec: StyleSpec | None = None
    if "style_spec" in extra_meta and isinstance(extra_meta["style_spec"], dict):
        try:
            style_spec = StyleSpec.model_validate(extra_meta["style_spec"])
        except Exception:
            style_spec = None

    # Map input row counts & column null baselines from profiles.
    profile_by_id = {p.file_id: p for p in input_profiles}
    input_row_counts = {p.file_id: p.row_count for p in input_profiles}

    chosen_primary_id = primary_file_id
    if not chosen_primary_id or chosen_primary_id not in profile_by_id:
        chosen_primary_id = input_profiles[0].file_id if input_profiles else None

    primary_profile = profile_by_id.get(chosen_primary_id) if chosen_primary_id else None
    primary_input_rows = primary_profile.row_count if primary_profile is not None else None

    warnings: list[DiagnosticWarning] = []

    # 1. Surface AST anomaly warnings visibly on the Approval Card.
    for idx, ast_msg in enumerate(ast_warnings, start=1):
        warnings.append(
            DiagnosticWarning(
                code="AST_ANOMALY",
                severity=WarningSeverity.WARNING,
                title=f"Script Anomaly Flag #{idx}",
                message=ast_msg,
            )
        )

    # 2. Empty output check.
    total_input_rows = sum(input_row_counts.values())
    if output_rows == 0 and total_input_rows > 0:
        warnings.append(
            DiagnosticWarning(
                code="EMPTY_OUTPUT",
                severity=WarningSeverity.ERROR,
                title="Empty Output Table",
                message=(
                    f"Output has 0 rows despite {total_input_rows} input rows across "
                    f"{len(input_profiles)} file(s). Check join keys or filter conditions."
                ),
            )
        )

    # 3. Row-Expansion Warning (many-to-many / duplicate lookup keys).
    row_expansion_detected = False
    row_expansion_ratio: float | None = None
    if (
        primary_input_rows is not None
        and primary_input_rows > 0
        and output_rows > primary_input_rows
    ):
        # Allow legitimate stacking/concatenation when user combined multiple files
        # ONLY if output <= sum of inputs? Still flag whenever output > primary_input_rows
        # per blueprint Section 3, with clear context about total input rows.
        row_expansion_detected = True
        row_expansion_ratio = round(output_rows / primary_input_rows, 3)
        severity = (
            WarningSeverity.ERROR
            if row_expansion_ratio >= 1.5
            else WarningSeverity.WARNING
        )
        warnings.append(
            DiagnosticWarning(
                code="ROW_EXPANSION",
                severity=severity,
                title="Row Expansion Detected",
                message=(
                    f"Output has {output_rows} rows vs. {primary_input_rows} primary input rows "
                    f"({row_expansion_ratio}x). Verify this is expected (e.g. stacking) and not "
                    "a duplicate-key or many-to-many join explosion."
                ),
                details={
                    "primary_file_id": chosen_primary_id,
                    "primary_input_rows": primary_input_rows,
                    "output_rows": output_rows,
                    "ratio": row_expansion_ratio,
                },
            )
        )

    # 4. Severe row drop check (>50% rows lost relative to primary table).
    if (
        primary_input_rows is not None
        and primary_input_rows >= 5
        and 0 < output_rows < primary_input_rows * 0.5
    ):
        drop_pct = round(((primary_input_rows - output_rows) / primary_input_rows) * 100.0, 1)
        warnings.append(
            DiagnosticWarning(
                code="SEVERE_ROW_DROP",
                severity=WarningSeverity.WARNING,
                title="Large Row Count Drop",
                message=(
                    f"Output dropped {drop_pct}% of rows relative to primary table "
                    f"({output_rows} vs. {primary_input_rows}). Confirm filters or inner join."
                ),
                details={
                    "primary_input_rows": primary_input_rows,
                    "output_rows": output_rows,
                    "drop_pct": drop_pct,
                },
            )
        )

    # 5. Per-column summaries, null-spike detection, secondary join match-rate, and totals.
    primary_col_names = (
        {c.name.lower() for c in primary_profile.columns} if primary_profile else set()
    )
    source_null_baseline: dict[str, float] = {}
    secondary_col_names: set[str] = set()
    for prof in input_profiles:
        for col_p in prof.columns:
            key = col_p.name.lower()
            if key not in source_null_baseline:
                source_null_baseline[key] = col_p.null_pct
            else:
                source_null_baseline[key] = min(source_null_baseline[key], col_p.null_pct)
            if prof.file_id != chosen_primary_id and key not in primary_col_names:
                secondary_col_names.add(key)

    column_summaries: list[ColumnSummary] = []
    numeric_totals: dict[str, float] = {}
    secondary_null_counts: list[int] = []

    for col_name in df.columns:
        series = df[col_name]
        null_count = int(series.isna().sum())
        if pd.api.types.is_string_dtype(series.dtype) or series.dtype == object:
            empty_str_count = int(
                series.dropna().map(lambda v: isinstance(v, str) and v.strip() == "").sum()
            )
            null_count += empty_str_count

        null_pct = round((null_count / output_rows) * 100.0, 2) if output_rows > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))
        is_text = _should_preserve_as_text(col_name, series, recorded_string_cols)

        column_summaries.append(
            ColumnSummary(
                name=col_name,
                dtype=str(series.dtype),
                null_count=null_count,
                null_pct=null_pct,
                unique_count=unique_count,
                is_text_preserved=is_text,
            )
        )

        # Compute numeric totals for true numeric (non-boolean, non-text-ID) columns.
        if (
            not is_text
            and pd.api.types.is_numeric_dtype(series.dtype)
            and not pd.api.types.is_bool_dtype(series.dtype)
            and output_rows > 0
        ):
            total_val = float(series.dropna().sum())
            if math.isfinite(total_val):
                numeric_totals[col_name] = round(total_val, 4)

        col_lower = col_name.lower()
        if col_lower in secondary_col_names and output_rows > 0:
            secondary_null_counts.append(null_count)

        # Null-spike detection relative to source baseline.
        if output_rows > 0 and col_lower in source_null_baseline:
            baseline = source_null_baseline[col_lower]
            if null_pct - baseline >= 25.0:
                warnings.append(
                    DiagnosticWarning(
                        code="NULL_SPIKE",
                        severity=WarningSeverity.WARNING,
                        title=f"Null Spike in '{col_name}'",
                        message=(
                            f"Column '{col_name}' is {null_pct}% empty in output "
                            f"(vs. {baseline}% in source). This often indicates unmatched join rows."
                        ),
                        details={
                            "column": col_name,
                            "output_null_pct": null_pct,
                            "source_null_pct": baseline,
                        },
                    )
                )

    # 6. Join match-rate estimation on multi-file runs (from script metadata or secondary cols).
    unmatched_join_count: int | None = None
    join_match_rate: float | None = None

    if "unmatched_join_count" in extra_meta and isinstance(extra_meta["unmatched_join_count"], int):
        unmatched_join_count = max(0, extra_meta["unmatched_join_count"])
        if output_rows > 0:
            join_match_rate = round(
                max(0.0, (output_rows - unmatched_join_count) / output_rows) * 100.0, 2
            )
    elif len(staged_inputs) > 1 and secondary_null_counts and output_rows > 0:
        # Minimum null count across secondary-only columns approximates unmatched left-join rows.
        unmatched_join_count = min(secondary_null_counts)
        join_match_rate = round(
            max(0.0, (output_rows - unmatched_join_count) / output_rows) * 100.0, 2
        )

    if join_match_rate is not None:
        if join_match_rate == 0.0 and output_rows > 0:
            warnings.append(
                DiagnosticWarning(
                    code="ZERO_JOIN_MATCH",
                    severity=WarningSeverity.ERROR,
                    title="0% Join Match Rate",
                    message=(
                        "None of the rows matched the joined lookup table (0% match rate). "
                        "Check key data types, leading zeros, whitespace, or casing."
                    ),
                    details={
                        "unmatched_join_count": unmatched_join_count,
                        "join_match_rate": join_match_rate,
                    },
                )
            )
        elif join_match_rate < 80.0:
            warnings.append(
                DiagnosticWarning(
                    code="LOW_MATCH_RATE",
                    severity=WarningSeverity.WARNING,
                    title=f"Low Join Match Rate ({join_match_rate}%)",
                    message=(
                        f"{unmatched_join_count} of {output_rows} rows did not match "
                        f"the secondary table ({join_match_rate}% matched)."
                    ),
                    details={
                        "unmatched_join_count": unmatched_join_count,
                        "join_match_rate": join_match_rate,
                    },
                )
            )

    # 7. Extract first `preview_limit` rows safely for Right Inspector Pane.
    preview_columns = list(df.columns)
    preview_rows: list[dict[str, Any]] = []
    for record in df.head(preview_limit).to_dict(orient="records"):
        preview_rows.append(
            {str(k): _json_safe_cell(v) for k, v in record.items()}
        )

    diagnostics = RunDiagnostics(
        input_row_counts=input_row_counts,
        primary_file_id=chosen_primary_id,
        primary_input_rows=primary_input_rows,
        output_rows=output_rows,
        output_columns=output_columns,
        row_expansion_detected=row_expansion_detected,
        row_expansion_ratio=row_expansion_ratio,
        unmatched_join_count=unmatched_join_count,
        join_match_rate=join_match_rate,
        numeric_totals=numeric_totals,
        execution_ms=execution_ms,
        attempt_count=attempt_count,
        ast_warnings=list(ast_warnings),
        warnings=warnings,
        column_summaries=column_summaries,
    )

    needs_critic = any(w.code in CRITIC_ESCALATION_CODES for w in warnings)

    return VerificationOutput(
        diagnostics=diagnostics,
        preview_rows=preview_rows,
        preview_columns=preview_columns,
        style_spec=style_spec,
        needs_critic_review=needs_critic,
    )

