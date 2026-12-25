"""Shared Pydantic data models across the 5-stage analytics pipeline.

Centralizing these typed contracts keeps the profiler, read-only explorer,
Pydantic AI multi-role orchestrator, sandbox, deterministic verifier,
SQLite state store, and deterministic export sinks cleanly decoupled.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class RunStatus(str, Enum):
    """Lifecycle states for a transformation workflow run."""

    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_CLARIFICATION = "awaiting_clarification"
    AWAITING_APPROVAL = "awaiting_approval"
    EXPORTED = "exported"
    FAILED = "failed"


class RouteMode(str, Enum):
    """Execution path selected by the deterministic router or recipe runner."""

    FAST_PATH = "fast_path"
    FULL_MULTI_STEP = "full_multi_step"
    DETERMINISTIC_RECIPE = "deterministic_recipe"


class WarningSeverity(str, Enum):
    """Severity levels for diagnostic and AST alerts."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


SourceType = Literal["local", "drive", "web"]

InferredColumnType = Literal[
    "string",
    "id_code",
    "integer",
    "float",
    "date",
    "boolean",
    "mixed",
    "empty",
]


class FileMetadata(BaseModel):
    """Lightweight metadata for a discovered spreadsheet file."""

    file_id: str
    filename: str
    folder_label: str
    extension: str
    size_bytes: int
    modified_at_utc: str
    sheet_names: list[str] = Field(default_factory=list)
    source_type: SourceType = "local"


class StagedInput(BaseModel):
    """Immutable record of an input file copied into per-run staging and hashed.

    ``original_path`` is retained server-side solely for pre-export re-hashing
    and is NEVER passed to generated ``transform.py`` scripts.
    """

    file_id: str
    filename: str
    original_path: str
    staged_path: str
    extension: str
    sheet_name: str | None = None
    modified_at_utc: str
    sha256: str
    size_bytes: int
    source_type: SourceType = "local"
    source_url: str | None = None
    drive_file_id: str | None = None


class ColumnProfile(BaseModel):
    """Bounded statistical summary of a single spreadsheet column."""

    name: str
    inferred_type: InferredColumnType = "string"
    null_count: int = 0
    null_pct: float = 0.0
    unique_count: int = 0
    has_leading_zeros: bool = False
    is_id_like: bool = False
    ambiguous_date_format: bool = False
    format_notes: list[str] = Field(default_factory=list)
    sample_distinct_values: list[str] = Field(default_factory=list)
    masked: bool = False


class FileProfile(BaseModel):
    """Bounded, prompt-injection-hardened profile passed to the LLM layer."""

    file_id: str
    filename: str
    sheet_name: str
    all_sheets: list[str] = Field(default_factory=list)
    detected_header_row: int = 0
    row_count: int = 0
    column_count: int = 0
    columns: list[ColumnProfile] = Field(default_factory=list)
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    profile_warnings: list[str] = Field(default_factory=list)


class ClarificationOption(BaseModel):
    """Optional quick-select choice rendered on a mid-run Clarification Card."""

    label: str
    value: str
    description: str | None = None


class ClarificationRequest(BaseModel):
    """Structured pause payload when the Analyst Agent needs human input."""

    question: str
    reason: str
    options: list[ClarificationOption] = Field(default_factory=list)
    allow_free_text: bool = True
    target_columns: list[str] = Field(default_factory=list)


class PlanStep(BaseModel):
    """Single human-readable transformation step inside a ``PlanSpec``."""

    step_number: int
    description: str


class PlanSpec(BaseModel):
    """Structured transformation specification produced by the Analyst Agent."""

    summary: str
    selected_file_ids: list[str] = Field(default_factory=list)
    primary_file_id: str | None = None
    join_keys: list[str] = Field(default_factory=list)
    steps: list[PlanStep] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class DiagnosticWarning(BaseModel):
    """Structured diagnostic warning rendered on the Approval Card and Diagnostics tab."""

    code: str
    severity: WarningSeverity
    title: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ColumnSummary(BaseModel):
    """Post-execution summary of a single output column."""

    name: str
    dtype: str
    null_count: int
    null_pct: float
    unique_count: int
    is_text_preserved: bool = False


class RunDiagnostics(BaseModel):
    """Deterministic verification output produced by ``verifier.py``."""

    input_row_counts: dict[str, int] = Field(default_factory=dict)
    primary_file_id: str | None = None
    primary_input_rows: int | None = None
    output_rows: int = 0
    output_columns: int = 0
    row_expansion_detected: bool = False
    row_expansion_ratio: float | None = None
    unmatched_join_count: int | None = None
    join_match_rate: float | None = None
    numeric_totals: dict[str, float] = Field(default_factory=dict)
    execution_ms: int = 0
    attempt_count: int = 1
    ast_warnings: list[str] = Field(default_factory=list)
    warnings: list[DiagnosticWarning] = Field(default_factory=list)
    column_summaries: list[ColumnSummary] = Field(default_factory=list)


class StyleRule(BaseModel):
    """Declarative Excel styling rule (Phase 3 seam for safe OpenPyXL color-coding)."""

    rule_type: Literal["row_highlight", "cell_highlight"]
    column: str
    match_value: str | None = None
    fill_hex: str
    font_hex: str | None = None
    label: str | None = None


class StyleSpec(BaseModel):
    """Optional declarative workbook styling specification applied by ``exporter.py``."""

    rules: list[StyleRule] = Field(default_factory=list)
    add_legend_sheet: bool = False


class PreviewRecord(BaseModel):
    """Staged preview snapshot awaiting human approval before deterministic export."""

    preview_id: str
    run_id: str
    created_at_utc: str = Field(default_factory=utc_now_iso)
    route_mode: RouteMode = RouteMode.FAST_PATH
    plan_summary: str
    transform_code: str
    staging_parquet_path: str
    staged_inputs: list[StagedInput] = Field(default_factory=list)
    diagnostics: RunDiagnostics = Field(default_factory=RunDiagnostics)
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    preview_columns: list[str] = Field(default_factory=list)
    style_spec: StyleSpec | None = None


class AuditInputEntry(BaseModel):
    """Source file provenance entry written into ``audit.json``."""

    file_id: str
    filename: str
    sheet: str | None = None
    modified_at_utc: str
    sha256: str
    input_rows: int | None = None
    source_type: SourceType = "local"
    source_url: str | None = None
    drive_file_id: str | None = None


class AuditBundle(BaseModel):
    """Complete tamper-evident audit metadata written to ``audit.json``.

    Never contains API keys, session tokens, or raw row dumps.
    """

    schema_version: str = "1.0"
    app_version: str
    exported_at_utc: str = Field(default_factory=utc_now_iso)
    run_id: str
    preview_id: str
    route_mode: RouteMode
    recipe_id: str | None = None
    user_prompt: str
    clarifications: list[dict[str, str]] = Field(default_factory=list)
    refinements: list[str] = Field(default_factory=list)
    inputs: list[AuditInputEntry] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)
    formula_cells_protected: int = 0
    warnings_acknowledged: list[DiagnosticWarning] = Field(default_factory=list)
    outputs: dict[str, str] = Field(default_factory=dict)
    extra_artifacts: list[str] = Field(default_factory=list)


class ExportResult(BaseModel):
    """Result returned after deterministic export completes."""

    export_dir: str
    output_xlsx_path: str
    transform_py_path: str
    audit_json_path: str
    audit: AuditBundle


class RunRecord(BaseModel):
    """Persistent workflow run state stored in SQLite (``state.db``)."""

    run_id: str
    created_at_utc: str = Field(default_factory=utc_now_iso)
    updated_at_utc: str = Field(default_factory=utc_now_iso)
    status: RunStatus = RunStatus.QUEUED
    route_mode: RouteMode | None = None
    user_prompt: str
    selected_file_ids: list[str] = Field(default_factory=list)
    mask_columns: dict[str, list[str]] = Field(default_factory=dict)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    clarifications: list[dict[str, str]] = Field(default_factory=list)
    refinements: list[str] = Field(default_factory=list)
    pending_clarification: ClarificationRequest | None = None
    latest_preview_id: str | None = None
    export_dir: str | None = None
    error_message: str | None = None

