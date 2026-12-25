"""Unit tests for Step 0.1 foundation: paths, settings, models, and SQLite state."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app._version import VERSION
from app.agent.models import (
    ClarificationOption,
    ClarificationRequest,
    PreviewRecord,
    RouteMode,
    RunDiagnostics,
    RunStatus,
    StyleRule,
    StyleSpec,
)
from app.paths import (
    DATA_DIR_ENV_VAR,
    AppSettings,
    _assert_no_secret_keys,
    get_bundle_dir,
    get_data_dir,
    get_settings_path,
    get_staging_root,
    load_settings,
    save_settings,
)
from app.state import StateStore


def test_version_and_bundle_dir() -> None:
    assert VERSION == "0.0.0-dev"
    bundle_dir = get_bundle_dir()
    assert (bundle_dir / "app" / "__init__.py").exists()


def test_data_dir_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_dir = tmp_path / "custom-agent-data"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(custom_dir))

    resolved = get_data_dir()
    assert resolved == custom_dir.resolve()
    assert resolved.is_dir()
    assert get_staging_root().is_dir()


def test_settings_defaults_and_atomic_roundtrip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(tmp_path / "data"))

    defaults = load_settings()
    assert defaults.llm_provider == "gemini"
    assert defaults.llm_model == "gemini-2.5-flash"
    assert defaults.sandbox_timeout_sec == 60
    assert defaults.mask_sensitive_default is False

    folder_a = tmp_path / "in_a"
    folder_a.mkdir()
    out_dir = tmp_path / "outputs"

    updated = AppSettings(
        llm_provider="gemini",
        llm_model="gemini-2.5-pro",
        allowlisted_folders=[str(folder_a), str(folder_a)],
        output_dir=str(out_dir),
        sandbox_timeout_sec=90,
        mask_sensitive_default=True,
    )
    saved_path = save_settings(updated)
    assert saved_path == get_settings_path()

    reloaded = load_settings()
    assert reloaded.llm_model == "gemini-2.5-pro"
    assert reloaded.allowlisted_folders == [str(folder_a.resolve())]
    assert reloaded.output_dir == str(out_dir.resolve())
    assert reloaded.sandbox_timeout_sec == 90
    assert reloaded.mask_sensitive_default is True

    # Verify zero secret keys exist in settings.json on disk.
    raw = json.loads(saved_path.read_text(encoding="utf-8"))
    for forbidden in ("api_key", "token", "password", "secret"):
        assert forbidden not in raw


def test_forbidden_secret_key_guard() -> None:
    with pytest.raises(ValueError, match="Refusing to persist secret key"):
        _assert_no_secret_keys({"llm_provider": "gemini", "api_key": "sk-test"})


def test_state_store_pause_resume_preview_and_export(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    store = StateStore(db_path=db_path)

    run = store.create_run(
        user_prompt="Merge sales and customers on staff_id",
        selected_file_ids=["f_aaa", "f_bbb"],
        route_mode=RouteMode.FULL_MULTI_STEP,
    )
    assert run.status == RunStatus.RUNNING

    clarification = ClarificationRequest(
        question="Are dates in DD/MM/YYYY or MM/DD/YYYY format?",
        reason="All sampled dates have day and month <= 12.",
        options=[
            ClarificationOption(label="DD/MM/YYYY (Day first)", value="DD/MM/YYYY"),
            ClarificationOption(label="MM/DD/YYYY (Month first)", value="MM/DD/YYYY"),
        ],
        target_columns=["invoice_date"],
    )
    paused = store.pause_for_clarification(run.run_id, clarification)
    assert paused.status == RunStatus.AWAITING_CLARIFICATION
    assert paused.pending_clarification is not None

    # Simulate app restart by opening a fresh StateStore instance on the same SQLite DB.
    restarted_store = StateStore(db_path=db_path)
    loaded = restarted_store.get_run(run.run_id)
    assert loaded is not None
    assert loaded.status == RunStatus.AWAITING_CLARIFICATION
    assert loaded.pending_clarification is not None
    assert loaded.pending_clarification.question == clarification.question

    resumed = restarted_store.record_clarification_answer(run.run_id, "DD/MM/YYYY")
    assert resumed.status == RunStatus.RUNNING
    assert resumed.pending_clarification is None
    assert len(resumed.clarifications) == 1
    assert resumed.clarifications[0]["answer"] == "DD/MM/YYYY"

    preview = PreviewRecord(
        preview_id="prev_001",
        run_id=run.run_id,
        route_mode=RouteMode.FULL_MULTI_STEP,
        plan_summary="Merged sales with deduplicated customers on staff_id.",
        transform_code="def transform(inputs):\n    pass\n",
        staging_parquet_path=str(tmp_path / "staging.parquet"),
        diagnostics=RunDiagnostics(output_rows=120, output_columns=6),
        preview_rows=[{"staff_id": "00123", "amount": 500.0}],
        preview_columns=["staff_id", "amount"],
        style_spec=StyleSpec(
            rules=[
                StyleRule(
                    rule_type="row_highlight",
                    column="status",
                    match_value="MISMATCH",
                    fill_hex="#FFE5E5",
                )
            ]
        ),
    )
    restarted_store.save_preview(preview)

    after_preview = restarted_store.get_run(run.run_id)
    assert after_preview is not None
    assert after_preview.status == RunStatus.AWAITING_APPROVAL
    assert after_preview.latest_preview_id == "prev_001"

    loaded_preview = restarted_store.get_preview("prev_001")
    assert loaded_preview is not None
    assert loaded_preview.diagnostics.output_rows == 120
    assert loaded_preview.style_spec is not None
    assert loaded_preview.style_spec.rules[0].fill_hex == "#FFE5E5"

    exported = restarted_store.mark_exported(run.run_id, str(tmp_path / "out_bundle"))
    assert exported.status == RunStatus.EXPORTED
    assert exported.export_dir == str(tmp_path / "out_bundle")

    events = restarted_store.get_events(run.run_id)
    event_types = [e["event_type"] for e in events]
    assert event_types == [
        "awaiting_clarification",
        "clarification_answered",
        "preview_ready",
        "exported",
    ]

