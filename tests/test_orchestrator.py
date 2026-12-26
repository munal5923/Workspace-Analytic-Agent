"""Unit & integration tests for Step 0.6: Pydantic AI multi-role orchestrator.

Exercises all 5 Phase 0 components using deterministic ``FunctionModel`` mocks
(zero live API calls):
1. Deterministic Path Router (Fast-Path vs. Full Multi-Step Path)
2. Analyst / Explorer Agent (real read-only StagedExplorer tool calls + SQLite pause/resume)
3. Coder Agent (bounded 3-retry traceback & AST self-correction loop)
4. Deterministic Verifier (silent bug detection)
5. Conditional Critic Agent (automatic Fast-Path escalation + 1-pass repair)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel

from app.agent.exporter import ExcelExportSink
from app.agent.models import (
    ColumnProfile,
    FileProfile,
    RouteMode,
    RunStatus,
)
from app.agent.orchestrator import (
    AnalyticsOrchestrator,
    MissingApiKeyError,
    ProgressEvent,
    build_pydantic_ai_model,
    choose_route_mode,
)
from app.agent.tools_local import FileRegistry
from app.paths import AppSettings
from app.security import InMemoryKeyringBackend, SecretStore
from app.state import StateStore


def _structured_response(info: AgentInfo, payload: dict[str, Any]) -> ModelResponse:
    """Return a ModelResponse invoking Pydantic AI's structured output tool."""
    out_tool_name = info.output_tools[0].name
    return ModelResponse(parts=[ToolCallPart(tool_name=out_tool_name, args=payload)])


def test_deterministic_path_router_fast_vs_full() -> None:
    clean_a = FileProfile(
        file_id="f_a",
        filename="sales.csv",
        sheet_name="CSV",
        all_sheets=["CSV"],
        detected_header_row=0,
        row_count=10,
        column_count=2,
        columns=[
            ColumnProfile(name="id", inferred_type="integer"),
            ColumnProfile(name="amount", inferred_type="float"),
        ],
    )
    clean_b = FileProfile(
        file_id="f_b",
        filename="regions.csv",
        sheet_name="CSV",
        all_sheets=["CSV"],
        detected_header_row=0,
        row_count=5,
        column_count=2,
        columns=[
            ColumnProfile(name="id", inferred_type="integer"),
            ColumnProfile(name="region", inferred_type="string"),
        ],
    )

    fast = choose_route_mode([clean_a, clean_b], "Merge sales and regions on id")
    assert fast.mode == RouteMode.FAST_PATH

    # Trigger 1: chat discovery
    full_disc = choose_route_mode([clean_a], "Clean sales", discovery_used=True)
    assert full_disc.mode == RouteMode.FULL_MULTI_STEP

    # Trigger 2: ambiguous date format
    ambig = clean_a.model_copy(
        update={
            "columns": [
                ColumnProfile(
                    name="tx_date",
                    inferred_type="date",
                    ambiguous_date_format=True,
                )
            ]
        }
    )
    full_date = choose_route_mode([ambig], "Parse tx_date")
    assert full_date.mode == RouteMode.FULL_MULTI_STEP
    assert any("ambiguous date" in r for r in full_date.reasons)

    # Trigger 3: complex reconciliation keyword
    full_kw = choose_route_mode([clean_a, clean_b], "Reconcile discrepancies between tables")
    assert full_kw.mode == RouteMode.FULL_MULTI_STEP


def test_build_pydantic_ai_model_providers_and_missing_key() -> None:
    store = SecretStore(backend=InMemoryKeyringBackend())
    settings = AppSettings(llm_provider="gemini", llm_model="gemini-2.5-flash")

    with pytest.raises(MissingApiKeyError):
        build_pydantic_ai_model(settings, store)

    store.set_llm_api_key("gemini", "fake-gemini-key")
    assert isinstance(build_pydantic_ai_model(settings, store), GoogleModel)

    store.set_llm_api_key("openai", "fake-openai-key")
    openai_settings = AppSettings(llm_provider="openai", llm_model="gpt-4o-mini")
    assert isinstance(build_pydantic_ai_model(openai_settings, store), OpenAIChatModel)

    store.set_llm_api_key("anthropic", "fake-anthropic-key")
    anth_settings = AppSettings(
        llm_provider="anthropic", llm_model="claude-3-5-sonnet-latest"
    )
    assert isinstance(build_pydantic_ai_model(anth_settings, store), AnthropicModel)


async def test_fast_path_three_retry_self_correction_and_export(tmp_path: Path) -> None:
    downloads = tmp_path / "Downloads"
    staging = tmp_path / "staging"
    output_dir = tmp_path / "outputs"
    downloads.mkdir()

    (downloads / "orders.csv").write_text(
        "order_id,amount\n101,50.0\n102,75.5\n", encoding="utf-8"
    )
    (downloads / "status.csv").write_text(
        "order_id,status\n101,PAID\n102,PENDING\n", encoding="utf-8"
    )

    registry = FileRegistry([downloads])
    by_name = {m.filename: m.file_id for m in registry.refresh()}
    orders_id = by_name["orders.csv"]
    status_id = by_name["status.csv"]

    state_store = StateStore(db_path=tmp_path / "state.db")
    settings = AppSettings(allowlisted_folders=[str(downloads)], output_dir=str(output_dir))
    secret_store = SecretStore(backend=InMemoryKeyringBackend())

    analyst_calls = 0
    critic_calls = 0
    coder_attempts: list[int] = []

    def fake_analyst(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal analyst_calls
        analyst_calls += 1
        raise AssertionError("Analyst must be skipped on clean Fast-Path!")

    def fake_critic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal critic_calls
        critic_calls += 1
        raise AssertionError("Critic must not run when verification is clean!")

    def fake_coder(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempt = len(coder_attempts) + 1
        coder_attempts.append(attempt)

        if attempt == 1:
            # Fails at runtime with KeyError.
            code = f"""
import pandas as pd
def transform(inputs):
    df = pd.read_csv(inputs["{orders_id}"]["path"])
    return df[["missing_col"]]
"""
        elif attempt == 2:
            # Fails pre-flight AST check due to disallowed import.
            code = """
import requests
import pandas as pd
def transform(inputs):
    return pd.DataFrame({"x": [1]})
"""
        else:
            # Attempt 3 succeeds cleanly!
            code = f"""
import pandas as pd
def transform(inputs):
    left = pd.read_csv(inputs["{orders_id}"]["path"], dtype={{"order_id": str}})
    right = pd.read_csv(inputs["{status_id}"]["path"], dtype={{"order_id": str}})
    return left.merge(right, on="order_id", how="left")
"""
        return _structured_response(
            info,
            {
                "plan_summary": "Merged orders and status on order_id.",
                "primary_file_id": orders_id,
                "python_code": code,
            },
        )

    orchestrator = AnalyticsOrchestrator(
        registry=registry,
        state_store=state_store,
        settings=settings,
        secret_store=secret_store,
        staging_root=staging,
        analyst_model=FunctionModel(fake_analyst),
        coder_model=FunctionModel(fake_coder),
        critic_model=FunctionModel(fake_critic),
    )

    events: list[ProgressEvent] = []
    outcome = await orchestrator.start_run(
        "Merge orders and status on order_id",
        selected_file_ids=[orders_id, status_id],
        on_progress=events.append,
    )

    assert analyst_calls == 0
    assert critic_calls == 0
    assert coder_attempts == [1, 2, 3]
    assert outcome.status == RunStatus.AWAITING_APPROVAL, outcome.error
    assert outcome.route_decision is not None
    assert outcome.route_decision.mode == RouteMode.FAST_PATH
    assert outcome.preview is not None
    assert outcome.preview.diagnostics.attempt_count == 3
    assert outcome.preview.diagnostics.output_rows == 2
    assert outcome.preview.diagnostics.join_match_rate == 100.0

    stages = [e.stage for e in events]
    assert "routing" in stages
    assert "repairing" in stages
    assert "verifying" in stages
    assert "ready_for_approval" in stages

    # Complete the human approval -> deterministic export loop!
    export_res = ExcelExportSink().export(outcome.preview, outcome.run, output_dir)
    state_store.mark_exported(outcome.run.run_id, export_res.export_dir)
    assert Path(export_res.output_xlsx_path).exists()
    assert Path(export_res.audit_json_path).exists()


async def test_full_path_exploration_tool_and_clarification_pause_resume(
    tmp_path: Path,
) -> None:
    downloads = tmp_path / "Downloads"
    staging = tmp_path / "staging"
    downloads.mkdir()

    (downloads / "invoices.csv").write_text(
        "inv_id,inv_date,amount\n001,03/04/2026,100\n002,05/11/2026,200\n",
        encoding="utf-8",
    )

    registry = FileRegistry([downloads])
    inv_id = registry.refresh()[0].file_id

    state_store = StateStore(db_path=tmp_path / "state.db")
    settings = AppSettings(allowlisted_folders=[str(downloads)], output_dir=str(tmp_path / "out"))
    secret_store = SecretStore(backend=InMemoryKeyringBackend())

    tool_returned_payloads: list[dict[str, Any]] = []

    def fake_analyst(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Check if user already answered the date clarification.
        full_text = "\n".join(
            str(getattr(part, "content", ""))
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        )
        if "DD/MM/YYYY" in full_text and "PREVIOUSLY ANSWERED CLARIFICATIONS" in full_text:
            return _structured_response(
                info,
                {
                    "action": "plan",
                    "plan": {
                        "summary": "Parse inv_date as DD/MM/YYYY and preserve inv_id leading zeros.",
                        "selected_file_ids": [inv_id],
                        "primary_file_id": inv_id,
                        "join_keys": [],
                        "steps": [
                            {"step_number": 1, "description": "Read invoices with inv_id as string"},
                            {"step_number": 2, "description": "Parse inv_date with dayfirst=True"},
                        ],
                        "assumptions": ["User confirmed DD/MM/YYYY"],
                    },
                },
            )

        # First call: invoke real read-only `inspect_date_formats` tool!
        tool_returns = [
            part
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
            if isinstance(part, ToolReturnPart)
        ]
        if not tool_returns:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="inspect_date_formats",
                        args={"file_id": inv_id, "column": "inv_date"},
                    )
                ]
            )

        # Second call after receiving real tool output: inspect result and pause for clarification!
        ret_content = tool_returns[-1].content
        if isinstance(ret_content, str):
            ret_content = json.loads(ret_content)
        tool_returned_payloads.append(ret_content)
        assert ret_content["is_ambiguous_dmy_vs_mdy"] is True

        return _structured_response(
            info,
            {
                "action": "clarify",
                "clarification": {
                    "question": "Are inv_date values formatted as DD/MM/YYYY or MM/DD/YYYY?",
                    "reason": "All sampled dates have day and month <= 12.",
                    "options": [
                        {"label": "DD/MM/YYYY", "value": "DD/MM/YYYY"},
                        {"label": "MM/DD/YYYY", "value": "MM/DD/YYYY"},
                    ],
                    "allow_free_text": True,
                    "target_columns": ["inv_date"],
                },
            },
        )

    def fake_coder(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        code = f"""
import pandas as pd
def transform(inputs):
    df = pd.read_csv(inputs["{inv_id}"]["path"], dtype={{"inv_id": str}})
    df["inv_date"] = pd.to_datetime(df["inv_date"], dayfirst=True).dt.strftime("%Y-%m-%d")
    return df
"""
        return _structured_response(
            info,
            {
                "plan_summary": "Parsed inv_date using DD/MM/YYYY into ISO format.",
                "primary_file_id": inv_id,
                "python_code": code,
            },
        )

    def fake_critic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("No anomalies expected after clarification")

    orchestrator = AnalyticsOrchestrator(
        registry=registry,
        state_store=state_store,
        settings=settings,
        secret_store=secret_store,
        staging_root=staging,
        analyst_model=FunctionModel(fake_analyst),
        coder_model=FunctionModel(fake_coder),
        critic_model=FunctionModel(fake_critic),
    )

    # Phase 1: Start run -> routes to FULL_MULTI_STEP -> calls tool -> pauses for clarification!
    paused = await orchestrator.start_run(
        "Standardize invoice dates to YYYY-MM-DD",
        selected_file_ids=[inv_id],
    )
    assert paused.status == RunStatus.AWAITING_CLARIFICATION
    assert paused.route_decision is not None
    assert paused.route_decision.mode == RouteMode.FULL_MULTI_STEP
    assert paused.clarification is not None
    assert "DD/MM/YYYY" in paused.clarification.question
    assert len(tool_returned_payloads) == 1

    # Phase 2: Resume paused SQLite run with user answer -> completes to AWAITING_APPROVAL!
    resumed = await orchestrator.resume_after_clarification(
        paused.run.run_id, "DD/MM/YYYY"
    )
    assert resumed.status == RunStatus.AWAITING_APPROVAL
    assert resumed.preview is not None
    assert resumed.preview.preview_rows[0]["inv_id"] == "001"
    assert resumed.preview.preview_rows[0]["inv_date"] == "2026-04-03"


async def test_fast_path_escalates_to_critic_and_repairs_row_expansion_and_refines(
    tmp_path: Path,
) -> None:
    downloads = tmp_path / "Downloads"
    staging = tmp_path / "staging"
    downloads.mkdir()

    (downloads / "sales.csv").write_text(
        "emp_id,amount\n1,100\n2,200\n3,300\n", encoding="utf-8"
    )
    # Duplicate emp_id=1 in lookup causes silent row expansion if not deduplicated!
    (downloads / "depts.csv").write_text(
        "emp_id,dept\n1,Finance\n1,Audit\n2,Ops\n3,IT\n", encoding="utf-8"
    )

    registry = FileRegistry([downloads])
    by_name = {m.filename: m.file_id for m in registry.refresh()}
    sales_id = by_name["sales.csv"]
    depts_id = by_name["depts.csv"]

    state_store = StateStore(db_path=tmp_path / "state.db")
    settings = AppSettings(allowlisted_folders=[str(downloads)], output_dir=str(tmp_path / "out"))
    secret_store = SecretStore(backend=InMemoryKeyringBackend())

    coder_calls = 0
    critic_calls = 0

    def fake_analyst(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("Should start on Fast-Path!")

    def fake_coder(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal coder_calls
        coder_calls += 1
        prompt_text = "\n".join(
            str(getattr(part, "content", ""))
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        )

        if "Filter to amount >= 200" in prompt_text:
            code = f"""
import pandas as pd
def transform(inputs):
    left = pd.read_csv(inputs["{sales_id}"]["path"])
    right = pd.read_csv(inputs["{depts_id}"]["path"]).drop_duplicates(subset=["emp_id"])
    merged = left.merge(right, on="emp_id", how="left")
    return merged[merged["amount"] >= 200]
"""
            summary = "Merged deduplicated departments and filtered to amount >= 200."
        elif "drop_duplicates" in prompt_text:
            code = f"""
import pandas as pd
def transform(inputs):
    left = pd.read_csv(inputs["{sales_id}"]["path"])
    right = pd.read_csv(inputs["{depts_id}"]["path"]).drop_duplicates(subset=["emp_id"])
    return left.merge(right, on="emp_id", how="left")
"""
            summary = "Deduplicated depts on emp_id before left-joining sales."
        else:
            # First attempt forgets to deduplicate lookup -> silent row expansion!
            code = f"""
import pandas as pd
def transform(inputs):
    left = pd.read_csv(inputs["{sales_id}"]["path"])
    right = pd.read_csv(inputs["{depts_id}"]["path"])
    return left.merge(right, on="emp_id", how="left")
"""
            summary = "Merged sales and depts on emp_id."

        return _structured_response(
            info,
            {
                "plan_summary": summary,
                "primary_file_id": sales_id,
                "python_code": code,
            },
        )

    def fake_critic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal critic_calls
        critic_calls += 1
        return _structured_response(
            info,
            {
                "action": "repair",
                "diagnosis": "Duplicate emp_id rows in depts.csv caused row expansion (4 vs 3).",
                "repair_instructions": "Call drop_duplicates(subset=['emp_id']) on depts before merging.",
            },
        )

    orchestrator = AnalyticsOrchestrator(
        registry=registry,
        state_store=state_store,
        settings=settings,
        secret_store=secret_store,
        staging_root=staging,
        analyst_model=FunctionModel(fake_analyst),
        coder_model=FunctionModel(fake_coder),
        critic_model=FunctionModel(fake_critic),
    )

    outcome = await orchestrator.start_run(
        "Merge sales and depts on emp_id",
        selected_file_ids=[sales_id, depts_id],
    )
    assert outcome.status == RunStatus.AWAITING_APPROVAL, outcome.error
    assert critic_calls == 1
    assert coder_calls == 2
    assert outcome.preview is not None
    # Row expansion silently fixed before Approval Card!
    assert outcome.preview.diagnostics.output_rows == 3
    assert outcome.preview.diagnostics.row_expansion_detected is False
    assert outcome.preview.diagnostics.numeric_totals["amount"] == 600.0

    # Follow-up conversational refinement on the approved/pending preview:
    refined = await orchestrator.refine_run(
        outcome.run.run_id, "Filter to amount >= 200"
    )
    assert refined.status == RunStatus.AWAITING_APPROVAL
    assert refined.preview is not None
    assert refined.preview.diagnostics.output_rows == 2
    assert refined.run.refinements == ["Filter to amount >= 200"]


async def test_hybrid_selection_adds_explicitly_mentioned_file_from_prompt(
    tmp_path: Path,
) -> None:
    downloads = tmp_path / "Downloads"
    staging = tmp_path / "staging"
    downloads.mkdir()

    (downloads / "board_fac.csv").write_text(
        "id,board_name\n101,Central Clinic\n102,North Health\n", encoding="utf-8"
    )
    (downloads / "hefa_hfc_fac.csv").write_text(
        "hefa_id,hfc_name\n101,Central Clinic HFC\n102,North Health HFC\n",
        encoding="utf-8",
    )
    (downloads / "SCM Staging Area - Hefa list.csv").write_text(
        "hefa_id,scm_name\n101,Central Clinic SCM\n102,North Health SCM\n",
        encoding="utf-8",
    )
    # Unrelated 4th file must NOT be pulled in.
    (downloads / "unrelated_budget.csv").write_text("x,y\n1,2\n", encoding="utf-8")

    registry = FileRegistry([downloads])
    by_name = {m.filename: m.file_id for m in registry.refresh()}
    board_id = by_name["board_fac.csv"]
    hfc_id = by_name["hefa_hfc_fac.csv"]
    scm_id = by_name["SCM Staging Area - Hefa list.csv"]

    state_store = StateStore(db_path=tmp_path / "state.db")
    settings = AppSettings(
        allowlisted_folders=[str(downloads)], output_dir=str(tmp_path / "out")
    )
    secret_store = SecretStore(backend=InMemoryKeyringBackend())

    def fake_analyst(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _structured_response(
            info,
            {
                "action": "plan",
                "plan": {
                    "summary": "Inner merge all 3 facility files on id/hefa_id.",
                    "selected_file_ids": [board_id, hfc_id, scm_id],
                    "primary_file_id": board_id,
                    "join_keys": ["id", "hefa_id"],
                    "steps": [{"step_number": 1, "description": "Inner join 3 files"}],
                    "assumptions": [],
                },
            },
        )

    def fake_coder(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        code = f"""
import pandas as pd
def transform(inputs):
    assert len(inputs) == 3, f"Expected 3 staged inputs, got {{len(inputs)}}"
    a = pd.read_csv(inputs["{board_id}"]["path"], dtype=str).rename(columns={{"id": "uid"}})
    b = pd.read_csv(inputs["{hfc_id}"]["path"], dtype=str).rename(columns={{"hefa_id": "uid"}})
    c = pd.read_csv(inputs["{scm_id}"]["path"], dtype=str).rename(columns={{"hefa_id": "uid"}})
    return a.merge(b, on="uid", how="inner").merge(c, on="uid", how="inner")
"""
        return _structured_response(
            info,
            {
                "plan_summary": "Inner merged board_fac, hefa_hfc_fac, and SCM Staging Area - Hefa list.",
                "primary_file_id": board_id,
                "python_code": code,
            },
        )

    def unused_critic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("Clean 3-file merge should not trigger critic")

    orchestrator = AnalyticsOrchestrator(
        registry=registry,
        state_store=state_store,
        settings=settings,
        secret_store=secret_store,
        staging_root=staging,
        analyst_model=FunctionModel(fake_analyst),
        coder_model=FunctionModel(fake_coder),
        critic_model=FunctionModel(unused_critic),
    )

    events: list[ProgressEvent] = []
    outcome = await orchestrator.start_run(
        'Based on my selected files and this "SCM Staging Area - Hefa list.csv" '
        "extract the facility names using an inner merge on id/hefa_id.",
        selected_file_ids=[board_id, hfc_id],
        on_progress=events.append,
    )

    assert outcome.status == RunStatus.AWAITING_APPROVAL, outcome.error
    assert outcome.preview is not None
    staged_names = [s.filename for s in outcome.preview.staged_inputs]
    assert staged_names == [
        "board_fac.csv",
        "hefa_hfc_fac.csv",
        "SCM Staging Area - Hefa list.csv",
    ]
    assert "unrelated_budget.csv" not in staged_names
    assert outcome.preview.diagnostics.output_rows == 2
    assert any(
        e.stage == "discovering" and "SCM Staging Area - Hefa list.csv" in e.message
        for e in events
    )


async def test_contextual_llm_file_resolver_handles_typos_and_ambiguous_clarification(
    tmp_path: Path,
) -> None:
    downloads = tmp_path / "Downloads"
    staging = tmp_path / "staging"
    downloads.mkdir()

    (downloads / "board_fac.csv").write_text(
        "id,board_name\n101,Central Clinic\n", encoding="utf-8"
    )
    (downloads / "SCM Staging Area - Hefa list.csv").write_text(
        "hefa_id,scm_name\n101,Central Clinic SCM\n", encoding="utf-8"
    )
    # Shorter decoy that character-ratio fuzzy matching (difflib) might mis-score!
    (downloads / "hefa_2024.csv").write_text(
        "hefa_id,old_name\n101,Legacy\n", encoding="utf-8"
    )

    registry = FileRegistry([downloads])
    by_name = {m.filename: m.file_id for m in registry.refresh()}
    board_id = by_name["board_fac.csv"]
    scm_id = by_name["SCM Staging Area - Hefa list.csv"]
    old_id = by_name["hefa_2024.csv"]

    state_store = StateStore(db_path=tmp_path / "state.db")
    settings = AppSettings(
        allowlisted_folders=[str(downloads)], output_dir=str(tmp_path / "out")
    )
    secret_store = SecretStore(backend=InMemoryKeyringBackend())

    # Scenario A: Typo in quoted filename ("SCM Stagin Area - Hefa list.csv") -> LLM resolves exact file_id!
    def fake_resolver_typo(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Verify catalog sent to resolver contains metadata ONLY (no cell values like "Central Clinic").
        prompt_text = "\n".join(
            str(getattr(part, "content", ""))
            for msg in messages
            if isinstance(msg, ModelRequest)
            for part in msg.parts
        )
        assert "Central Clinic" not in prompt_text
        assert "SCM Staging Area - Hefa list.csv" in prompt_text
        return _structured_response(
            info,
            {
                "action": "select",
                "additional_file_ids": [scm_id, "f_invented_ignored"],
                "reasoning": "Matched typo 'SCM Stagin Area - Hefa list.csv' to 'SCM Staging Area - Hefa list.csv'.",
            },
        )

    def fake_analyst(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _structured_response(
            info,
            {
                "action": "plan",
                "plan": {
                    "summary": "Inner join board_fac and SCM Staging Area - Hefa list.",
                    "selected_file_ids": [board_id, scm_id],
                    "primary_file_id": board_id,
                    "join_keys": ["id", "hefa_id"],
                    "steps": [{"step_number": 1, "description": "Inner merge"}],
                    "assumptions": [],
                },
            },
        )

    def fake_coder(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        code = f"""
import pandas as pd
def transform(inputs):
    a = pd.read_csv(inputs["{board_id}"]["path"], dtype=str).rename(columns={{"id": "uid"}})
    b = pd.read_csv(inputs["{scm_id}"]["path"], dtype=str).rename(columns={{"hefa_id": "uid"}})
    return a.merge(b, on="uid", how="inner")
"""
        return _structured_response(
            info,
            {
                "plan_summary": "Merged board_fac with SCM Staging Area - Hefa list.",
                "primary_file_id": board_id,
                "python_code": code,
            },
        )

    def unused_critic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("No critic needed")

    orch_typo = AnalyticsOrchestrator(
        registry=registry,
        state_store=state_store,
        settings=settings,
        secret_store=secret_store,
        staging_root=staging,
        file_resolver_model=FunctionModel(fake_resolver_typo),
        analyst_model=FunctionModel(fake_analyst),
        coder_model=FunctionModel(fake_coder),
        critic_model=FunctionModel(unused_critic),
    )

    out_a = await orch_typo.start_run(
        'Merge selected file with "SCM Stagin Area - Hefa list.csv"',
        selected_file_ids=[board_id],
    )
    assert out_a.status == RunStatus.AWAITING_APPROVAL, out_a.error
    assert out_a.preview is not None
    staged_a = [s.filename for s in out_a.preview.staged_inputs]
    assert staged_a == ["board_fac.csv", "SCM Staging Area - Hefa list.csv"]
    assert "hefa_2024.csv" not in staged_a

    # Scenario B: Ambiguous mention ("the hefa file") -> pauses for Clarification Card -> resumes with chosen file!
    def fake_resolver_ambig(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _structured_response(
            info,
            {
                "action": "clarify",
                "additional_file_ids": [],
                "clarification": {
                    "question": "Which Hefa file should I include?",
                    "reason": "Two matching Hefa files were found in Downloads.",
                    "options": [
                        {
                            "label": "SCM Staging Area - Hefa list.csv",
                            "value": "SCM Staging Area - Hefa list.csv",
                        },
                        {"label": "hefa_2024.csv", "value": "hefa_2024.csv"},
                    ],
                    "allow_free_text": True,
                },
                "reasoning": f"Both {scm_id} and {old_id} match 'hefa'.",
            },
        )

    orch_ambig = AnalyticsOrchestrator(
        registry=registry,
        state_store=state_store,
        settings=settings,
        secret_store=secret_store,
        staging_root=staging,
        file_resolver_model=FunctionModel(fake_resolver_ambig),
        analyst_model=FunctionModel(fake_analyst),
        coder_model=FunctionModel(fake_coder),
        critic_model=FunctionModel(unused_critic),
    )

    paused = await orch_ambig.start_run(
        "Merge selected file along with the hefa file",
        selected_file_ids=[board_id],
    )
    assert paused.status == RunStatus.AWAITING_CLARIFICATION
    assert paused.clarification is not None
    assert "Which Hefa file" in paused.clarification.question

    resumed = await orch_ambig.resume_after_clarification(
        paused.run.run_id, "SCM Staging Area - Hefa list.csv"
    )
    assert resumed.status == RunStatus.AWAITING_APPROVAL, resumed.error
    assert resumed.preview is not None
    assert [s.filename for s in resumed.preview.staged_inputs] == [
        "board_fac.csv",
        "SCM Staging Area - Hefa list.csv",
    ]



