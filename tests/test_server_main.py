"""End-to-end tests for Step 0.7: FastAPI routes, SSE streaming, Settings/Keyring,
HTTP 409 hash-mismatch refusal, open-path restriction, UI token injection, and ``--self-test``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.main import run_self_test
from app.paths import DATA_DIR_ENV_VAR, AppSettings
from app.security import (
    SESSION_TOKEN_HEADER,
    InMemoryKeyringBackend,
    SecretRedactor,
    SecretStore,
    generate_session_token,
)
from app.server import create_app
from app.state import StateStore


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


async def test_fastapi_full_lifecycle_sse_export_409_and_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    downloads = tmp_path / "Downloads"
    outputs = tmp_path / "Outputs"
    downloads.mkdir()
    outputs.mkdir()
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(data_dir))

    sales_csv = downloads / "sales.csv"
    sales_csv.write_text("staff_id,amount\n00741,100.5\n00742,200.0\n", encoding="utf-8")

    token = generate_session_token()
    redactor = SecretRedactor([token])
    secret_store = SecretStore(backend=InMemoryKeyringBackend(), redactor=redactor)
    settings = AppSettings(
        allowlisted_folders=[str(downloads)],
        output_dir=str(outputs),
    )

    def fake_coder(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        code = """
import pandas as pd
def transform(inputs):
    fid = next(iter(inputs))
    return pd.read_csv(inputs[fid]["path"], dtype={"staff_id": str})
"""
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "plan_summary": "Loaded sales preserving leading-zero staff_id.",
                        "primary_file_id": None,
                        "python_code": code,
                    },
                )
            ]
        )

    def unused_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("Should stay on Fast-Path without anomalies")

    app = create_app(
        session_token=token,
        port=8765,
        settings=settings,
        secret_store=secret_store,
        redactor=redactor,
        state_store=StateStore(db_path=tmp_path / "state.db"),
        staging_root=tmp_path / "staging",
        analyst_model=FunctionModel(unused_model),
        coder_model=FunctionModel(fake_coder),
        critic_model=FunctionModel(unused_model),
    )

    headers = {SESSION_TOKEN_HEADER: token}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8765"
    ) as client:
        # 1. Root UI serves index.html with injected session token.
        r_ui = await client.get("/")
        assert r_ui.status_code == 200
        assert f'window.__SESSION_TOKEN__ = "{token}";' in r_ui.text

        # 2. Settings API stores API key in keyring and NEVER returns raw key.
        fake_key = "AIzaSySecretKeyNeverReturned_123456"
        r_put = await client.put(
            "/api/settings",
            headers=headers,
            json={
                "llm_provider": "gemini",
                "llm_model": "gemini-2.5-flash",
                "allowlisted_folders": [str(downloads)],
                "output_dir": str(outputs),
                "api_key": fake_key,
            },
        )
        assert r_put.status_code == 200
        assert fake_key not in r_put.text
        assert r_put.json()["api_key_status"]["gemini"] is True

        r_get = await client.get("/api/settings", headers=headers)
        assert r_get.status_code == 200
        assert fake_key not in r_get.text
        assert r_get.json()["api_key_status"]["gemini"] is True

        # 3. File discovery & profile endpoint work via opaque file_id.
        r_files = await client.get("/api/files", headers=headers)
        assert r_files.status_code == 200
        files = r_files.json()["files"]
        assert len(files) == 1
        fid = files[0]["file_id"]

        r_prof = await client.get(f"/api/files/{fid}/profile", headers=headers)
        assert r_prof.status_code == 200
        assert r_prof.json()["row_count"] == 2

        # 4. Stream run via SSE -> preview_ready event.
        r_sse = await client.post(
            "/api/runs/stream",
            headers=headers,
            json={"prompt": "Clean sales data", "selected_file_ids": [fid]},
        )
        assert r_sse.status_code == 200
        events = _parse_sse_events(r_sse.text)
        event_names = [name for name, _ in events]
        assert "progress" in event_names
        assert "preview_ready" in event_names
        assert "done" in event_names

        preview_evt = next(data for name, data in events if name == "preview_ready")
        preview_id = preview_evt["preview"]["preview_id"]
        assert preview_evt["preview"]["diagnostics"]["output_rows"] == 2

        # 5. Approve & Export -> 200 with output.xlsx, transform.py, audit.json.
        r_exp = await client.post(
            f"/api/previews/{preview_id}/export",
            headers=headers,
            json={},
        )
        assert r_exp.status_code == 200
        exp_data = r_exp.json()
        assert Path(exp_data["output_xlsx_path"]).exists()
        assert Path(exp_data["audit_json_path"]).exists()
        assert fake_key not in Path(exp_data["audit_json_path"]).read_text(encoding="utf-8")

        # 6. Open-path endpoint blocks paths outside output_dir with 403.
        r_bad_open = await client.post(
            "/api/system/open-path",
            headers=headers,
            json={"path": str(sales_csv)},
        )
        assert r_bad_open.status_code == 403

        # 7. Mutating source file causes HTTP 409 Conflict on export!
        sales_csv.write_text("staff_id,amount\n00741,99999\n", encoding="utf-8")
        r_conflict = await client.post(
            f"/api/previews/{preview_id}/export",
            headers=headers,
            json={},
        )
        assert r_conflict.status_code == 409
        assert r_conflict.json()["code"] == "SOURCE_HASH_MISMATCH"


def test_main_self_test_in_process_and_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "selftest_data"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(data_dir))
    assert run_self_test() == 0
    assert (data_dir / "app.log").exists()

    # Also test running `python -m app.main --self-test` in a real subprocess (mirrors CI!).
    cli_data_dir = tmp_path / "selftest_cli_data"
    proc = subprocess.run(
        [sys.executable, "-m", "app.main", "--self-test"],
        env={**dict(os.environ), DATA_DIR_ENV_VAR: str(cli_data_dir)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert (cli_data_dir / "app.log").exists()
