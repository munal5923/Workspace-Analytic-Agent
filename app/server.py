"""Local FastAPI server, SSE progress streaming, preview/approval/export APIs.

Security invariants:
- Protected by ``LocalhostSecurityMiddleware`` (strict Host/Origin check +
  ``X-Session-Token`` required on all ``/api/*`` endpoints, zero wildcard CORS).
- Clients only address files by opaque ``file_id``; raw paths are never trusted.
- ``POST /api/previews/{preview_id}/export`` returns HTTP 409 Conflict if any
  original source file's SHA-256 changed since preview creation.
- ``POST /api/system/open-path`` strictly validates that the target sits inside
  the configured ``output_dir``.
- ``GET /api/settings`` never returns raw API keys (only ``has_api_key`` booleans).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from pydantic_ai.models import Model

from app._version import VERSION
from app.agent.exporter import (
    ExcelExportSink,
    ExportError,
    SourceHashMismatchError,
    StagingArtifactMissingError,
)
from app.agent.models import RunStatus
from app.agent.orchestrator import (
    AnalyticsOrchestrator,
    OrchestratorOutcome,
    ProgressEvent,
)
from app.agent.profiler import profile_file
from app.agent.tools_local import FileRegistry
from app.paths import (
    AppSettings,
    LLMProvider,
    get_ui_index_path,
    is_frozen,
    load_settings,
    save_settings,
)
from app.security import (
    LocalhostSecurityMiddleware,
    PathNotAllowedError,
    SecretRedactor,
    SecretStorageError,
    SecretStore,
    generate_session_token,
    validate_output_open_path,
)
from app.state import StateStore

logger = logging.getLogger(__name__)

_TOKEN_PLACEHOLDER = "/*__SESSION_TOKEN_INJECTION__*/"
_ALL_PROVIDERS: tuple[LLMProvider, ...] = (
    "gemini",
    "openai",
    "anthropic",
    "openai_compatible",
)


class RunStreamRequest(BaseModel):
    prompt: str = Field(min_length=1)
    selected_file_ids: list[str] = Field(default_factory=list)
    sheet_overrides: dict[str, str] = Field(default_factory=dict)
    header_overrides: dict[str, int] = Field(default_factory=dict)
    mask_columns: dict[str, list[str]] = Field(default_factory=dict)


class ClarifyRequest(BaseModel):
    answer: str = Field(min_length=1)
    sheet_overrides: dict[str, str] = Field(default_factory=dict)
    header_overrides: dict[str, int] = Field(default_factory=dict)


class RefineRequest(BaseModel):
    prompt: str = Field(min_length=1)
    sheet_overrides: dict[str, str] = Field(default_factory=dict)
    header_overrides: dict[str, int] = Field(default_factory=dict)


class ExportRequest(BaseModel):
    slug: str | None = None


class OpenPathRequest(BaseModel):
    path: str = Field(min_length=1)


class SettingsUpdateRequest(BaseModel):
    llm_provider: LLMProvider
    llm_model: str = Field(min_length=1)
    llm_base_url: str | None = None
    allowlisted_folders: list[str] = Field(default_factory=list)
    output_dir: str = Field(min_length=1)
    sandbox_timeout_sec: int = Field(default=60, ge=5, le=600)
    sandbox_memory_mb: int = Field(default=2048, ge=256, le=16384)
    mask_sensitive_default: bool = False
    api_key: str | None = None
    clear_api_key: bool = False


@dataclass
class AppContext:
    """Shared runtime services attached to ``app.state.ctx``."""

    session_token: str
    settings: AppSettings
    redactor: SecretRedactor
    secret_store: SecretStore
    registry: FileRegistry
    state_store: StateStore
    export_sink: ExcelExportSink
    staging_root: Path | None = None
    folder_picker: Callable[[], str | None] | None = None
    analyst_model: Model | None = None
    coder_model: Model | None = None
    critic_model: Model | None = None

    def create_orchestrator(self) -> AnalyticsOrchestrator:
        return AnalyticsOrchestrator(
            registry=self.registry,
            state_store=self.state_store,
            settings=self.settings,
            secret_store=self.secret_store,
            staging_root=self.staging_root,
            analyst_model=self.analyst_model,
            coder_model=self.coder_model,
            critic_model=self.critic_model,
        )

    def api_key_status_map(self) -> dict[str, bool]:
        status: dict[str, bool] = {}
        for prov in _ALL_PROVIDERS:
            try:
                status[prov] = self.secret_store.has_llm_api_key(prov)
            except SecretStorageError:
                status[prov] = False
        return status

    def active_secrets_for_guard(self) -> list[str]:
        secrets_list = [self.session_token]
        try:
            key = self.secret_store.get_llm_api_key(self.settings.llm_provider)
            if key:
                secrets_list.append(key)
        except SecretStorageError:
            pass
        return secrets_list


def _format_sse(event_name: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, default=str, ensure_ascii=False)
    return f"event: {event_name}\ndata: {payload}\n\n"


def _outcome_to_sse_event(outcome: OrchestratorOutcome) -> tuple[str, dict[str, Any]]:
    base: dict[str, Any] = {
        "run": outcome.run.model_dump(mode="json"),
        "status": outcome.status.value,
        "route_mode": (
            outcome.route_decision.mode.value
            if outcome.route_decision
            else (outcome.run.route_mode.value if outcome.run.route_mode else None)
        ),
        "route_reasons": outcome.route_decision.reasons if outcome.route_decision else [],
    }
    if outcome.status == RunStatus.AWAITING_CLARIFICATION and outcome.clarification:
        base["clarification"] = outcome.clarification.model_dump(mode="json")
        return "clarification", base
    if outcome.status == RunStatus.AWAITING_APPROVAL and outcome.preview:
        base["preview"] = outcome.preview.model_dump(mode="json")
        return "preview_ready", base
    base["error"] = outcome.error or outcome.run.error_message or "Run failed."
    return "error", base


async def _stream_orchestrator_coro(
    coro_factory: Callable[[Callable[[ProgressEvent], Any]], Any],
) -> AsyncIterator[str]:
    """Stream ``ProgressEvent`` messages live as SSE frames until completion."""
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

    async def _on_progress(evt: ProgressEvent) -> None:
        await queue.put(
            (
                "progress",
                {
                    "stage": evt.stage,
                    "message": evt.message,
                    "details": evt.details,
                },
            )
        )

    async def _runner() -> None:
        try:
            outcome: OrchestratorOutcome = await coro_factory(_on_progress)
            event_name, payload = _outcome_to_sse_event(outcome)
            await queue.put((event_name, payload))
        except Exception as exc:
            logger.exception("Unhandled error inside SSE orchestrator task")
            await queue.put(("error", {"error": str(exc)}))
        finally:
            await queue.put(None)

    task = asyncio.create_task(_runner())
    try:
        while True:
            item = await queue.get()
            if item is None:
                yield _format_sse("done", {"done": True})
                break
            yield _format_sse(item[0], item[1])
    finally:
        if not task.done():
            task.cancel()


def _open_path_in_os(target: Path) -> None:
    if os.name == "nt":
        os.startfile(str(target))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target)], stdin=subprocess.DEVNULL)
    else:
        subprocess.Popen(["xdg-open", str(target)], stdin=subprocess.DEVNULL)


def create_app(
    *,
    session_token: str | None = None,
    port: int | None = None,
    get_port: Callable[[], int] | None = None,
    settings: AppSettings | None = None,
    secret_store: SecretStore | None = None,
    redactor: SecretRedactor | None = None,
    state_store: StateStore | None = None,
    staging_root: Path | None = None,
    folder_picker: Callable[[], str | None] | None = None,
    analyst_model: Model | None = None,
    coder_model: Model | None = None,
    critic_model: Model | None = None,
) -> FastAPI:
    """Create and configure the local FastAPI application."""
    tok = session_token or generate_session_token()
    active_redactor = redactor or SecretRedactor([tok])
    active_redactor.register(tok)
    active_settings = settings or load_settings()
    active_secrets = secret_store or SecretStore(redactor=active_redactor)
    active_state = state_store or StateStore()
    active_registry = FileRegistry(active_settings.allowlisted_folders)
    active_registry.refresh()

    ctx = AppContext(
        session_token=tok,
        settings=active_settings,
        redactor=active_redactor,
        secret_store=active_secrets,
        registry=active_registry,
        state_store=active_state,
        export_sink=ExcelExportSink(),
        staging_root=staging_root,
        folder_picker=folder_picker,
        analyst_model=analyst_model,
        coder_model=coder_model,
        critic_model=critic_model,
    )

    app = FastAPI(
        title="Workplace Analytics Agent",
        version=VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.ctx = ctx

    app.add_middleware(
        LocalhostSecurityMiddleware,
        session_token=tok,
        port=port,
        get_port=get_port,
    )

    def _ctx(request: Request) -> AppContext:
        return request.app.state.ctx

    @app.get("/", response_class=HTMLResponse)
    async def serve_ui(request: Request) -> HTMLResponse:
        c = _ctx(request)
        ui_path = get_ui_index_path()
        if not ui_path.exists():
            raise HTTPException(status_code=500, detail="Bundled UI index.html not found.")
        html = ui_path.read_text(encoding="utf-8")
        injection = f"window.__SESSION_TOKEN__ = {json.dumps(c.session_token)};"
        if _TOKEN_PLACEHOLDER in html:
            html = html.replace(_TOKEN_PLACEHOLDER, injection, 1)
        else:
            html = html.replace("</head>", f"<script>{injection}</script></head>", 1)
        return HTMLResponse(content=html, status_code=200)

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        c = _ctx(request)
        api_map = c.api_key_status_map()
        return {
            "status": "ok",
            "version": VERSION,
            "frozen": is_frozen(),
            "provider": c.settings.llm_provider,
            "model": c.settings.llm_model,
            "has_api_key": api_map.get(c.settings.llm_provider, False),
        }

    @app.get("/api/files")
    async def list_files(request: Request) -> dict[str, Any]:
        c = _ctx(request)
        files = c.registry.list_files()
        return {
            "folders": c.settings.allowlisted_folders,
            "files": [m.model_dump(mode="json") for m in files],
        }

    @app.post("/api/files/refresh")
    async def refresh_files(request: Request) -> dict[str, Any]:
        c = _ctx(request)
        files = c.registry.refresh(c.settings.allowlisted_folders)
        return {
            "folders": c.settings.allowlisted_folders,
            "files": [m.model_dump(mode="json") for m in files],
        }

    @app.get("/api/files/{file_id}/profile")
    async def inspect_file_profile(
        request: Request,
        file_id: str,
        sheet: str | None = None,
        header_row: int | None = None,
    ) -> dict[str, Any]:
        c = _ctx(request)
        try:
            resolved = c.registry.resolve_file_path(file_id)
            meta = c.registry.get_metadata(file_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PathNotAllowedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        try:
            prof = profile_file(
                resolved,
                file_id=file_id,
                filename=meta.filename,
                sheet_name=sheet,
                header_row=header_row,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to profile file: {exc}") from exc
        return prof.model_dump(mode="json")

    @app.get("/api/runs")
    async def list_runs(request: Request, limit: int = 25) -> dict[str, Any]:
        c = _ctx(request)
        runs = c.state_store.list_runs(limit=max(1, min(100, limit)))
        return {"runs": [r.model_dump(mode="json") for r in runs]}

    @app.get("/api/runs/{run_id}")
    async def get_run(request: Request, run_id: str) -> dict[str, Any]:
        c = _ctx(request)
        run = c.state_store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
        preview = (
            c.state_store.get_preview(run.latest_preview_id)
            if run.latest_preview_id
            else None
        )
        return {
            "run": run.model_dump(mode="json"),
            "preview": preview.model_dump(mode="json") if preview else None,
            "events": c.state_store.get_events(run_id),
        }

    @app.post("/api/runs/stream")
    async def start_run_stream(
        request: Request, body: RunStreamRequest
    ) -> StreamingResponse:
        c = _ctx(request)
        orchestrator = c.create_orchestrator()

        return StreamingResponse(
            _stream_orchestrator_coro(
                lambda on_prog: orchestrator.start_run(
                    body.prompt,
                    selected_file_ids=body.selected_file_ids,
                    sheet_overrides=body.sheet_overrides,
                    header_overrides=body.header_overrides,
                    mask_columns=body.mask_columns,
                    on_progress=on_prog,
                )
            ),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.post("/api/runs/{run_id}/clarify")
    async def clarify_run_stream(
        request: Request, run_id: str, body: ClarifyRequest
    ) -> StreamingResponse:
        c = _ctx(request)
        if c.state_store.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
        orchestrator = c.create_orchestrator()
        return StreamingResponse(
            _stream_orchestrator_coro(
                lambda on_prog: orchestrator.resume_after_clarification(
                    run_id,
                    body.answer,
                    sheet_overrides=body.sheet_overrides,
                    header_overrides=body.header_overrides,
                    on_progress=on_prog,
                )
            ),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.post("/api/runs/{run_id}/refine")
    async def refine_run_stream(
        request: Request, run_id: str, body: RefineRequest
    ) -> StreamingResponse:
        c = _ctx(request)
        if c.state_store.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
        orchestrator = c.create_orchestrator()
        return StreamingResponse(
            _stream_orchestrator_coro(
                lambda on_prog: orchestrator.refine_run(
                    run_id,
                    body.prompt,
                    sheet_overrides=body.sheet_overrides,
                    header_overrides=body.header_overrides,
                    on_progress=on_prog,
                )
            ),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.post("/api/previews/{preview_id}/export")
    async def export_preview(
        request: Request, preview_id: str, body: ExportRequest | None = None
    ) -> JSONResponse:
        c = _ctx(request)
        preview = c.state_store.get_preview(preview_id)
        if preview is None:
            raise HTTPException(status_code=404, detail=f"Unknown preview_id: {preview_id}")
        run = c.state_store.get_run(preview.run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Unknown run_id: {preview.run_id}")

        try:
            result = c.export_sink.export(
                preview,
                run,
                c.settings.output_path(),
                slug=body.slug if body else None,
                secret_values_to_guard=c.active_secrets_for_guard(),
            )
        except SourceHashMismatchError as exc:
            return JSONResponse(
                status_code=409,
                content={
                    "code": "SOURCE_HASH_MISMATCH",
                    "detail": str(exc),
                    "drifts": exc.drifts,
                },
            )
        except StagingArtifactMissingError as exc:
            raise HTTPException(status_code=410, detail=str(exc)) from exc
        except ExportError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        c.state_store.mark_exported(run.run_id, result.export_dir)
        return JSONResponse(status_code=200, content=result.model_dump(mode="json"))

    @app.post("/api/system/open-path")
    async def open_output_path(request: Request, body: OpenPathRequest) -> dict[str, Any]:
        c = _ctx(request)
        try:
            resolved = validate_output_open_path(body.path, c.settings.output_path())
        except PathNotAllowedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        try:
            _open_path_in_os(resolved)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Could not open path: {exc}") from exc
        return {"opened": str(resolved)}

    @app.get("/api/settings")
    async def get_settings(request: Request) -> dict[str, Any]:
        c = _ctx(request)
        return {
            "settings": c.settings.model_dump(mode="json"),
            "api_key_status": c.api_key_status_map(),
            "folder_picker_supported": c.folder_picker is not None,
        }

    @app.put("/api/settings")
    async def update_settings(
        request: Request, body: SettingsUpdateRequest
    ) -> dict[str, Any]:
        c = _ctx(request)
        new_settings = AppSettings(
            llm_provider=body.llm_provider,
            llm_model=body.llm_model,
            llm_base_url=body.llm_base_url,
            allowlisted_folders=body.allowlisted_folders,
            output_dir=body.output_dir,
            sandbox_timeout_sec=body.sandbox_timeout_sec,
            sandbox_memory_mb=body.sandbox_memory_mb,
            mask_sensitive_default=body.mask_sensitive_default,
        )
        save_settings(new_settings)
        c.settings = new_settings
        c.registry.refresh(new_settings.allowlisted_folders)

        try:
            if body.clear_api_key:
                c.secret_store.delete_llm_api_key(body.llm_provider)
            elif body.api_key and body.api_key.strip():
                c.secret_store.set_llm_api_key(body.llm_provider, body.api_key.strip())
        except SecretStorageError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "settings": c.settings.model_dump(mode="json"),
            "api_key_status": c.api_key_status_map(),
            "folder_picker_supported": c.folder_picker is not None,
        }

    @app.post("/api/settings/pick-folder")
    async def pick_folder(request: Request) -> dict[str, Any]:
        c = _ctx(request)
        if c.folder_picker is None:
            return {"supported": False, "path": None}
        selected = c.folder_picker()
        return {"supported": True, "path": selected}

    return app

