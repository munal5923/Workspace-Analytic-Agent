"""Security unit tests for Step 0.2: Host/Origin/Token auth, keyring, paths, redaction."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse, StreamingResponse

from app.security import (
    SESSION_TOKEN_HEADER,
    InMemoryKeyringBackend,
    LocalhostSecurityMiddleware,
    PathNotAllowedError,
    RedactingLogFilter,
    SecretRedactor,
    SecretStore,
    contains_any_secret,
    generate_session_token,
    validate_allowed_path,
    validate_output_open_path,
    verify_session_token,
)


def _build_test_app(token: str, port: int = 8765) -> FastAPI:
    app = FastAPI()
    app.add_middleware(
        LocalhostSecurityMiddleware,
        session_token=token,
        port=port,
    )

    @app.get("/")
    async def root() -> PlainTextResponse:
        return PlainTextResponse("UI OK")

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/stream")
    async def stream() -> StreamingResponse:
        async def gen():
            yield "data: step1\n\n"
            yield "data: step2\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def test_session_token_generation_and_constant_time_verify() -> None:
    t1 = generate_session_token()
    t2 = generate_session_token()
    assert len(t1) >= 40
    assert t1 != t2
    assert verify_session_token(t1, t1) is True
    assert verify_session_token(t2, t1) is False
    assert verify_session_token(None, t1) is False
    assert verify_session_token("", t1) is False


async def test_middleware_rejects_bad_host_origin_and_missing_token() -> None:
    token = generate_session_token()
    app = _build_test_app(token, port=8765)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8765"
    ) as client:
        # Valid root request works and includes defensive headers.
        r_root = await client.get("/")
        assert r_root.status_code == 200
        assert r_root.headers["x-content-type-options"] == "nosniff"
        assert r_root.headers["x-frame-options"] == "DENY"
        assert r_root.headers["cache-control"] == "no-store"

        # /api/health without token -> 401
        r_no_tok = await client.get("/api/health")
        assert r_no_tok.status_code == 401

        # /api/health with wrong token -> 401
        r_bad_tok = await client.get(
            "/api/health", headers={SESSION_TOKEN_HEADER: "wrong-token"}
        )
        assert r_bad_tok.status_code == 401

        # /api/health with valid token -> 200
        r_ok = await client.get(
            "/api/health", headers={SESSION_TOKEN_HEADER: token}
        )
        assert r_ok.status_code == 200
        assert r_ok.json() == {"status": "ok"}

        # localhost:<port> also allowed with valid token
        r_localhost = await client.get(
            "/api/health",
            headers={
                "Host": "localhost:8765",
                SESSION_TOKEN_HEADER: token,
            },
        )
        assert r_localhost.status_code == 200

        # Spoofed Host (DNS rebinding) -> 403 even with valid token
        r_evil_host = await client.get(
            "/api/health",
            headers={
                "Host": "evil.attacker.com:8765",
                SESSION_TOKEN_HEADER: token,
            },
        )
        assert r_evil_host.status_code == 403

        # Wrong port in Host -> 403
        r_wrong_port = await client.get(
            "/api/health",
            headers={
                "Host": "127.0.0.1:9999",
                SESSION_TOKEN_HEADER: token,
            },
        )
        assert r_wrong_port.status_code == 403

        # Cross-origin browser request -> 403 even with valid token
        r_evil_origin = await client.get(
            "/api/health",
            headers={
                "Origin": "https://evil.example.com",
                SESSION_TOKEN_HEADER: token,
            },
        )
        assert r_evil_origin.status_code == 403

        # SSE stream passes cleanly through pure ASGI middleware
        r_sse = await client.get(
            "/api/stream", headers={SESSION_TOKEN_HEADER: token}
        )
        assert r_sse.status_code == 200
        assert "data: step1" in r_sse.text
        assert "data: step2" in r_sse.text


async def test_middleware_supports_dynamic_ephemeral_port_callback() -> None:
    token = generate_session_token()
    bound_port = {"port": 0}
    app = FastAPI()
    app.add_middleware(
        LocalhostSecurityMiddleware,
        session_token=token,
        get_port=lambda: bound_port["port"],
    )

    @app.get("/api/ping")
    async def ping() -> dict[str, bool]:
        return {"pong": True}

    bound_port["port"] = 54321
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:54321"
    ) as client:
        ok = await client.get("/api/ping", headers={SESSION_TOKEN_HEADER: token})
        assert ok.status_code == 200

        bad = await client.get(
            "/api/ping",
            headers={"Host": "127.0.0.1:11111", SESSION_TOKEN_HEADER: token},
        )
        assert bad.status_code == 403


def test_secret_store_lifecycle_and_log_redaction() -> None:
    redactor = SecretRedactor()
    store = SecretStore(backend=InMemoryKeyringBackend(), redactor=redactor)

    assert store.has_llm_api_key("gemini") is False
    assert store.delete_llm_api_key("gemini") is False

    fake_key = "AIzaSyTestSecretKey_1234567890"
    store.set_llm_api_key("gemini", fake_key)
    assert store.has_llm_api_key("gemini") is True
    assert store.get_llm_api_key("gemini") == fake_key

    # Log filter must scrub registered API key and session token.
    session_tok = generate_session_token()
    redactor.register(session_tok)

    records: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(self.format(record))

    logger = logging.getLogger("test.security.redaction")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = _ListHandler()
    handler.addFilter(RedactingLogFilter(redactor))
    logger.addHandler(handler)
    try:
        logger.info("Failed auth with key=%s token=%s", fake_key, session_tok)
        logger.info(f"Direct interpolated key {fake_key}")
    finally:
        logger.removeHandler(handler)

    joined = "\n".join(records)
    assert fake_key not in joined
    assert session_tok not in joined
    assert "[REDACTED]" in joined
    assert contains_any_secret(joined, [fake_key, session_tok]) is False

    assert store.delete_llm_api_key("gemini") is True
    assert store.has_llm_api_key("gemini") is False


def test_path_allowlist_blocks_traversal_and_symlink_escape(tmp_path: Path) -> None:
    downloads = tmp_path / "Downloads"
    secret_dir = tmp_path / "Private"
    downloads.mkdir()
    secret_dir.mkdir()

    safe_file = downloads / "sales.csv"
    safe_file.write_text("id,amount\n1,100\n", encoding="utf-8")

    secret_file = secret_dir / "passwords.csv"
    secret_file.write_text("user,pass\nadmin,secret\n", encoding="utf-8")

    # Legitimate file inside Downloads passes.
    validated = validate_allowed_path(safe_file, [downloads], must_exist=True)
    assert validated == safe_file.resolve()

    # Directory rejected when allow_directory=False.
    with pytest.raises(PathNotAllowedError):
        validate_allowed_path(downloads, [downloads], must_exist=True)

    # Classic ../ path traversal rejected.
    traversal = downloads / ".." / "Private" / "passwords.csv"
    with pytest.raises(PathNotAllowedError):
        validate_allowed_path(traversal, [downloads], must_exist=True)

    # Null byte rejected.
    with pytest.raises(PathNotAllowedError):
        validate_allowed_path(f"{safe_file}\x00.csv", [downloads])

    # Symlink inside Downloads pointing outside Downloads rejected.
    if os.name == "posix":
        escape_link = downloads / "innocent_link.csv"
        escape_link.symlink_to(secret_file)
        with pytest.raises(PathNotAllowedError):
            validate_allowed_path(escape_link, [downloads], must_exist=True)


def test_validate_output_open_path(tmp_path: Path) -> None:
    output_dir = tmp_path / "AnalyticsAgent_Outputs"
    bundle_dir = output_dir / "2026-12-25_010000_sales"
    bundle_dir.mkdir(parents=True)
    excel_file = bundle_dir / "output.xlsx"
    excel_file.write_bytes(b"placeholder")

    outside = tmp_path / "elsewhere.exe"
    outside.write_bytes(b"nope")

    assert validate_output_open_path(bundle_dir, output_dir) == bundle_dir.resolve()
    assert validate_output_open_path(excel_file, output_dir) == excel_file.resolve()

    with pytest.raises(PathNotAllowedError):
        validate_output_open_path(outside, output_dir)

