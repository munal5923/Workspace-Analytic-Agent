"""Security controls for localhost API protection, OS keyring secrets,
path allowlist enforcement, and secret redaction in logs.

Guardrails enforced by this module:
- Cryptographically random startup ``session_token`` required via
  ``X-Session-Token`` on all ``/api/*`` endpoints (constant-time compare).
- Strict ``Host`` (and cross-origin ``Origin``) header validation rejecting
  any host other than ``127.0.0.1:<port>`` or ``localhost:<port>``.
- OS keyring wrapper (Windows Credential Manager / Linux Secret Service)
  with zero plaintext secret persistence and injectable test backend.
- Canonical path validation blocking ``..`` traversal and symlink escapes.
- Thread-safe log redaction filter scrubbing tokens and keys from logs.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

KEYRING_SERVICE_NAME = "WorkplaceAnalyticsAgent"
SESSION_TOKEN_HEADER = "X-Session-Token"
_MIN_REDACT_LEN = 6

_DEFENSIVE_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"cache-control", b"no-store"),
    (b"referrer-policy", b"no-referrer"),
)


class SecretStorageError(RuntimeError):
    """Raised when the OS keyring backend cannot store or retrieve a secret."""


class PathNotAllowedError(PermissionError):
    """Raised when a path escapes configured allowlisted directories."""


def generate_session_token() -> str:
    """Generate a 256-bit URL-safe cryptographically random session token."""
    return secrets.token_urlsafe(32)


def verify_session_token(provided: str | None, expected: str) -> bool:
    """Validate a request session token using constant-time comparison."""
    if not provided or not expected:
        return False
    return secrets.compare_digest(provided, expected)


class SecretRedactor:
    """Thread-safe registry that scrubs active secrets from text and logs."""

    def __init__(self, initial_secrets: Iterable[str] = ()) -> None:
        self._lock = threading.RLock()
        self._secrets: set[str] = set()
        for value in initial_secrets:
            self.register(value)

    def register(self, secret_value: str | None) -> None:
        """Register a secret string to be scrubbed from log output."""
        if not secret_value or len(secret_value) < _MIN_REDACT_LEN:
            return
        with self._lock:
            self._secrets.add(secret_value)

    def unregister(self, secret_value: str | None) -> None:
        """Remove a secret string from the redaction registry."""
        if not secret_value:
            return
        with self._lock:
            self._secrets.discard(secret_value)

    def redact(self, text: str) -> str:
        """Replace all registered secret substrings with ``[REDACTED]``."""
        if not text:
            return text
        with self._lock:
            # Replace longest secrets first to avoid partial-match artifacts.
            ordered = sorted(self._secrets, key=len, reverse=True)
        result = text
        for secret_value in ordered:
            if secret_value in result:
                result = result.replace(secret_value, "[REDACTED]")
        return result


class RedactingLogFilter(logging.Filter):
    """Logging filter that scrubs registered secrets from messages and tracebacks."""

    def __init__(self, redactor: SecretRedactor) -> None:
        super().__init__()
        self.redactor = redactor

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self.redactor.redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: (self.redactor.redact(v) if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    self.redactor.redact(v) if isinstance(v, str) else v
                    for v in record.args
                )
        if isinstance(record.exc_text, str):
            record.exc_text = self.redactor.redact(record.exc_text)
        return True


def contains_any_secret(text: str, secret_values: Iterable[str]) -> bool:
    """Return True if any non-trivial secret string appears verbatim in ``text``."""
    for value in secret_values:
        if value and len(value) >= _MIN_REDACT_LEN and value in text:
            return True
    return False


class KeyringBackend(Protocol):
    """Minimal protocol satisfied by Python's ``keyring`` module and test fakes."""

    def get_password(self, service_name: str, username: str) -> str | None: ...
    def set_password(self, service_name: str, username: str, password: str) -> None: ...
    def delete_password(self, service_name: str, username: str) -> None: ...


class InMemoryKeyringBackend:
    """Thread-safe in-memory keyring backend for unit tests and headless CI."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._store: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        with self._lock:
            return self._store.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        with self._lock:
            self._store[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        with self._lock:
            key = (service_name, username)
            if key not in self._store:
                raise PasswordDeleteError(f"Secret not found: {username}")
            del self._store[key]


class SecretStore:
    """Wrapper over OS keyring (Windows Credential Manager / Linux Secret Service)."""

    def __init__(
        self,
        service_name: str = KEYRING_SERVICE_NAME,
        backend: KeyringBackend | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.service_name = service_name
        self._backend: KeyringBackend = backend if backend is not None else keyring
        self._redactor = redactor

    @staticmethod
    def llm_api_key_name(provider: str) -> str:
        cleaned = provider.strip().lower()
        if not cleaned:
            raise ValueError("provider must not be empty")
        return f"llm_api_key:{cleaned}"

    def set_secret(self, name: str, value: str) -> None:
        cleaned_name = name.strip()
        cleaned_value = value.strip()
        if not cleaned_name:
            raise ValueError("Secret name must not be empty")
        if not cleaned_value:
            raise ValueError("Secret value must not be empty")
        try:
            self._backend.set_password(self.service_name, cleaned_name, cleaned_value)
        except KeyringError as exc:
            raise SecretStorageError(
                f"Failed to store secret '{cleaned_name}' in OS keyring: {exc}"
            ) from exc
        if self._redactor is not None:
            self._redactor.register(cleaned_value)

    def get_secret(self, name: str) -> str | None:
        cleaned_name = name.strip()
        if not cleaned_name:
            return None
        try:
            value = self._backend.get_password(self.service_name, cleaned_name)
        except KeyringError as exc:
            raise SecretStorageError(
                f"Failed to read secret '{cleaned_name}' from OS keyring: {exc}"
            ) from exc
        if value and self._redactor is not None:
            self._redactor.register(value)
        return value

    def delete_secret(self, name: str) -> bool:
        cleaned_name = name.strip()
        if not cleaned_name:
            return False
        try:
            self._backend.delete_password(self.service_name, cleaned_name)
            return True
        except PasswordDeleteError:
            return False
        except KeyringError as exc:
            raise SecretStorageError(
                f"Failed to delete secret '{cleaned_name}' from OS keyring: {exc}"
            ) from exc

    def has_secret(self, name: str) -> bool:
        return bool(self.get_secret(name))

    def set_llm_api_key(self, provider: str, api_key: str) -> None:
        self.set_secret(self.llm_api_key_name(provider), api_key)

    def get_llm_api_key(self, provider: str) -> str | None:
        return self.get_secret(self.llm_api_key_name(provider))

    def delete_llm_api_key(self, provider: str) -> bool:
        return self.delete_secret(self.llm_api_key_name(provider))

    def has_llm_api_key(self, provider: str) -> bool:
        return self.has_secret(self.llm_api_key_name(provider))


def validate_allowed_path(
    candidate: str | Path,
    allowed_roots: Sequence[str | Path],
    *,
    must_exist: bool = False,
    allow_directory: bool = False,
) -> Path:
    """Resolve ``candidate`` and verify it sits strictly within ``allowed_roots``.

    Blocks ``..`` traversal and symlinks whose real target escapes the allowlist.
    """
    raw = str(candidate)
    if not raw.strip() or "\x00" in raw:
        raise PathNotAllowedError("Invalid empty or null-byte path.")

    resolved_roots = [
        Path(root).expanduser().resolve(strict=False)
        for root in allowed_roots
        if str(root).strip()
    ]
    if not resolved_roots:
        raise PathNotAllowedError("No allowlisted directories are configured.")

    try:
        resolved_candidate = Path(raw).expanduser().resolve(strict=must_exist)
    except FileNotFoundError as exc:
        raise PathNotAllowedError(f"Path does not exist: {candidate}") from exc

    if not any(resolved_candidate.is_relative_to(root) for root in resolved_roots):
        raise PathNotAllowedError(
            f"Access denied: '{resolved_candidate}' is outside allowlisted folders."
        )

    if not allow_directory and resolved_candidate.exists() and resolved_candidate.is_dir():
        raise PathNotAllowedError(
            f"Access denied: expected a file path, got directory '{resolved_candidate}'."
        )

    return resolved_candidate


def validate_output_open_path(candidate: str | Path, output_dir: str | Path) -> Path:
    """Verify a path requested for OS shell open sits strictly inside ``output_dir``."""
    return validate_allowed_path(
        candidate,
        [output_dir],
        must_exist=True,
        allow_directory=True,
    )


def _get_header(headers: Sequence[tuple[bytes, bytes]], name: bytes) -> str | None:
    target = name.lower()
    for key, value in headers:
        if key.lower() == target:
            return value.decode("latin-1").strip()
    return None


def _allowed_hosts_for_port(port: int) -> set[str]:
    return {f"127.0.0.1:{port}", f"localhost:{port}"}


def _allowed_origins_for_port(port: int) -> set[str]:
    return {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}


async def _send_json_error(
    send: Callable[[dict[str, Any]], Any], status_code: int, detail: str
) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        *_DEFENSIVE_HEADERS,
    ]
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class LocalhostSecurityMiddleware:
    """Pure ASGI middleware enforcing localhost Host/Origin and X-Session-Token.

    Implemented as pure ASGI (rather than ``BaseHTTPMiddleware``) so SSE
    ``StreamingResponse`` endpoints stream immediately without response buffering.
    """

    def __init__(
        self,
        app: Any,
        *,
        session_token: str,
        port: int | None = None,
        get_port: Callable[[], int] | None = None,
    ) -> None:
        if port is None and get_port is None:
            raise ValueError("Either 'port' or 'get_port' must be provided.")
        self.app = app
        self.session_token = session_token
        self._port = port
        self._get_port = get_port

    def _current_port(self) -> int:
        if self._get_port is not None:
            return int(self._get_port())
        assert self._port is not None
        return int(self._port)

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Any],
        send: Callable[[dict[str, Any]], Any],
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers: list[tuple[bytes, bytes]] = list(scope.get("headers", ()))
        path: str = scope.get("path", "")
        port = self._current_port()

        # 1. Strict Host header check (prevents DNS rebinding & cross-port access).
        host_header = (_get_header(headers, b"host") or "").lower()
        if host_header not in _allowed_hosts_for_port(port):
            await _send_json_error(send, 403, "Forbidden Host header.")
            return

        # 2. Reject cross-origin browser requests if an Origin header is supplied.
        origin_header = (_get_header(headers, b"origin") or "").lower()
        if origin_header and origin_header not in _allowed_origins_for_port(port):
            await _send_json_error(send, 403, "Forbidden Origin header.")
            return

        # 3. Require valid X-Session-Token on all /api/* routes.
        if path == "/api" or path.startswith("/api/"):
            provided_token = _get_header(headers, SESSION_TOKEN_HEADER.encode("ascii"))
            if not verify_session_token(provided_token, self.session_token):
                await _send_json_error(send, 401, "Invalid or missing session token.")
                return

        # 4. Append defensive security headers to every outgoing HTTP response.
        async def send_with_security_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                existing = list(message.get("headers", ()))
                existing_keys = {k.lower() for k, _ in existing}
                for key, val in _DEFENSIVE_HEADERS:
                    if key not in existing_keys:
                        existing.append((key, val))
                message = {**message, "headers": existing}
            await send(message)

        await self.app(scope, receive, send_with_security_headers)

