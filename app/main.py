"""Application entrypoint: PyWebview desktop window, Uvicorn background server,
frozen logging setup, internal ``--run-script`` worker, ``--dev-browser`` mode,
and CI ``--self-test`` verifier.
"""

from __future__ import annotations

import argparse
import io
import logging
import logging.handlers
import socket
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Sequence

from app._version import VERSION
from app.paths import get_data_dir, get_log_path, is_frozen

logger = logging.getLogger("analytics_agent")


class _StreamToLogger(io.TextIOBase):
    """Redirect stdout/stderr writes safely into rotating app.log when frozen."""

    def __init__(self, target_logger: logging.Logger, level: int) -> None:
        self._logger = target_logger
        self._level = level

    def write(self, message: str) -> int:
        text = message.rstrip()
        if text:
            self._logger.log(self._level, "%s", text)
        return len(message)

    def flush(self) -> None:
        return None


def configure_logging(redactor: Any | None = None) -> Path:
    """Configure rotating file logging at ``<data_dir>/app.log`` with secret redaction."""
    from app.security import RedactingLogFilter, SecretRedactor

    log_path = get_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    active_redactor = redactor or SecretRedactor()
    redact_filter = RedactingLogFilter(active_redactor)

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Avoid duplicate handlers if re-initialized.
    has_file_handler = any(
        isinstance(h, logging.handlers.RotatingFileHandler)
        and getattr(h, "baseFilename", "") == str(log_path)
        for h in root.handlers
    )
    if not has_file_handler:
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        file_handler.addFilter(redact_filter)
        root.addHandler(file_handler)

    if is_frozen():
        # In console=False frozen Windows builds, sys.stdout/stderr may be None.
        sys.stdout = _StreamToLogger(logging.getLogger("stdout"), logging.INFO)
        sys.stderr = _StreamToLogger(logging.getLogger("stderr"), logging.ERROR)
    else:
        has_stream = any(
            isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
            for h in root.handlers
        )
        if not has_stream:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
            console_handler.addFilter(redact_filter)
            root.addHandler(console_handler)

    return log_path


class LocalServerThread:
    """Runs FastAPI + Uvicorn on ``127.0.0.1:<ephemeral_port>`` in a background thread."""

    def __init__(self, app: Any, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self.app = app
        self.host = host
        self._requested_port = port
        self.port: int = 0
        self._sock: socket.socket | None = None
        self._server: Any | None = None
        self._thread: threading.Thread | None = None

    def start(self, timeout_sec: float = 15.0) -> int:
        import uvicorn

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self._requested_port))
        sock.listen(128)
        self.port = int(sock.getsockname()[1])
        self._sock = sock

        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)
        # Prevent Uvicorn from trying to install POSIX/Win32 signal handlers off main thread.
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._server = server

        self._thread = threading.Thread(
            target=server.run,
            kwargs={"sockets": [sock]},
            name="analytics-uvicorn",
            daemon=True,
        )
        self._thread.start()

        deadline = time.monotonic() + timeout_sec
        while not server.started:
            if not self._thread.is_alive():
                raise RuntimeError("Local Uvicorn server failed to start.")
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for local Uvicorn server to start.")
            time.sleep(0.05)

        return self.port

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def run_self_test() -> int:
    """Boot FastAPI ephemerally and verify critical runtime, security, and data invariants.

    Used by GitHub Actions CI against the frozen PyInstaller executable
    (``AnalyticsAgent.exe --self-test``) before building the Windows installer.
    """
    from app.security import (
        SESSION_TOKEN_HEADER,
        InMemoryKeyringBackend,
        SecretRedactor,
        SecretStore,
        generate_session_token,
    )

    redactor = SecretRedactor()
    configure_logging(redactor)
    logger.info("Starting Workplace Analytics Agent --self-test (version=%s)", VERSION)

    try:
        # 1. Verify critical bundled imports (catches missing PyInstaller hidden imports).
        import duckdb  # noqa: F401
        import fastapi  # noqa: F401
        import httpx
        import keyring  # noqa: F401
        import openpyxl
        import pandas as pd
        import platformdirs  # noqa: F401
        import pyarrow  # noqa: F401
        import pydantic  # noqa: F401
        import pydantic_ai  # noqa: F401
        import uvicorn  # noqa: F401
        import webview  # noqa: F401
        import xlrd  # noqa: F401

        from app.agent.exporter import write_safe_excel
        from app.agent.sandbox import create_hardened_duckdb
        from app.paths import AppSettings
        from app.server import create_app
        from app.state import StateStore

        data_dir = get_data_dir(create=True)
        logger.info("Self-test data_dir=%s frozen=%s", data_dir, is_frozen())

        # 2. Boot live FastAPI server on ephemeral 127.0.0.1:0 and verify security middleware.
        token = generate_session_token()
        redactor.register(token)

        with tempfile.TemporaryDirectory(prefix="analytics_selftest_") as tmp_str:
            tmp_root = Path(tmp_str)
            in_dir = tmp_root / "inputs"
            out_dir = tmp_root / "outputs"
            in_dir.mkdir()
            out_dir.mkdir()

            server_ref: dict[str, Any] = {"srv": None}
            settings = AppSettings(
                allowlisted_folders=[str(in_dir)],
                output_dir=str(out_dir),
            )
            app = create_app(
                session_token=token,
                get_port=lambda: server_ref["srv"].port if server_ref["srv"] else 0,
                settings=settings,
                secret_store=SecretStore(backend=InMemoryKeyringBackend(), redactor=redactor),
                redactor=redactor,
                state_store=StateStore(db_path=tmp_root / "selftest.db"),
                staging_root=tmp_root / "staging",
            )

            srv = LocalServerThread(app)
            server_ref["srv"] = srv
            port = srv.start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                with httpx.Client(timeout=10.0) as client:
                    r_ok = client.get(
                        f"{base_url}/api/health",
                        headers={SESSION_TOKEN_HEADER: token},
                    )
                    assert r_ok.status_code == 200, f"Expected 200, got {r_ok.status_code}"
                    assert r_ok.json().get("status") == "ok"

                    r_unauth = client.get(f"{base_url}/api/health")
                    assert r_unauth.status_code == 401, f"Expected 401, got {r_unauth.status_code}"

                    r_host = client.get(
                        f"{base_url}/api/health",
                        headers={
                            "Host": f"evil.attacker.com:{port}",
                            SESSION_TOKEN_HEADER: token,
                        },
                    )
                    assert r_host.status_code == 403, f"Expected 403, got {r_host.status_code}"

                    r_ui = client.get(f"{base_url}/")
                    assert r_ui.status_code == 200
                    assert "Workplace Analytics Agent" in r_ui.text
            finally:
                srv.stop()

            # 3. Smoke-test hardened DuckDB + Pandas + OpenPyXL quotePrefix/leading-zero round-trip.
            con = create_hardened_duckdb(allowed_dirs=[tmp_root], memory_limit_mb=256)
            try:
                df_in = pd.DataFrame(
                    {
                        "staff_id": ["00741", "08012345678"],
                        "note": ["=1+1", "- note"],
                        "amount": [-12.5, 50.0],
                    }
                )
                con.register("t", df_in)
                df_out = con.execute("SELECT staff_id, note, amount FROM t").df()
            finally:
                con.close()

            xlsx_path = out_dir / "smoke.xlsx"
            protected = write_safe_excel(
                df_out,
                xlsx_path,
                text_preserved_columns={"staff_id", "note"},
            )
            assert protected == 2, f"Expected 2 formula-protected cells, got {protected}"

            with zipfile.ZipFile(xlsx_path) as zf:
                sheet_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
                assert "<f>" not in sheet_xml and "<f " not in sheet_xml

            wb = openpyxl.load_workbook(xlsx_path)
            try:
                ws = wb["Result"]
                assert ws["A2"].value == "00741"
                assert ws["A2"].data_type == "s"
                assert ws["B2"].value == "=1+1"
                assert ws["B2"].quotePrefix is True
                assert ws["C2"].value == -12.5
            finally:
                wb.close()

        logger.info("SELF-TEST PASSED cleanly.")
        return 0
    except Exception:
        logger.exception("SELF-TEST FAILED.")
        return 1


def run_desktop_or_dev_browser(*, dev_browser: bool = False, port: int = 0) -> int:
    """Start the local FastAPI server and open PyWebview (or print URL in dev mode)."""
    from app.security import SecretRedactor, generate_session_token
    from app.server import create_app

    token = generate_session_token()
    redactor = SecretRedactor([token])
    log_path = configure_logging(redactor)
    logger.info("Starting Workplace Analytics Agent v%s (log=%s)", VERSION, log_path)

    server_ref: dict[str, Any] = {"srv": None}
    window_ref: dict[str, Any] = {"win": None}

    def _pick_folder() -> str | None:
        win = window_ref.get("win")
        if win is None:
            return None
        import webview

        dialog_type = getattr(webview, "FOLDER_DIALOG", None)
        if dialog_type is None and hasattr(webview, "FileDialog"):
            dialog_type = webview.FileDialog.FOLDER
        result = win.create_file_dialog(dialog_type)
        if result and len(result) > 0:
            return str(result[0])
        return None

    app = create_app(
        session_token=token,
        get_port=lambda: server_ref["srv"].port if server_ref["srv"] else 0,
        redactor=redactor,
        folder_picker=None if dev_browser else _pick_folder,
    )

    srv = LocalServerThread(app, port=port)
    server_ref["srv"] = srv
    bound_port = srv.start()
    url = f"http://127.0.0.1:{bound_port}/"

    if dev_browser:
        print(f"Workplace Analytics Agent v{VERSION} (dev-browser mode)")
        print(f"Open in browser: {url}")
        print("Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            srv.stop()
        return 0

    import webview

    try:
        win = webview.create_window(
            title=f"Workplace Analytics Agent ({VERSION})",
            url=url,
            width=1380,
            height=860,
            min_size=(1024, 680),
        )
        window_ref["win"] = win
        webview.start(debug=False)
    finally:
        srv.stop()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Fast-path for frozen & dev isolated sandbox worker (avoids GUI/FastAPI imports).
    if "--run-script" in raw_argv:
        from app.agent.sandbox import run_worker_cli

        return run_worker_cli(raw_argv)

    parser = argparse.ArgumentParser(description="Workplace Analytics Agent")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run internal startup, security, and data-engine sanity checks and exit.",
    )
    parser.add_argument(
        "--dev-browser",
        action="store_true",
        help="Start local FastAPI server and print URL for browser testing (no GUI window).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Optional port override for --dev-browser mode (default: 0 ephemeral).",
    )
    args = parser.parse_args(raw_argv)

    if args.self_test:
        return run_self_test()
    return run_desktop_or_dev_browser(dev_browser=args.dev_browser, port=args.port)


if __name__ == "__main__":
    raise SystemExit(main())

