"""Isolated subprocess runner, hardened DuckDB helper, Windows Job Objects /
Linux process-group cleanup, and AST mistake catcher.

Security framing (honest boundaries):
- True source isolation comes from ``tools_local.stage_inputs`` (scripts only
  receive read-only staged copies, never ``Downloads``), scrubbed subprocess
  environment variables (zero API keys/tokens), OS process-tree/memory limits,
  and the human approval gate before export.
- ``inspect_script_ast`` is a **mistake catcher and anomaly flagger**, not a
  hardened malware sandbox. It blocks common footguns and surfaces suspicious
  constructs as visible warnings on the Approval Card.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import importlib.util
import inspect
import json
import logging
import os
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import duckdb
import pandas as pd

from app.agent.models import StagedInput
from app.paths import is_frozen

logger = logging.getLogger(__name__)

MAX_CAPTURE_BYTES = 65_536

# Modules a spreadsheet transformation script should never need.
_BLOCKED_MODULES = frozenset(
    {
        "subprocess",
        "socket",
        "http",
        "urllib",
        "requests",
        "httpx",
        "ftplib",
        "smtplib",
        "telnetlib",
        "shutil",
        "ctypes",
        "winreg",
        "keyring",
        "webbrowser",
        "multiprocessing",
        "pty",
        "signal",
        "importlib",
        "ssl",
        "asyncio",
    }
)

_BLOCKED_BUILTINS = frozenset({"eval", "exec", "compile", "__import__", "breakpoint"})

# Always-blocked filesystem/process methods (never valid pandas DataFrame/Series methods).
_BLOCKED_ATTR_CALLS = frozenset(
    {
        "system",
        "popen",
        "unlink",
        "rmdir",
        "removedirs",
        "chmod",
        "chown",
        "kill",
        "killpg",
    }
)

# Methods blocked specifically on `os.*` (not on pandas DataFrames/Series or Python lists).
_BLOCKED_OS_CALLS = frozenset({"remove", "rename", "replace"})

_FLAGGED_WARNING_CALLS = frozenset({"getattr", "setattr", "delattr", "open", "globals", "locals"})

_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LOCALAPPDATA",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
)


@dataclass
class AstCheckResult:
    """Result of the AST mistake catcher and anomaly flagger."""

    ok: bool
    blocking_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class SandboxResult:
    """Outcome of running a generated ``transform.py`` script in a child process."""

    success: bool
    staging_parquet_path: Path | None = None
    staging_meta_path: Path | None = None
    stdout: str = ""
    stderr: str = ""
    traceback_text: str = ""
    exit_code: int = -1
    execution_ms: int = 0
    timed_out: bool = False
    ast_check: AstCheckResult = field(default_factory=lambda: AstCheckResult(ok=True))


def create_hardened_duckdb(
    allowed_dirs: Sequence[str | Path] | None = None,
    *,
    memory_limit_mb: int = 1024,
    threads: int = 2,
) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection with extensions & external access locked down.

    - Disables extension auto-install, auto-load, and community extensions.
    - Restricts filesystem access strictly to ``allowed_dirs`` (staging only)
      with ``enable_external_access = false``.
    - Locks configuration so the running script cannot undo these settings.
    """
    con = duckdb.connect(":memory:")
    con.execute("SET autoinstall_known_extensions = false")
    con.execute("SET autoload_known_extensions = false")
    con.execute("SET allow_community_extensions = false")
    con.execute(f"SET memory_limit = '{max(128, int(memory_limit_mb))}MB'")
    con.execute(f"SET threads = {max(1, int(threads))}")

    if allowed_dirs:
        escaped_dirs: list[str] = []
        for raw_dir in allowed_dirs:
            resolved = str(Path(raw_dir).resolve()).replace("'", "''")
            escaped_dirs.append(f"'{resolved}'")
        con.execute(f"SET allowed_directories = [{', '.join(escaped_dirs)}]")

    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def inspect_script_ast(code: str) -> AstCheckResult:
    """Static AST mistake catcher & anomaly flagger for generated ``transform.py``.

    Note: This is a mistake catcher and reviewer aid, NOT a security boundary.
    """
    blocking: list[str] = []
    warnings: list[str] = []

    if not code or not code.strip():
        return AstCheckResult(ok=False, blocking_errors=["Generated script is empty."])

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return AstCheckResult(
            ok=False,
            blocking_errors=[f"SyntaxError at line {exc.lineno}: {exc.msg}"],
        )

    has_transform_fn = False

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "transform":
            has_transform_fn = True

        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _BLOCKED_MODULES:
                    blocking.append(
                        f"Disallowed import '{alias.name}' (line {node.lineno})."
                    )
                elif root_mod in {"os", "sys"}:
                    warnings.append(
                        f"Script imports '{alias.name}' (line {node.lineno}); review in Script tab."
                    )

        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in _BLOCKED_MODULES:
                blocking.append(
                    f"Disallowed import from '{node.module}' (line {node.lineno})."
                )
            elif root_mod in {"os", "sys"}:
                warnings.append(
                    f"Script imports from '{node.module}' (line {node.lineno}); review in Script tab."
                )

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
                if fn_name in _BLOCKED_BUILTINS:
                    blocking.append(
                        f"Disallowed dynamic call '{fn_name}()' (line {node.lineno})."
                    )
                elif fn_name in _FLAGGED_WARNING_CALLS:
                    warnings.append(
                        f"Unusual call '{fn_name}()' detected at line {node.lineno}; review carefully."
                    )
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in _BLOCKED_ATTR_CALLS:
                    blocking.append(
                        f"Disallowed filesystem/process call '.{attr}()' (line {node.lineno})."
                    )
                elif (
                    attr in _BLOCKED_OS_CALLS
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                ):
                    blocking.append(
                        f"Disallowed filesystem call 'os.{attr}()' (line {node.lineno})."
                    )
                elif attr in {"write_text", "write_bytes", "to_csv", "to_excel", "to_parquet"}:
                    warnings.append(
                        f"Script calls '.{attr}()' at line {node.lineno}; verify it only writes to staging."
                    )

    if not has_transform_fn:
        blocking.append(
            "Script must define 'def transform(inputs):' returning a pandas DataFrame."
        )

    # Deduplicate warnings preserving order.
    deduped_warnings = list(dict.fromkeys(warnings))
    return AstCheckResult(
        ok=len(blocking) == 0,
        blocking_errors=blocking,
        warnings=deduped_warnings,
    )


def _build_sanitized_env() -> dict[str, str]:
    """Construct a minimal child environment stripped of API keys and secrets."""
    env: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"

    # In unfrozen dev/pytest runs, ensure the repo root is importable for `-m app.agent.sandbox`.
    if not is_frozen():
        repo_root = str(Path(__file__).resolve().parent.parent.parent)
        existing_pypath = os.environ.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{repo_root}{os.pathsep}{existing_pypath}" if existing_pypath else repo_root
        )
    return env


class _WindowsJobObject:
    """No-admin Windows Job Object capping memory and killing process trees on close."""

    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JobObjectExtendedLimitInformation = 9

    def __init__(self, memory_limit_mb: int) -> None:
        self._handle: int | None = None
        if os.name != "nt":
            return

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            logger.warning("CreateJobObjectW failed; continuing without Windows Job Object.")
            return

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | self.JOB_OBJECT_LIMIT_JOB_MEMORY
        )
        info.JobMemoryLimit = max(256, int(memory_limit_mb)) * 1024 * 1024

        ok = kernel32.SetInformationJobObject(
            job,
            self.JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(job)
            logger.warning("SetInformationJobObject failed; continuing without memory cap.")
            return

        self._handle = int(job)

    def assign(self, proc: subprocess.Popen[bytes]) -> None:
        if os.name != "nt" or not self._handle:
            return
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.AssignProcessToJobObject(self._handle, int(proc._handle))  # type: ignore[attr-defined]

    def terminate_and_close(self) -> None:
        if os.name != "nt" or not self._handle:
            return
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        try:
            kernel32.TerminateJobObject(self._handle, 1)
        except Exception:
            pass
        finally:
            kernel32.CloseHandle(self._handle)
            self._handle = None

    def close(self) -> None:
        if os.name != "nt" or not self._handle:
            return
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.CloseHandle(self._handle)
        self._handle = None


def _build_worker_command(
    script_path: Path, manifest_path: Path, output_parquet_path: Path
) -> list[str]:
    """Return the child command compatible with both dev Python and frozen PyInstaller."""
    base_args = [
        "--run-script",
        "--script",
        str(script_path),
        "--manifest",
        str(manifest_path),
        "--output",
        str(output_parquet_path),
    ]
    if is_frozen():
        return [sys.executable, *base_args]
    return [sys.executable, "-m", "app.agent.sandbox", *base_args]


def _truncate_text(raw: bytes, limit: int = MAX_CAPTURE_BYTES) -> str:
    if len(raw) > limit:
        raw = raw[:limit] + b"\n...[output truncated]..."
    return raw.decode("utf-8", errors="replace")


def run_transform_in_sandbox(
    transform_code: str,
    staged_inputs: Sequence[StagedInput],
    staging_dir: Path,
    *,
    timeout_sec: int = 60,
    memory_limit_mb: int = 2048,
) -> SandboxResult:
    """Validate and execute ``transform_code`` in an isolated timed subprocess."""
    ast_check = inspect_script_ast(transform_code)
    if not ast_check.ok:
        return SandboxResult(
            success=False,
            traceback_text="\n".join(ast_check.blocking_errors),
            exit_code=2,
            ast_check=ast_check,
        )

    staging_root = staging_dir.resolve()
    workdir = staging_root / "workdir"
    workdir.mkdir(parents=True, exist_ok=True)

    script_path = staging_root / "transform.py"
    manifest_path = staging_root / "inputs_manifest.json"
    output_parquet_path = staging_root / "preview_output.parquet"
    output_meta_path = staging_root / "preview_output.meta.json"

    for stale in (output_parquet_path, output_meta_path):
        stale.unlink(missing_ok=True)

    script_path.write_text(transform_code, encoding="utf-8")

    # Manifest exposes ONLY staged copies, never original source paths.
    inputs_payload: dict[str, dict[str, Any]] = {}
    for item in staged_inputs:
        inputs_payload[item.file_id] = {
            "file_id": item.file_id,
            "path": str(Path(item.staged_path).resolve()),
            "filename": item.filename,
            "extension": item.extension,
            "sheet": item.sheet_name or "Sheet1",
        }

    manifest = {
        "staging_dir": str(staging_root),
        "inputs_dir": str((staging_root / "inputs").resolve()),
        "memory_limit_mb": int(memory_limit_mb),
        "inputs": inputs_payload,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cmd = _build_worker_command(script_path, manifest_path, output_parquet_path)
    env = _build_sanitized_env()

    popen_kwargs: dict[str, Any] = {
        "cwd": str(workdir),
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    elif os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    job = _WindowsJobObject(memory_limit_mb=memory_limit_mb)
    start = time.perf_counter()
    timed_out = False
    stdout_bytes = b""
    stderr_bytes = b""
    exit_code = -1

    proc = subprocess.Popen(cmd, **popen_kwargs)
    try:
        job.assign(proc)
        try:
            stdout_bytes, stderr_bytes = proc.communicate(timeout=max(1, int(timeout_sec)))
            exit_code = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif os.name == "nt":
                job.terminate_and_close()
            else:
                proc.kill()
            try:
                stdout_bytes, stderr_bytes = proc.communicate(timeout=5)
            except Exception:
                pass
            exit_code = -9
    finally:
        job.close()

    elapsed_ms = int((time.perf_counter() - start) * 1000)
    stdout_text = _truncate_text(stdout_bytes)
    stderr_text = _truncate_text(stderr_bytes)

    if timed_out:
        return SandboxResult(
            success=False,
            stdout=stdout_text,
            stderr=stderr_text,
            traceback_text=f"Execution timed out after {timeout_sec}s and was terminated.",
            exit_code=exit_code,
            execution_ms=elapsed_ms,
            timed_out=True,
            ast_check=ast_check,
        )

    if exit_code != 0 or not output_parquet_path.exists():
        tb = stderr_text.strip() or f"Script exited with code {exit_code} without producing staging output."
        return SandboxResult(
            success=False,
            stdout=stdout_text,
            stderr=stderr_text,
            traceback_text=tb,
            exit_code=exit_code,
            execution_ms=elapsed_ms,
            timed_out=False,
            ast_check=ast_check,
        )

    return SandboxResult(
        success=True,
        staging_parquet_path=output_parquet_path,
        staging_meta_path=output_meta_path if output_meta_path.exists() else None,
        stdout=stdout_text,
        stderr=stderr_text,
        exit_code=exit_code,
        execution_ms=elapsed_ms,
        timed_out=False,
        ast_check=ast_check,
    )


def _execute_worker(script_path: Path, manifest_path: Path, output_path: Path) -> int:
    """In-process worker executed inside the isolated child subprocess."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs: dict[str, dict[str, Any]] = manifest["inputs"]
    inputs_dir = Path(manifest["inputs_dir"])
    staging_dir = Path(manifest["staging_dir"])
    memory_limit_mb = int(manifest.get("memory_limit_mb", 1024))

    def _safe_connect() -> duckdb.DuckDBPyConnection:
        return create_hardened_duckdb(
            allowed_dirs=[inputs_dir, staging_dir],
            memory_limit_mb=min(memory_limit_mb, 1536),
        )

    con = _safe_connect()
    try:
        spec = importlib.util.spec_from_file_location("user_transform", str(script_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load transform script: {script_path}")
        module = importlib.util.module_from_spec(spec)
        # Provide hardened DuckDB helper directly inside script globals.
        module.__dict__["safe_duckdb_connect"] = _safe_connect
        spec.loader.exec_module(module)

        transform_fn = getattr(module, "transform", None)
        if not callable(transform_fn):
            raise RuntimeError("transform.py must define a callable 'transform(inputs)' function.")

        sig = inspect.signature(transform_fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(params) >= 2:
            result = transform_fn(inputs, con)
        else:
            result = transform_fn(inputs)

        extra_meta: dict[str, Any] = {}
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], pd.DataFrame):
            df, maybe_meta = result
            if isinstance(maybe_meta, dict):
                extra_meta = maybe_meta
        elif isinstance(result, pd.DataFrame):
            df = result
        else:
            raise TypeError(
                f"transform() must return a pandas.DataFrame, got {type(result).__name__}."
            )

        # Normalize column names to unique strings before PyArrow serialization.
        out_df = df.copy()
        out_df.columns = [str(c) for c in out_df.columns]

        # Record exact string/object dtypes so exporter preserves leading zeros reliably.
        string_columns: list[str] = []
        col_dtypes: dict[str, str] = {}
        for col in out_df.columns:
            dtype_str = str(out_df[col].dtype)
            col_dtypes[col] = dtype_str
            if (
                pd.api.types.is_string_dtype(out_df[col].dtype)
                or out_df[col].dtype == object
            ):
                string_columns.append(col)
                # Ensure mixed-type object columns serialize cleanly to Parquet as strings.
                non_null = out_df[col].dropna()
                if len(non_null) > 0 and any(not isinstance(v, str) for v in non_null.iloc[:50]):
                    out_df[col] = out_df[col].map(lambda v: None if pd.isna(v) else str(v))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(output_path, index=False, engine="pyarrow")

        meta_path = output_path.with_suffix(".meta.json")
        meta_payload = {
            "row_count": int(len(out_df)),
            "column_count": int(len(out_df.columns)),
            "columns": list(out_df.columns),
            "dtypes": col_dtypes,
            "string_columns": string_columns,
            "extra": extra_meta,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        return 0
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        try:
            con.close()
        except Exception:
            pass


def run_worker_cli(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint invoked by both ``python -m app.agent.sandbox`` and frozen ``--run-script``."""
    parser = argparse.ArgumentParser(description="Internal sandbox script runner")
    parser.add_argument("--run-script", action="store_true", required=True)
    parser.add_argument("--script", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    return _execute_worker(Path(args.script), Path(args.manifest), Path(args.output))


if __name__ == "__main__":
    raise SystemExit(run_worker_cli())

