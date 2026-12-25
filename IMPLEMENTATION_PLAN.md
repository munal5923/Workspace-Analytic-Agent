# Workplace Analytics Agent — Finalized Implementation Plan

This plan incorporates our architectural and security refinements. Per the project directive, **implementation proceeds strictly phase by phase**: no phase begins until the current phase's automated tests and **"Done when"** verification gate pass.

---

## 1. Finalized Stack & Architectural Decisions

| Layer | Finalized Choice | Key Engineering Rationale |
| :--- | :--- | :--- |
| **Desktop Shell** | PyWebview (Edge WebView2 on Windows, WebKit on Linux) | 100% Python, low RAM, zero Electron bloat. |
| **Local Backend** | FastAPI + Uvicorn (`127.0.0.1`, port `0`) + SQLite (`state.db`) | Ephemeral port avoids collisions; SQLite persists pause/resume workflow state across turns and restarts. |
| **Frontend UI** | Single `app/ui/index.html` (vanilla HTML/CSS/JS) | Zero build step, zero external CDN dependencies (offline/office-network safe). Uses `fetch()` streaming for SSE so `X-Session-Token` stays in headers. |
| **Agent Layer** | **Pydantic AI** (NOT LangGraph) — Multi-Role + Tool-Equipped | Lean PyInstaller footprint, strict typed structured outputs, model-agnostic (Google Gemini default, plus OpenAI, Anthropic, OpenAI-compatible), native MCP-ready for Phase 5+. |
| **Data & Execution** | Pandas + DuckDB + OpenPyXL + `xlrd` + PyArrow | Isolated subprocess using frozen-safe `--run-script` mode, staged copies only, hardened DuckDB helper, Windows Job Objects / Linux process groups. |
| **Secret Storage** | `keyring` (Windows Credential Manager / Linux Secret Service) | Zero plaintext secrets in `settings.json`, logs, or `audit.json`. |
| **Packaging & CI** | PyInstaller (`--onedir`) + Inno Setup (`PrivilegesRequired=lowest`) + GitHub Actions | Automated Windows build, `--self-test` verification, and no-admin `.exe` installer from Linux pushes. |
| **External MCP** | **Not used in Phases 0–4** | Native Python tools give full control over hashing, staging, keyring, and allowlists. Pydantic AI's built-in MCP client remains available for Phase 5+ enterprise connectors. |

---

## 2. System Architecture & Multi-Role Pipeline

Simple tasks take a fast path (minimal LLM round-trips); complex spreadsheets automatically engage read-only exploration tools, mid-run clarifying questions, and post-run verification—while **always funneling into one clean, auditable `transform.py`**.

```mermaid
flowchart TD
    UI["PyWebview 3-Pane UI (index.html)"] -->|"HTTP + X-Session-Token + Host Check"| API["FastAPI + SQLite Session State (server.py)"]
    API --> LocalTools["File Registry + Copy-to-Staging + SHA-256 (tools_local.py)"]
    LocalTools -->|"Copy Once & Hash Bytes"| Sources[("Allowlisted Folders e.g. Downloads")]
    LocalTools -->|"Staged Copies Only"| Staging[("Per-Run Staging Dir")]
    API --> Profiler["Bounded Profiler + Truncation + PII Masker (profiler.py)"]
    Profiler -->|"Delimited Untrusted Sample Only"| Orchestrator["Pydantic AI Multi-Role Orchestrator (orchestrator.py)"]

    subgraph Agents["Pydantic AI Multi-Role Layer + Deterministic Verifier"]
        Router["0. Deterministic Path Router (Zero-LLM)"]
        Analyst["1. Analyst / Explorer Agent (Read-Only Query Tools)"]
        Coder["2. Coder Agent (transform.py + 3-Retry Repair)"]
        DetVerifier["3. Deterministic Python Verifier (Row Expansion, Match Rate, Null Spikes, Totals)"]
        Critic["4. Conditional Verifier / Critic Agent"]
        Router -->|"Fast-Path (Clean, Simple)"| Coder
        Router -->|"Full Multi-Step Path (Complex / Dirty / Ambiguous)"| Analyst
        Analyst -->|"Structured Plan"| Coder
        Coder -->|"Staging Parquet"| DetVerifier
        DetVerifier -->|"Anomalies Flagged"| Critic
        Critic -->|"Targeted Fix (Max 1 Pass)"| Coder
    end

    Orchestrator --> Router
    Analyst -->|"Ambiguity Detected (Pause / Resume)"| UI
    Analyst -->|"Bounded Read-Only Queries"| Sandbox
    Coder -->|"transform.py"| Sandbox["Isolated Subprocess (Windows Job Object / Hardened DuckDB)"]
    Sandbox -->|"Reads Staged Copies Only"| Staging
    DetVerifier -->|"SSE Progress + Preview + Diagnostics"| UI
    UI -->|"Human Clicks Approve & Export"| Exporter["Deterministic Export Sink (exporter.py)"]
    Exporter -->|"Re-Hash Originals (HTTP 409 on Drift)"| Sources
    Exporter -->|"output.xlsx (quotePrefix) + transform.py + audit.json"| Outputs[("Documents/AnalyticsAgent_Outputs/")]
```

### 2.1 Adaptive Fast-Path Routing Rules (Zero-LLM)

Before calling any LLM, a deterministic Python router inspects the profiler signals and request metadata so simple tasks stay fast while complex tasks automatically engage full multi-step reasoning:

- **Fast-Path (1 LLM call: Coder → Deterministic Verifier)** triggers when **all** of the following hold:
  - 1–2 explicitly selected files with clean headers (`detected_header_row == 0`) and a single active sheet each,
  - No profiler flags (no ambiguous `DD/MM` vs `MM/DD` dates, no dirty/duplicate join-key warnings, no multi-sheet ambiguity),
  - Straightforward transformation prompt (merge, filter, clean, deduplicate).
  - *Automatic Escalation:* If the Deterministic Verifier detects an unexpected silent anomaly (e.g., 0% join match, row explosion, or major null spike), the run automatically escalates to the Critic/Coder repair step.
- **Full Multi-Step Path (Analyst/Explorer → optional Clarification Pause → Coder → Deterministic Verifier → optional Critic)** triggers automatically when **any** complexity signal holds:
  - 3+ files, multi-sheet workbooks, or messy non-zero header rows,
  - Chat-driven file discovery is needed,
  - Profiler flags dirty keys (leading zeros, whitespace/casing mismatches, high nulls) or ambiguous date formats,
  - Multi-step reconciliation, discrepancy auditing, or complex business rules are requested.

### 2.2 Agent Creation Roster by Phase

| Phase | Agent / Component Created or Upgraded | Type | Role, Tools & When It Runs |
| :--- | :--- | :--- | :--- |
| **Phase 0** | **1. Deterministic Path Router** | Zero-LLM Python | Runs first on every request; selects **Fast-Path** vs. **Full Multi-Step Path** from profiler signals. |
| **Phase 0** | **2. Analyst / Explorer Agent** | Pydantic AI | Runs on Full Path; uses read-only `explorer.py` tools (distinct values, join-key overlap, date check, bounded DuckDB summary); outputs `PlanSpec` or pauses with a `ClarificationRequest`. |
| **Phase 0** | **3. Coder Agent** | Pydantic AI | Runs on both Fast-Path and Full Path; generates self-contained `transform.py` + bounded 3-retry traceback repair loop. |
| **Phase 0** | **4. Deterministic Verifier** (`verifier.py`) | Zero-LLM Python | Runs after **every** preview (row expansion, join match rates, null spikes, numeric totals). |
| **Phase 0** | **5. Verifier / Critic Agent** | Pydantic AI | Runs **only** when the Deterministic Verifier flags a serious anomaly; diagnoses silent logic bugs and triggers at most 1 targeted Coder fix or writes plain-English warnings. |
| **Phase 1** | *(No new agents)* — **Upgrade Analyst & Coder** | Existing Agents + Eval Suite | Adds messy-header/multi-sheet awareness, PII-masked profiling, automatic date-ambiguity clarification pauses, multi-turn refinement, and the **10–15 case Golden Eval Suite**. |
| **Phase 2** | *(No new LLM agents)* — **Deterministic Recipe Runner** (`recipes.py`) | Zero-LLM Python | Runs saved `transform.py` recipes directly through staging → sandbox → verifier → Approval Card with zero LLM calls. |
| **Phase 3** | **6. Discrepancy & Color-Coding Stylist Agent** (`stylist.py`) | Pydantic AI *(Eval-Gated)* | Audits outputs/workbooks for user-defined or statistical discrepancies and emits declarative `StyleSpec` rules rendered safely by deterministic `exporter.py`. |
| **Phase 3** | **7. Charts & Report Agent** (`reporter.py`) | Pydantic AI *(Eval-Gated)* | Designs static `matplotlib` (`Agg`) PNG charts and optional `report.html` / Excel `Summary` sheet saved inside the audit folder. |
| **Phase 4** | *(Deterministic connectors/sinks)* — Drive, Web, DB Push + optional MCP | Python Tools & Sinks | `tools_drive.py`, `tools_web.py`, and approved transactional `db_sink.py` (optionally adding a DB **Schema-Mapping Assistant** only if evals show a real need). |

---

## 3. Hardened Security, Isolation & Data Contracts

These contracts reflect realistic threat modeling—avoiding overstated claims while enforcing concrete, testable protections:

| Guardrail | Concrete Implementation | Threat / Failure Mode Addressed |
| :--- | :--- | :--- |
| **Localhost API Protection** | Startup CSPRNG `session_token` (`secrets.token_urlsafe(32)`). Middleware enforces exact `Host` (`127.0.0.1:<port>` or `localhost:<port>` → else HTTP 403) and `X-Session-Token` on `/api/*` (else HTTP 401). No wildcard CORS. SSE uses `fetch()` stream headers (no tokens in URLs). | Cross-origin browser attacks, DNS rebinding, local port snooping. |
| **True Read-Only Source Protection (Copy-to-Staging)** | Selected files are **copied** into `<staging_dir>/inputs/<file_id><ext>` while computing SHA-256 from the exact copied bytes (staged copies marked read-only). `transform.py` **only receives staged copy paths—never `Downloads`**. On export approval, the original file is re-hashed and compared (`HTTP 409` if changed). | Guarantees originals are physically untouched rather than relying on script obedience. |
| **Realistic Subprocess Isolation** | Frozen-compatible child worker (`AnalyticsAgent.exe --run-script ...` / `python -m app.main --run-script ...`), `stdin=DEVNULL`, scrubbed `env` (no API keys/tokens), clean temp `cwd`, 60s timeout. **Windows Job Objects** (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` + memory cap, no admin needed) and **Linux process groups** (`start_new_session=True` + `killpg` + `RLIMIT_AS`). | Prevents hangs, runaway memory, orphaned child processes, and env secret leaks. |
| **Hardened DuckDB Helper** | Inject a pre-configured `safe_duckdb_connect()` into scripts: `autoinstall_known_extensions = false`, `autoload_known_extensions = false`, `allow_community_extensions = false`, `allowed_directories` restricted strictly to the staging dir (or `enable_external_access = false`), and `lock_configuration = true`. | Prevents accidental network extension downloads or `COPY ... TO` writes outside staging. |
| **AST Mistake Catcher & Anomaly Flagger** | Explicitly framed as a **mistake catcher and anomaly flagger** (not a malware sandbox boundary). Flags/blocks disallowed modules (`subprocess`, `socket`, `requests`, `httpx`, `urllib`, `shutil`, `ctypes`) and suspicious dynamic execution (`__import__`, `eval`, `exec`, `getattr` on builtins), surfacing a red warning badge in the UI if triggered. | Catches LLM footguns and surfaces suspicious generated code for human review. |
| **Prompt Injection Defense for Spreadsheet Cells** | Cell samples sent to the LLM are strictly truncated (max 120 chars/cell, control chars stripped, 5–10 rows max) and wrapped inside explicitly delimited `<untrusted_spreadsheet_sample>` JSON blocks with system instructions to treat all cell values/headers strictly as data, never commands. Combined with scrubbed env, staged-only inputs, and human review of `transform.py`. | Mitigates adversarial text embedded inside third-party CSV/Excel cells. |
| **Exact-Value Excel Formula Protection (`quotePrefix`)** | For string cells starting with `=`, `+`, `-`, `@` (or leading `\t`, `\r`, `\n`, space followed by those), write **`cell.data_type = 's'`**, **`cell.number_format = '@'`** and **`cell.quotePrefix = True`** in OpenPyXL—**without mutating the underlying string with a literal leading `'`**! Numeric columns (`int`, `float`, `Decimal`, including negative numbers like `-42.5`) stay true Excel numbers. `audit.json` logs `formula_cells_protected`. | Blocks Excel formula execution (even on cell edit) while keeping cell strings 100% exact for audits and future DB pushes, without mangling `"-5"`, `"- note"`, or `"+234..."`. |
| **Leading-Zero & Long-ID Preservation** | Profiler detects leading-zero patterns (`^0\d+$`), long digit strings (`>=12` digits), and ID/phone/account/code column names. Staging uses `.parquet` to preserve string dtypes end-to-end. `exporter.py` explicitly writes string/ID columns with `data_type = 's'` and `number_format = '@'`. | Prevents Excel from stripping leading zeros or converting IDs to scientific notation. |
| **Zero Plaintext Secrets** | All API keys and future OAuth/DB credentials stored solely in `keyring` (`WorkplaceAnalyticsAgent`). Log redaction filter scrubs tokens/keys from `app.log` and `audit.json`. | Eliminates credential leaks on disk or in shared audit bundles. |
| **Frozen Diagnostics & `--self-test`** | Frozen runs (`console=False`) redirect `stdout`/`stderr` and rotating logs to `<data_dir>/app.log`. `--self-test` verifies imports, ephemeral FastAPI health/token/Host checks, hardened DuckDB + Pandas + OpenPyXL round-trip (including `quotePrefix` XML check), and exits `0`. | Catches PyInstaller hidden-import failures in CI before shipping `.exe`. |

---

## 4. Target Repository Structure

```text
<workspace-root>/
├── IMPLEMENTATION_PLAN.md      # Living architecture & step-by-step plan
├── app/
│   ├── __init__.py
│   ├── _version.py             # Default "0.0.0-dev"; overwritten by CI on v* tags
│   ├── main.py                 # Entrypoint: PyWebview GUI, --self-test, --run-script, --dev-browser
│   ├── paths.py                # sys._MEIPASS, platformdirs, ANALYTICSAGENT_DATA_DIR, settings.json
│   ├── security.py             # CSPRNG token, Host/Token middleware, keyring wrapper, path guard, log redactor
│   ├── state.py                # SQLite session/workflow store (pause/resume, previews, chat history)
│   ├── server.py               # FastAPI routes, SSE stream, approval/clarification/export/system APIs
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── models.py           # Shared Pydantic contracts (FileProfile, PlanSpec, ClarificationRequest, Diagnostics, StyleSpec)
│   │   ├── tools_local.py      # Allowlisted discovery, opaque file_id, copy-to-staging, SHA-256
│   │   ├── profiler.py         # Sheet/header inspection, column stats, bounded truncated sampler, PII masker
│   │   ├── explorer.py         # Bounded read-only DuckDB/Pandas exploration tools (distincts, key overlap, date checks)
│   │   ├── sandbox.py          # Subprocess runner, Windows Job Objects / Linux pgid, hardened DuckDB, AST mistake catcher
│   │   ├── verifier.py         # Deterministic Python post-run verifier (row expansion, match rate, null spikes, totals)
│   │   ├── orchestrator.py     # Pydantic AI multi-role coordinator (Analyst/Explorer → Coder → Verifier/Critic + pause/resume)
│   │   ├── exporter.py         # Pluggable ExportSink + safe OpenPyXL writer (quotePrefix, leading zeros, style_spec hook, audit.json)
│   │   ├── recipes.py          # (Phase 2) Parameterized recipe storage & zero-LLM runner
│   │   ├── stylist.py          # (Phase 3) Excel discrepancy & conditional color-coding specialist agent
│   │   ├── reporter.py         # (Phase 3) Static matplotlib charts & HTML/Excel summary specialist agent
│   │   ├── tools_drive.py      # (Phase 4) Google Drive Desktop OAuth + staging download
│   │   ├── tools_web.py        # (Phase 4) User-supplied HTTPS fetcher with allowlist & SSRF guard
│   │   └── db_sink.py          # (Phase 4) Approved transactional DB push/append sink
│   └── ui/
│       └── index.html          # Zero-build, zero-CDN 3-pane desktop UI (HTML + CSS + plain JS)
├── tests/
│   ├── test_foundation.py      # Paths, settings, models, SQLite pause/resume state
│   ├── test_security.py        # Token/Host rejection, path traversal, staging isolation, secret redaction
│   ├── test_profiler.py        # Multi-sheet, messy headers, leading zeros, cell truncation, PII masking
│   ├── test_sandbox_export.py  # Timeout/Job Object kill, hardened DuckDB, AST warnings, quotePrefix XML check, hash mismatch refusal
│   ├── test_orchestrator.py    # Mocked multi-role loop: exploration tools, clarification pause/resume, 3-retry coder, deterministic verifier
│   └── eval_cases/             # (Phase 1/2) 10-15 golden synthetic benchmark prompts & expected outputs
├── packaging/
│   ├── app.spec                # PyInstaller --onedir build spec
│   └── installer.iss           # Inno Setup no-admin ({localappdata}) installer script
├── .github/
│   └── workflows/
│       └── release.yml         # Automated test, Windows build, --self-test, Inno Setup, release
├── .gitignore
├── pytest.ini
├── requirements.txt
└── requirements-dev.txt
```

---

## 5. Phased Implementation Plan (Re-Ordered for Risk Reduction)

### Phase 0: Hardened Core Engine, Multi-Role Pipeline & Windows Build Validation

Build and verify the core security/data invariants **first**, then wire the Pydantic AI multi-role pipeline, UI, and Windows CI build.

#### Step 0.1 — Project Bootstrap, Dependencies & Paths (`paths.py`, `models.py`, `state.py`) ✅ Complete
- Create `.gitignore`, `pytest.ini`, `requirements.txt`, `requirements-dev.txt`, `app/__init__.py`, `app/_version.py`.
- Dependencies (`requirements.txt`): `fastapi`, `uvicorn`, `pydantic`, `pydantic-ai-slim[google,openai,anthropic]`, `pywebview`, `pandas`, `duckdb`, `openpyxl`, `xlrd`, `pyarrow`, `keyring`, `platformdirs`, `httpx`.
- `app/paths.py`: `get_bundle_dir()` (`sys._MEIPASS`), `get_data_dir()` (`ANALYTICSAGENT_DATA_DIR` override → `platformdirs`), default provider Google Gemini (`gemini-2.5-flash`), default allowlisted folders (`~/Downloads`), default output dir (`~/Documents/AnalyticsAgent_Outputs`), atomic `settings.json` with secret-key guard.
- `app/agent/models.py`: typed Pydantic schemas for `FileMetadata`, `StagedInput`, `FileProfile`, `ClarificationRequest`, `PlanSpec`, `RunDiagnostics`, `StyleSpec` (extensible hook for Phase 3 Excel color-coding), `PreviewRecord`, `AuditBundle`, `ExportResult`, and `RunRecord`.
- `app/state.py`: lightweight SQLite session store (`<data_dir>/state.db`) tracking workflow runs (`running`, `awaiting_clarification`, `awaiting_approval`, `exported`, `failed`), chat/clarification turns, previews, and event timeline.

#### Step 0.2 — Security Middleware, Keyring & Path Guards (`app/security.py`, `tests/test_security.py`) ✅ Complete
- `generate_session_token()`, `LocalhostSecurityMiddleware` (strict `Host` check → 403, `X-Session-Token` on `/api/*` → 401, no wildcard CORS, defensive headers).
- `SecretStore` wrapping `keyring` with injectable test backend.
- `validate_allowed_path()` resolving symlinks and rejecting traversal.
- `RedactingLogFilter` stripping session tokens and secrets from logs.

#### Step 0.3 — File Registry, Copy-to-Staging & Bounded Profiler (`tools_local.py`, `profiler.py`, `tests/test_profiler.py`)
- `tools_local.py`:
  - Scans allowlisted folders for `.csv`, `.xlsx`, `.xls` (skipping `~$*`), maps opaque `file_id` → canonical path, inspects sheet names lightweight.
  - `stage_inputs(file_ids, staging_dir)`: copies each selected input into `<staging_dir>/inputs/<file_id><ext>`, computes SHA-256 during copy, marks staged copies read-only (`0444`).
  - `compute_sha256(path)` for re-hashing originals on export approval.
- `profiler.py`:
  - Extracts sheet names, detected header row, row/column counts, inferred types, null %, unique counts, leading-zero / long-ID flags, format notes, and 5–10 bounded rows (plus up to 5 distinct values for categorical/dirty columns).
  - Enforces prompt-injection safety: cell values truncated to 120 chars, control chars stripped, serialized for `<untrusted_spreadsheet_sample>` framing.
  - Exposes `mask_columns` hook (basic masker in Phase 0, expanded with UI + join-preserving pseudonymization in Phase 1).

#### Step 0.4 — Isolated Subprocess Sandbox, Hardened DuckDB & Deterministic Verifier (`sandbox.py`, `explorer.py`, `verifier.py`)
- `sandbox.py`:
  - Runs generated `transform.py` via frozen-safe `[sys.executable, "--run-script", ...]` (or `python -m app.main --run-script ...`).
  - Enforces OS-level process-tree cleanup & memory caps: **Windows Job Objects** (`CreateJobObjectW` + `KILL_ON_JOB_CLOSE` + memory limit) on Windows; `start_new_session=True` + `killpg` + memory limit on Linux.
  - Scrubbed environment (no API keys/tokens), `stdin=DEVNULL`, clean temp `cwd`, 60s timeout.
  - Injects `safe_duckdb_connect()` with `autoinstall_known_extensions=false`, `autoload_known_extensions=false`, `allow_community_extensions=false`, `allowed_directories=[staging_dir]`, and `lock_configuration=true`.
  - Runs the **AST Mistake Catcher & Anomaly Flagger**, blocking clear footguns and flagging dynamic/unusual constructs for UI visibility.
- `explorer.py`:
  - Safe, bounded, read-only exploration tools callable by the Analyst/Explorer agent against **staged copies only**:
    - `sample_distinct_values(file_id, column, limit=25)`
    - `check_join_key_overlap(left_file_id, left_col, right_file_id, right_col)` (reports match %, unmatched samples, whitespace/case mismatches, duplicate key counts)
    - `inspect_date_formats(file_id, column)` (detects `DD/MM` vs `MM/DD` ambiguity)
    - `run_readonly_summary_query(sql)` (executes bounded read-only DuckDB query against staged files inside the sandbox with a strict row/char return cap—never returning full tables!).
- `verifier.py` (**Deterministic Python — Zero LLM**):
  - Runs automatically on every staging `.parquet` output vs. input profiles:
    - Input row counts (per file + primary file) vs. output row count.
    - **Row-Expansion Warning** (`output_rows > primary_input_rows`).
    - Join match-rate & unmatched count analysis.
    - Sudden null-spike detection on output columns.
    - Numeric total / sum sanity check when primary numeric columns exist.
    - Produces first 50 preview rows + column null/dtype summary.

#### Step 0.5 — Deterministic Export Sink & Safe OpenPyXL Writer (`exporter.py`, `tests/test_sandbox_export.py`)
- Abstract `ExportSink` base protocol (with `ExcelExportSink` in Phase 0 and `DatabaseExportSink` in Phase 4).
- Pre-export **Re-Hash Gate**: re-hashes every original source file against preview SHA-256; raises `SourceHashMismatchError` (`HTTP 409`) on any mismatch or missing file.
- Creates `<output_dir>/<YYYY-MM-DD_HHMMSS>_<slug>/` containing:
  - `output.xlsx`:
    - **Exact-value formula safety**: string cells matching risky prefixes (`=`, `+`, `-`, `@`, or leading `\t`/`\r`/`\n`/spaces + those) written with `data_type = 's'`, `number_format = '@'`, and **`quotePrefix = True`** (zero string mutation; zero `<f>` XML tags). Numeric cells remain numeric.
    - **Leading-zero & long-ID preservation**: string/ID columns written with `data_type = 's'` and `number_format = '@'`.
    - Clean workplace formatting (bold frozen header, auto-filter, bounded column widths) + optional `StyleSpec` hook ready for Phase 3 row/cell color-coding.
  - `transform.py` (exact script executed).
  - `audit.json` (prompt, clarifications, refinements, app version, UTC timestamp, inputs + SHA-256 hashes, row stats, `formula_cells_protected`, warnings acknowledged, output hashes—zero secrets).
- `tests/test_sandbox_export.py`: verifies staging-only isolation (originals never passed), timeout/process-tree kill, hardened DuckDB config, AST mistake catcher, **`quotePrefix` + raw `.xlsx` XML verification (no `<f>` tag, exact string preserved, `-42.5` stays numeric)**, leading-zero round-trip, and SHA-256 hash-change refusal.

#### Step 0.6 — Pydantic AI Multi-Role Orchestrator (`orchestrator.py`, `tests/test_orchestrator.py`)
- Implements the 5 Phase 0 components from Section 2.2 using **Pydantic AI** with model-agnostic provider configuration (Google Gemini default, plus OpenAI, Anthropic, OpenAI-compatible):
  1. **Deterministic Path Router** (zero-LLM): evaluates profiler signals to route clean/simple tasks onto the **Fast-Path** (straight to Coder) and messy/multi-file/ambiguous tasks onto the **Full Multi-Step Path**.
  2. **Analyst / Explorer Agent**: runs on the Full Path; inspects bounded profiles (delimited as `<untrusted_spreadsheet_sample>`), calls read-only `explorer.py` tools, and either emits a structured `ClarificationRequest` (pausing run state in SQLite for user reply!) or produces a concrete `PlanSpec`.
  3. **Coder Agent**: implements the task/`PlanSpec` as a self-contained `transform.py` using `pandas`/`duckdb` (via `safe_duckdb_connect`), executes in `sandbox.py`, and runs a bounded **3-retry traceback self-correction loop**.
  4. **Deterministic Verifier (`verifier.py`) + Conditional Verifier / Critic Agent**: always runs deterministic checks; if anomalies (silent 0% join, unexpected row explosion, major null spike) are detected—even on Fast-Path runs—escalates to the Critic Agent (max 1 targeted repair pass or clear plain-English warnings on the Approval Card).
- Emits structured progress events for SSE streaming (`discovering → staging → profiling → routing → [exploring → awaiting_clarification] → generating → running_preview (Attempt N/3) → verifying → ready_for_approval`).
- `tests/test_orchestrator.py`: mocks Pydantic AI models to verify Fast-Path vs. Full-Path routing, exploration tool calls, mid-run pause/resume on clarification, 3-retry traceback repair, deterministic verifier anomaly escalation, and end-to-end preview → approve → export.

#### Step 0.7 — FastAPI Server, Desktop Shell (`main.py`) & 3-Pane UI (`index.html`)
- `app/server.py`:
  - `GET /` (injects startup `session_token` safely), `GET /api/health`
  - `GET /api/files`, `POST /api/files/refresh`, `GET /api/files/{file_id}/profile`
  - `POST /api/runs/stream` (SSE stream via `fetch()`), `POST /api/runs/{run_id}/clarify` (resumes paused SQLite run with user answer), `POST /api/runs/{run_id}/refine` (follow-up refinement)
  - `POST /api/previews/{preview_id}/export` (re-hash gate + export)
  - `POST /api/system/open-path` (strictly restricted to `output_dir`)
  - `GET /api/settings`, `PUT /api/settings` (keyring API key management), `POST /api/settings/pick-folder`
- `app/main.py`:
  - `--run-script`: internal sandbox worker (zero GUI/FastAPI imports).
  - `--self-test`: verifies imports, FastAPI boot on `127.0.0.1:0`, token auth (200/401), Host check (403), hardened DuckDB + Pandas + OpenPyXL `quotePrefix` XML round-trip, exits `0`.
  - `--dev-browser`: Linux dev mode without WebKit.
  - Default mode: rotating `<data_dir>/app.log` + stdout/stderr redirection when frozen, Uvicorn thread, PyWebview window.
- `app/ui/index.html`:
  - **Left Sidebar**: Allowlisted folders, Refresh, searchable file checkboxes with metadata (sheets, size, modified time), Saved Recipes placeholder (Phase 2), Settings modal (LLM provider/model/base URL, keyring API key status, allowlisted folders, output dir, PII masking toggle).
  - **Center Pane**: Chat timeline, prompt composer + drag-and-drop file selector, live SSE progress stepper, interactive **Clarification Card** (when agent pauses to ask a question), and interactive **Approval Card** (source files/sheets/timestamps, diagnostic badges, Row-Expansion & AST warnings, `Approve & Export` and `Request Changes` buttons).
  - **Right Pane**: `Preview` tab (50 rows + column null/type summary), `Diagnostics` tab (row counts, join match rates, totals, warnings), `Script` tab (read-only `transform.py` + copy button), bottom Action Bar (`Open Output Folder`, `Open Excel File`, `Save as Recipe` Phase 2 badge).

#### Step 0.8 — Packaging, CI/CD & Windows Validation
- `packaging/app.spec`: PyInstaller `--onedir`, `console=False`, bundles `app/ui/index.html`, collects hidden imports (`uvicorn.*`, `duckdb`, `openpyxl`, `xlrd`, `pyarrow`, `keyring.backends.Windows`, `webview`, `pydantic_ai` + provider SDKs).
- `packaging/installer.iss`: Inno Setup 6 (`PrivilegesRequired=lowest`, `{localappdata}\Programs\AnalyticsAgent`, desktop & Start Menu shortcuts, `/DMyAppVersion`).
- `.github/workflows/release.yml`: exact verified workflow from blueprint Section 8 (`pytest` → version stamp → PyInstaller → frozen `AnalyticsAgent.exe --self-test` → Inno Setup → artifact upload → GitHub Release on `v*`).

> **Phase 0 "Done When" Gate:**
> 1. All unit & security tests (`pytest`) pass on Linux and `windows-latest`.
> 2. Frozen `AnalyticsAgent.exe --self-test` exits `0` in GitHub Actions.
> 3. A colleague installs the `.exe` on Windows **without admin rights**, saves an API key in Settings, merges two synthetic CSV/Excel files end-to-end, and receives verified `output.xlsx`, `transform.py`, and `audit.json`.
> 4. IT reviews Defender / SmartScreen / Smart App Control behavior.

---

### Phase 1: Real-World Spreadsheet Hardening & Evaluation Baseline

1. **Multi-Sheet & Messy-Header Detection**: Scoring-based header detection (skipping banner/title/merged rows) + per-file sheet dropdown & manual header-row override in the UI.
2. **In-App Folder Management**: Multi-folder allowlist add/remove + output directory picker via native PyWebview folder dialog.
3. **Format-Preserving PII Column Masking**: Per-column masking UI + session-salted deterministic pseudonymization in `profiler.py` so masked samples keep format shape and cross-table join equivalence without exposing personal records (NDPA governance).
4. **Expanded Pre-Approval Diagnostics & Clarifications**: Blank join keys, whitespace/case mismatches, automatic `DD/MM` vs `MM/DD` ambiguity clarification pause, low match rates, and duplicate-key lookup breakdowns.
5. **Golden Evaluation Suite (`tests/eval_cases/`)**: Introduce the initial **10–15 synthetic benchmark cases** here so every prompt, model, and future specialist agent change is measured objectively for accuracy and silent-error rate.

> **Phase 1 "Done When" Gate:**
> The team's messiest real weekly spreadsheets load, clean, and merge reliably without manual pre-editing in Excel, and the golden evaluation benchmark runs cleanly as a regression baseline.

---

### Phase 2: Weekly Productivity & Deterministic Recipes

1. **Save as Recipe (`app/agent/recipes.py`)**: Parameterize an approved `transform.py` with filename glob/pattern slots, sheet selectors, and expected column assertions saved under `<data_dir>/recipes/`.
2. **Zero-LLM Deterministic Reruns**: Click a saved recipe → resolve newest matching files in allowlisted folders → copy to staging & hash → validate expected columns (clear schema-drift error if missing) → run `transform.py` with **zero LLM calls** → standard Preview + Approval Card → export with `recipe_id` in `audit.json`.
3. **Large-File Progress Streaming**: Stage timing and progress indicators for large workbooks and multi-step runs.

> **Phase 2 "Done When" Gate:**
> One real recurring weekly workplace report runs from a saved recipe with zero LLM calls and matches the manual baseline row-for-row and total-for-total.

---

### Phase 3: Eval-Gated Specialist Agents (Excel Styling & Static Reports)

Added only where the evaluation suite and real team workflows prove clear value, while preserving all deterministic export guardrails:

1. **Excel Discrepancy & Color-Coding Specialist (`app/agent/stylist.py`)**:
   - Scans staged workbooks/outputs for user-defined or statistical discrepancies (mismatched totals, missing IDs, threshold breaches, inconsistent categories).
   - Emits a declarative **`StyleSpec` (`style_spec.json`)** (row/cell conditional fill colors, legend tab, discrepancy summary) rather than raw OpenPyXL code—so deterministic `exporter.py` applies color coding *after* `quotePrefix` formula protection and leading-zero preservation.
2. **Static Visualizations & Reports Specialist (`app/agent/reporter.py`)**:
   - Uses `matplotlib` (`Agg` headless backend) to render static PNG charts and an optional `report.html` summary saved in the same timestamped audit folder (and optionally embedded on a `Summary` sheet in `output.xlsx`).

> **Phase 3 "Done When" Gate:**
> A discrepancy-audit workbook exports with accurate conditional color coding and embedded summary chart while passing all formula-safety (`quotePrefix`), leading-zero, and evaluation-suite checks.

---

### Phase 4: Connectors, Data Engineering & Optional External MCP

1. **Google Drive Connector (`app/agent/tools_drive.py`)**: Desktop OAuth (`InstalledAppFlow.run_local_server(port=0)`), Internal Workspace audience, `keyring` token storage + Sign Out revocation, download/export Sheets to staging cache → same hash/sandbox/approval/audit pipeline.
2. **Controlled Web Downloads (`app/agent/tools_web.py`)**: Strictly user-supplied HTTPS URLs (never LLM-invented), configurable domain allowlist, post-DNS SSRF blocking (no loopback/private/link-local IPs), response size/timeout caps, `httpx` + `pandas.read_html()`, full URL provenance in `audit.json`.
3. **Approved Database Push / Append Sink (`app/agent/db_sink.py`)**: Deterministic `DatabaseExportSink` (SQLAlchemy + `keyring` DB credentials). LLM scripts still never touch databases—users preview exact rows + target schema compatibility, approve *"Append N rows to `<table_name>`"*, and deterministic Python executes a transaction with rollback on error and full audit logging.
4. **Optional External MCP Integration (Phase 4+/5)**: Leverage Pydantic AI's built-in MCP client for read-only enterprise connectors (routed into staging + SHA-256), keeping any write MCP tools strictly behind the Human Approval Gate.

> **Phase 4 "Done When" Gate:**
> Colleagues merge Google Drive and allowlisted web datasets with local files, and verified results push safely to a test database through the human approval gate with full provenance in `audit.json`.

---

## 6. Confirmed Project Setup

- **Repository root**: `/home/munal/Desktop/workspace analytic agent/` (Git initialized on `main`)
- **Initial LLM provider**: Google Gemini (`gemini-2.5-flash` default; OpenAI, Anthropic, and OpenAI-compatible also supported in Settings)
- **Progress**: Phase 0 — Steps 0.1 & 0.2 complete (`11/11` tests passing). Next: Step 0.3 (`app/agent/tools_local.py`, `app/agent/profiler.py`, `tests/test_profiler.py`).

