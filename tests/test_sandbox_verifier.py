"""Unit tests for Step 0.4: sandbox, hardened DuckDB, explorer, and deterministic verifier."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from app.agent.explorer import StagedExplorer
from app.agent.profiler import profile_staged_input
from app.agent.sandbox import (
    create_hardened_duckdb,
    inspect_script_ast,
    run_transform_in_sandbox,
)
from app.agent.tools_local import FileRegistry
from app.agent.verifier import verify_output


def test_hardened_duckdb_blocks_outside_files_copy_and_reconfig(tmp_path: Path) -> None:
    allowed_dir = tmp_path / "staging_inputs"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    outside_dir.mkdir()

    ok_csv = allowed_dir / "ok.csv"
    outside_csv = outside_dir / "secret.csv"
    ok_csv.write_text("id,val\n001,10\n", encoding="utf-8")
    outside_csv.write_text("id,val\n999,99\n", encoding="utf-8")

    con = create_hardened_duckdb(allowed_dirs=[allowed_dir], memory_limit_mb=256)
    try:
        rows = con.execute(f"SELECT * FROM read_csv_auto('{ok_csv}')").fetchall()
        assert len(rows) == 1

        with pytest.raises(duckdb.PermissionException):
            con.execute(f"SELECT * FROM read_csv_auto('{outside_csv}')").fetchall()

        with pytest.raises(duckdb.PermissionException):
            con.execute(f"COPY (SELECT 1) TO '{outside_dir / 'leak.csv'}'")

        # Configuration is locked against tampering.
        with pytest.raises(duckdb.InvalidInputException):
            con.execute("SET enable_external_access = true")
    finally:
        con.close()


def test_ast_mistake_catcher_blocks_footguns_and_flags_anomalies() -> None:
    clean_code = """
import pandas as pd

def transform(inputs):
    fid = next(iter(inputs))
    return pd.read_csv(inputs[fid]["path"], dtype=str)
"""
    clean_res = inspect_script_ast(clean_code)
    assert clean_res.ok is True
    assert clean_res.blocking_errors == []
    assert clean_res.warnings == []

    bad_code = """
import subprocess
import requests

def transform(inputs):
    eval("1+1")
    return None
"""
    bad_res = inspect_script_ast(bad_code)
    assert bad_res.ok is False
    assert any("subprocess" in e for e in bad_res.blocking_errors)
    assert any("requests" in e for e in bad_res.blocking_errors)
    assert any("eval" in e for e in bad_res.blocking_errors)

    warn_code = """
import os
import pandas as pd

def transform(inputs):
    _ = getattr(pd, "DataFrame")
    return pd.DataFrame({"a": [1]})
"""
    warn_res = inspect_script_ast(warn_code)
    assert warn_res.ok is True
    assert any("os" in w for w in warn_res.warnings)
    assert any("getattr" in w for w in warn_res.warnings)

    missing_fn = inspect_script_ast("x = 1 + 1\n")
    assert missing_fn.ok is False
    assert any("def transform" in e for e in missing_fn.blocking_errors)


def test_sandbox_executes_duckdb_pandas_scrubs_env_and_isolates_originals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloads = tmp_path / "Downloads"
    staging = tmp_path / "staging_run"
    downloads.mkdir()

    sales = downloads / "sales.csv"
    sales.write_text("staff_id,amount\n00741,100.5\n00742,250.0\n", encoding="utf-8")

    # Inject a fake API key into parent process env; child must NOT see it.
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyParentOnlySecret_DO_NOT_LEAK")

    registry = FileRegistry([downloads])
    fid = registry.refresh()[0].file_id
    staged = registry.stage_inputs([fid], staging)

    script = """
import os
import pandas as pd

def transform(inputs, con):
    info = next(iter(inputs.values()))
    assert "Downloads" not in info["path"], f"Original path leaked: {info['path']}"
    assert "GEMINI_API_KEY" not in os.environ, "Secret env var leaked to subprocess!"
    df = pd.read_csv(info["path"], dtype={"staff_id": str})
    con.register("sales_tbl", df)
    out = con.execute("SELECT staff_id, amount * 2 AS doubled FROM sales_tbl ORDER BY staff_id").df()
    return out
"""
    res = run_transform_in_sandbox(script, staged, staging, timeout_sec=15)
    assert res.success is True, res.traceback_text
    assert res.staging_parquet_path is not None
    assert res.staging_parquet_path.exists()
    assert res.staging_meta_path is not None
    assert any("os" in w for w in res.ast_check.warnings)

    out_df = pd.read_parquet(res.staging_parquet_path)
    assert list(out_df["staff_id"]) == ["00741", "00742"]
    assert list(out_df["doubled"]) == [201.0, 500.0]


def test_sandbox_enforces_timeout_and_captures_tracebacks(tmp_path: Path) -> None:
    downloads = tmp_path / "Downloads"
    staging = tmp_path / "staging_timeout"
    downloads.mkdir()
    (downloads / "tiny.csv").write_text("id\n1\n", encoding="utf-8")

    registry = FileRegistry([downloads])
    fid = registry.refresh()[0].file_id
    staged = registry.stage_inputs([fid], staging)

    hang_script = """
import time
import pandas as pd

def transform(inputs):
    time.sleep(10)
    return pd.DataFrame({"x": [1]})
"""
    timeout_res = run_transform_in_sandbox(hang_script, staged, staging, timeout_sec=1)
    assert timeout_res.success is False
    assert timeout_res.timed_out is True
    assert "timed out" in timeout_res.traceback_text.lower()

    buggy_script = """
import pandas as pd

def transform(inputs):
    df = pd.DataFrame({"a": [1]})
    return df[["nonexistent_col"]]
"""
    err_res = run_transform_in_sandbox(buggy_script, staged, staging, timeout_sec=10)
    assert err_res.success is False
    assert err_res.timed_out is False
    assert "KeyError" in err_res.traceback_text
    assert "nonexistent_col" in err_res.traceback_text


def test_explorer_tools_probe_keys_dates_and_readonly_sql(tmp_path: Path) -> None:
    downloads = tmp_path / "Downloads"
    staging = tmp_path / "staging_explore"
    downloads.mkdir()

    (downloads / "orders.csv").write_text(
        "staff_id,order_date,region,amount\n"
        "00741,03/04/2026, Lagos ,100\n"
        "00742,05/11/2026,lagos,200\n"
        "00743,07/08/2026,Abuja,300\n",
        encoding="utf-8",
    )
    (downloads / "staff.csv").write_text(
        "staff_id,dept\n"
        "741,Finance\n"
        "741,Audit\n"
        "742,Ops\n",
        encoding="utf-8",
    )

    registry = FileRegistry([downloads])
    by_name = {m.filename: m.file_id for m in registry.refresh()}
    staged = registry.stage_inputs([by_name["orders.csv"], by_name["staff.csv"]], staging)

    explorer = StagedExplorer(staged, staging)

    # 1. Distinct values detect whitespace & case variants.
    distincts = explorer.sample_distinct_values(by_name["orders.csv"], "region")
    assert distincts["has_whitespace_padding"] is True
    assert distincts["has_case_variants"] is True

    # 2. Join overlap catches leading-zero mismatch & duplicate lookup keys!
    overlap = explorer.check_join_key_overlap(
        by_name["orders.csv"], "staff_id", by_name["staff.csv"], "staff_id"
    )
    assert overlap["exact_match_rate_pct"] == 0.0
    assert overlap["leading_zero_stripped_match_rate_pct"] == 66.67
    assert overlap["right_lookup_has_duplicates"] is True
    assert overlap["right_duplicate_key_rows"] == 1

    # 3. Date format inspection detects DD/MM vs MM/DD ambiguity.
    dates = explorer.inspect_date_formats(by_name["orders.csv"], "order_date")
    assert dates["is_ambiguous_dmy_vs_mdy"] is True

    # 4. Read-only summary query works & blocks mutating SQL.
    q_res = explorer.run_readonly_summary_query(
        "SELECT COUNT(*) AS cnt FROM file_1"
    )
    assert q_res["row_count"] == 1
    assert q_res["rows"][0]["cnt"] == "3"

    with pytest.raises(ValueError, match="read-only|forbidden"):
        explorer.run_readonly_summary_query("COPY (SELECT 1) TO '/tmp/evil.csv'")


def test_deterministic_verifier_catches_row_expansion_and_zero_join_match(
    tmp_path: Path,
) -> None:
    downloads = tmp_path / "Downloads"
    staging = tmp_path / "staging_verify"
    downloads.mkdir()

    (downloads / "sales.csv").write_text(
        "staff_id,amount\n00741,100\n00742,200\n00743,300\n", encoding="utf-8"
    )
    (downloads / "lookup.csv").write_text(
        "staff_id,dept\n00741,Finance\n00741,Audit\n00742,Ops\n", encoding="utf-8"
    )

    registry = FileRegistry([downloads])
    by_name = {m.filename: m.file_id for m in registry.refresh()}
    sales_id = by_name["sales.csv"]
    lookup_id = by_name["lookup.csv"]
    staged = registry.stage_inputs([sales_id, lookup_id], staging)
    profiles = [profile_staged_input(s) for s in staged]

    # Case A: Many-to-many / duplicate lookup join causes row expansion (4 rows > 3 input rows).
    expand_script = f"""
import pandas as pd

def transform(inputs):
    left = pd.read_csv(inputs["{sales_id}"]["path"], dtype={{"staff_id": str}})
    right = pd.read_csv(inputs["{lookup_id}"]["path"], dtype={{"staff_id": str}})
    return left.merge(right, on="staff_id", how="left")
"""
    res_a = run_transform_in_sandbox(expand_script, staged, staging)
    assert res_a.success is True and res_a.staging_parquet_path is not None

    ver_a = verify_output(
        res_a.staging_parquet_path,
        staged,
        profiles,
        primary_file_id=sales_id,
        execution_ms=res_a.execution_ms,
        staging_meta_path=res_a.staging_meta_path,
    )
    assert ver_a.diagnostics.row_expansion_detected is True
    assert ver_a.diagnostics.output_rows == 4
    assert ver_a.diagnostics.primary_input_rows == 3
    assert any(w.code == "ROW_EXPANSION" for w in ver_a.diagnostics.warnings)
    assert ver_a.needs_critic_review is True
    assert ver_a.diagnostics.numeric_totals["amount"] == 700.0  # Double-counted!

    # Case B: Silent 0% join match (mismatched string vs int key -> left join produces all-null dept).
    zero_match_script = f"""
import pandas as pd

def transform(inputs):
    left = pd.read_csv(inputs["{sales_id}"]["path"], dtype={{"staff_id": str}})
    right = pd.read_csv(inputs["{lookup_id}"]["path"], dtype={{"staff_id": str}})
    right["staff_id"] = right["staff_id"].str.lstrip("0")
    return left.merge(right, on="staff_id", how="left")
"""
    res_b = run_transform_in_sandbox(zero_match_script, staged, staging)
    assert res_b.success is True and res_b.staging_parquet_path is not None

    ver_b = verify_output(
        res_b.staging_parquet_path,
        staged,
        profiles,
        primary_file_id=sales_id,
        staging_meta_path=res_b.staging_meta_path,
        ast_warnings=["Synthetic AST warning"],
    )
    assert ver_b.diagnostics.join_match_rate == 0.0
    codes = {w.code for w in ver_b.diagnostics.warnings}
    assert "ZERO_JOIN_MATCH" in codes
    assert "NULL_SPIKE" in codes
    assert "AST_ANOMALY" in codes
    assert ver_b.needs_critic_review is True

