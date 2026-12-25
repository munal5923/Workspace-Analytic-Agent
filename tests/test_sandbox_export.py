"""Unit & integration tests for Step 0.5: deterministic Excel exporter,
exact-value quotePrefix formula safety, leading-zero round-trips, StyleSpec
color-coding seam, audit.json integrity, and SHA-256 hash-mismatch refusal.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from app.agent.exporter import (
    ExcelExportSink,
    SourceHashMismatchError,
    write_safe_excel,
)
from app.agent.models import (
    PreviewRecord,
    RouteMode,
    RunRecord,
    StyleRule,
    StyleSpec,
)
from app.agent.profiler import profile_staged_input
from app.agent.sandbox import run_transform_in_sandbox
from app.agent.tools_local import FileRegistry, compute_sha256
from app.agent.verifier import verify_output


def test_excel_formula_protection_uses_quoteprefix_without_mutating_values(
    tmp_path: Path,
) -> None:
    df = pd.DataFrame(
        {
            "staff_id": ["00741", "00009", "08012345678", "1234567890123456", "00100"],
            "raw_note": [
                "=SUM(A1:A5)",
                "+2348012345678",
                "- note item",
                "@CMD('calc')",
                "\t=1+1",
            ],
            "signed_amount": [-42.5, 100.0, -0.75, 500.0, 0.0],
        }
    )

    xlsx_path = tmp_path / "safe_output.xlsx"
    protected_count = write_safe_excel(
        df,
        xlsx_path,
        text_preserved_columns={"staff_id", "raw_note"},
    )
    assert protected_count == 5

    # Inspect raw OOXML zip to guarantee ZERO <f> formula tags exist and quotePrefix="1" is set.
    with zipfile.ZipFile(xlsx_path) as zf:
        sheet_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        styles_xml = zf.read("xl/styles.xml").decode("utf-8")
        assert "<f>" not in sheet_xml and "<f " not in sheet_xml
        assert 'quotePrefix="1"' in styles_xml

    # Reload via OpenPyXL and verify exact unmutated values, leading zeros, and numeric types.
    wb = openpyxl.load_workbook(xlsx_path)
    try:
        ws = wb["Result"]
        assert ws.freeze_panes == "A2"
        assert ws.auto_filter.ref == "A1:C6"

        expected_ids = ["00741", "00009", "08012345678", "1234567890123456", "00100"]
        expected_notes = [
            "=SUM(A1:A5)",
            "+2348012345678",
            "- note item",
            "@CMD('calc')",
            "\t=1+1",
        ]
        expected_amounts = [-42.5, 100.0, -0.75, 500.0, 0.0]

        for idx in range(5):
            r = idx + 2
            c_id = ws.cell(row=r, column=1)
            assert c_id.value == expected_ids[idx]
            assert c_id.data_type == "s"
            assert c_id.number_format == "@"

            c_note = ws.cell(row=r, column=2)
            # Exact string preserved (NO literal "'" prepended to value!), yet quotePrefix=True!
            assert c_note.value == expected_notes[idx]
            assert not c_note.value.startswith("'")
            assert c_note.data_type == "s"
            assert c_note.quotePrefix is True

            c_amt = ws.cell(row=r, column=3)
            assert c_amt.value == expected_amounts[idx]
            assert c_amt.data_type == "n"
    finally:
        wb.close()


def test_excel_stylespec_color_coding_preserves_formula_and_leading_zero_safety(
    tmp_path: Path,
) -> None:
    df = pd.DataFrame(
        {
            "account_no": ["001234", "005678"],
            "note": ["=HYPERLINK('http://evil')", "Clean row"],
            "audit_flag": ["MISMATCH", "OK"],
        }
    )
    spec = StyleSpec(
        rules=[
            StyleRule(
                rule_type="row_highlight",
                column="audit_flag",
                match_value="MISMATCH",
                fill_hex="#FFE5E5",
                label="Discrepancy found",
            )
        ],
        add_legend_sheet=True,
    )
    xlsx_path = tmp_path / "styled.xlsx"
    protected = write_safe_excel(
        df,
        xlsx_path,
        text_preserved_columns={"account_no", "note", "audit_flag"},
        style_spec=spec,
    )
    assert protected == 1

    wb = openpyxl.load_workbook(xlsx_path)
    try:
        assert "Legend" in wb.sheetnames
        ws = wb["Result"]
        # Row 2 (MISMATCH) highlighted while keeping exact leading zero & formula protection.
        assert ws.cell(row=2, column=1).fill.start_color.rgb.endswith("FFE5E5")
        assert ws.cell(row=2, column=1).value == "001234"
        assert ws.cell(row=2, column=2).value == "=HYPERLINK('http://evil')"
        assert ws.cell(row=2, column=2).quotePrefix is True
        # Row 3 (OK) not highlighted red.
        assert not (ws.cell(row=3, column=1).fill.start_color.rgb or "").endswith("FFE5E5")
    finally:
        wb.close()


def test_end_to_end_export_bundle_and_hash_mismatch_refusal(tmp_path: Path) -> None:
    downloads = tmp_path / "Downloads"
    staging = tmp_path / "staging_export"
    output_dir = tmp_path / "AnalyticsAgent_Outputs"
    downloads.mkdir()

    src_csv = downloads / "sales_oct.csv"
    src_csv.write_text(
        "staff_id,comment,amount\n"
        "00741,=1+1,-25.5\n"
        "00742,- refund,150.0\n",
        encoding="utf-8",
    )

    registry = FileRegistry([downloads])
    fid = registry.refresh()[0].file_id
    staged = registry.stage_inputs([fid], staging)
    profiles = [profile_staged_input(s) for s in staged]

    script = f"""
import pandas as pd

def transform(inputs):
    return pd.read_csv(inputs["{fid}"]["path"], dtype={{"staff_id": str, "comment": str}})
"""
    sb_res = run_transform_in_sandbox(script, staged, staging)
    assert sb_res.success is True and sb_res.staging_parquet_path is not None

    ver = verify_output(
        sb_res.staging_parquet_path,
        staged,
        profiles,
        primary_file_id=fid,
        execution_ms=sb_res.execution_ms,
        staging_meta_path=sb_res.staging_meta_path,
    )

    run = RunRecord(
        run_id="run_exp_01",
        user_prompt="Clean October sales & preserve staff IDs",
        selected_file_ids=[fid],
        route_mode=RouteMode.FAST_PATH,
    )
    preview = PreviewRecord(
        preview_id="prev_exp_01",
        run_id=run.run_id,
        route_mode=RouteMode.FAST_PATH,
        plan_summary="Loaded October sales preserving staff_id leading zeros.",
        transform_code=script,
        staging_parquet_path=str(sb_res.staging_parquet_path),
        staged_inputs=staged,
        diagnostics=ver.diagnostics,
        preview_rows=ver.preview_rows,
        preview_columns=ver.preview_columns,
    )

    sink = ExcelExportSink()
    fake_secret = "AIzaSyNeverInAuditJson_987654"
    result = sink.export(
        preview,
        run,
        output_dir,
        secret_values_to_guard=[fake_secret],
    )

    out_xlsx = Path(result.output_xlsx_path)
    out_py = Path(result.transform_py_path)
    out_audit = Path(result.audit_json_path)

    assert out_xlsx.exists()
    assert out_py.exists()
    assert out_audit.exists()
    assert out_py.read_text(encoding="utf-8") == script

    audit_raw = out_audit.read_text(encoding="utf-8")
    assert fake_secret not in audit_raw
    audit_data = json.loads(audit_raw)
    assert audit_data["formula_cells_protected"] == 2
    assert audit_data["outputs"]["output_xlsx_sha256"] == compute_sha256(out_xlsx)
    assert audit_data["outputs"]["transform_py_sha256"] == compute_sha256(out_py)
    assert audit_data["inputs"][0]["sha256"] == staged[0].sha256
    assert audit_data["stats"]["output_rows"] == 2

    # Now mutate the original file in Downloads -> export MUST be refused!
    src_csv.write_text(
        "staff_id,comment,amount\n00741,=1+1,-25.5\n00742,- refund,999999.0\n",
        encoding="utf-8",
    )
    before_dirs = set(output_dir.iterdir())
    with pytest.raises(SourceHashMismatchError) as exc_info:
        sink.export(preview, run, output_dir)
    assert "changed since preview" in str(exc_info.value)
    # No partial output folder created when export is refused.
    assert set(output_dir.iterdir()) == before_dirs

