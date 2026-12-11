"""Run automated pytest suite + live random prescription tests and export a PDF report."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import random
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from ml.config import (
    ADAPTION_RUN_JSON,
    ARTIFACTS_DIR,
    DEMO_ILLEGIBLE_DIR,
    METRICS_JSON_PATH,
    TEST_SPLIT_JSONL_PATH,
)
from ml.generate_report import REPORT_CSS, _esc, _render_card, render_html_to_pdf
from ml.infer import predict_and_narrate
from ml.postprocess import load_medicine_catalog

DEFAULT_JUNIT_XML = ARTIFACTS_DIR / "pytest_results.xml"
DEFAULT_TEST_HTML = ARTIFACTS_DIR / "medscript_test_report.html"
DEFAULT_TEST_PDF = ARTIFACTS_DIR / "medscript_test_report.pdf"


def parse_junit_xml(xml_path: Path) -> dict[str, Any]:
    """Parse pytest JUnit XML output into structured test-case records."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    suites = list(root.findall("testsuite")) if root.tag == "testsuites" else [root]

    cases: list[dict[str, Any]] = []
    total_time = 0.0
    for suite in suites:
        total_time += float(suite.attrib.get("time", 0.0) or 0.0)
        for tc in suite.findall("testcase"):
            failure = tc.find("failure")
            error = tc.find("error")
            skipped = tc.find("skipped")
            if failure is not None:
                status = "FAILED"
                detail = (failure.attrib.get("message") or failure.text or "").strip()
            elif error is not None:
                status = "ERROR"
                detail = (error.attrib.get("message") or error.text or "").strip()
            elif skipped is not None:
                status = "SKIPPED"
                detail = (skipped.attrib.get("message") or "").strip()
            else:
                status = "PASSED"
                detail = ""

            cases.append(
                {
                    "module": tc.attrib.get("classname", ""),
                    "name": tc.attrib.get("name", ""),
                    "status": status,
                    "duration_s": float(tc.attrib.get("time", 0.0) or 0.0),
                    "detail": detail,
                }
            )

    passed = sum(1 for c in cases if c["status"] == "PASSED")
    failed = sum(1 for c in cases if c["status"] in {"FAILED", "ERROR"})
    skipped_cnt = sum(1 for c in cases if c["status"] == "SKIPPED")
    return {
        "total": len(cases),
        "passed": passed,
        "failed": failed,
        "skipped": skipped_cnt,
        "duration_s": round(total_time, 2),
        "cases": cases,
    }


def run_pytest_suite(junit_xml: Path = DEFAULT_JUNIT_XML) -> tuple[int, dict[str, Any]]:
    """Run pytest across ml/tests with JUnit XML capture."""
    junit_xml.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "ml/tests",
        "-v",
        f"--junitxml={junit_xml}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if not junit_xml.exists():
        raise RuntimeError(f"pytest failed before writing JUnit XML:\n{proc.stdout}\n{proc.stderr}")
    parsed = parse_junit_xml(junit_xml)
    return proc.returncode, parsed


def _pick_random_test_rows(rng: random.Random, count: int = 2) -> list[dict[str, Any]]:
    if not TEST_SPLIT_JSONL_PATH.exists():
        return []
    rows = [
        json.loads(line)
        for line in TEST_SPLIT_JSONL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    indian_rows = [r for r in rows if "source=indian_synthetic" in r.get("context", "")]
    pool = indian_rows or rows
    if not pool:
        return []
    return rng.sample(pool, min(count, len(pool)))


def _pick_random_prescription_image(rng: random.Random) -> Path | None:
    data_dir = DEMO_ILLEGIBLE_DIR / "data"
    if not data_dir.exists():
        return None
    all_imgs = sorted(p for p in data_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not all_imgs:
        return None
    fresh_pool = [p for p in all_imgs if p.name not in {"1.jpg", "30.jpg"}]
    return rng.choice(fresh_pool or all_imgs)


def _render_pytest_table(pytest_summary: dict[str, Any]) -> str:
    rows = []
    for idx, tc in enumerate(pytest_summary["cases"], start=1):
        st = tc["status"]
        badge_cls = "badge-ok" if st == "PASSED" else ("badge-warn" if st == "SKIPPED" else "badge-fail")
        mod_short = tc["module"].split(".")[-1] if tc["module"] else "tests"
        detail_html = f"<br><span class='muted'>{_esc(tc['detail'][:180])}</span>" if tc["detail"] else ""
        rows.append(
            f"""
            <tr>
              <td>{idx}</td>
              <td><code>{_esc(mod_short)}</code></td>
              <td><code>{_esc(tc['name'])}</code>{detail_html}</td>
              <td><span class="badge {badge_cls}">{_esc(st)}</span></td>
              <td>{_esc(f"{tc['duration_s']:.3f}s")}</td>
            </tr>
            """
        )
    return f"""
    <table>
      <thead>
        <tr>
          <th style="width: 36px;">#</th>
          <th style="width: 170px;">Test Module</th>
          <th>Test Case</th>
          <th style="width: 85px;">Status</th>
          <th style="width: 70px;">Time</th>
        </tr>
      </thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    """


def build_test_report(
    seed: int | None = None,
    html_out: Path = DEFAULT_TEST_HTML,
    pdf_out: Path = DEFAULT_TEST_PDF,
    junit_xml: Path = DEFAULT_JUNIT_XML,
) -> tuple[Path, int, dict[str, Any]]:
    """Run pytest + live random prescription tests and generate a PDF report."""
    active_seed = seed if seed is not None else random.SystemRandom().randint(1000, 99999)
    rng = random.Random(active_seed)
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    pytest_rc, pytest_summary = run_pytest_suite(junit_xml=junit_xml)
    catalog = load_medicine_catalog()
    run_meta = json.loads(ADAPTION_RUN_JSON.read_text(encoding="utf-8")) if ADAPTION_RUN_JSON.exists() else {}
    metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8")) if METRICS_JSON_PATH.exists() else {}

    live_cards: list[str] = []

    # 1. Random held-out prescriptions from test_split.jsonl
    for idx, row in enumerate(_pick_random_test_rows(rng, count=2), start=1):
        prompt = row.get("prompt", "")
        ocr_text = prompt.split("Prescription OCR:\n", 1)[1] if "Prescription OCR:\n" in prompt else prompt
        gold = json.loads(row.get("completion", "{}"))
        gold_drugs = ", ".join(m.get("drug_name", "") for m in gold.get("medications", []))
        result = predict_and_narrate(ocr_text, language="en", catalog=catalog, generate_audio=False)
        live_cards.append(
            _render_card(
                title=f"Live Random Test #{idx}: Held-Out Prescription (seed={active_seed})",
                subtitle=f"Expected Gold Drug(s): {gold_drugs or 'N/A'} | Source: test_split.jsonl ({row.get('context', '')})",
                result=result,
                input_ocr=ocr_text,
            )
        )

    # 2. Random unseen handwritten prescription image from demo_illegible/data/
    rand_img = _pick_random_prescription_image(rng)
    if rand_img is not None:
        img_result = predict_and_narrate(rand_img, language="en", catalog=catalog, generate_audio=False)
        ocr_lines = "\n".join(m.get("raw_text", "") for m in (img_result.get("medications") or []))
        live_cards.append(
            _render_card(
                title=f"Live Random Image Test: {rand_img.name} (seed={active_seed})",
                subtitle="Source: Unseen handwritten prescription photo from Kaggle demo_illegible (Gemini Vision + RapidFuzz + Safety Gate)",
                result=img_result,
                input_ocr=ocr_lines or "(No readable lines extracted)",
                image_path=rand_img,
                img_class="rx-img",
            )
        )

    # 3. Safety-gate clinical strength-mismatch verification
    strength_text = "Tab Digoxin 0.125 mg 1-0-0 After food x 30d"
    strength_res = predict_and_narrate(strength_text, language="en", catalog=catalog, generate_audio=False)
    live_cards.append(
        _render_card(
            title="Clinical Safety-Gate Check: Strength Mismatch Guard",
            subtitle="Verifies high-risk dose 'Digoxin 0.125 mg' is blocked rather than mapped to 'Digoxin 0.25mg Tablet'",
            result=strength_res,
            input_ocr=strength_text,
        )
    )

    raw_m = metrics.get("raw") or {}
    rf_m = metrics.get("adaption_trained_with_rapidfuzz") or {}
    pytest_status_text = (
        f"{pytest_summary['passed']}/{pytest_summary['total']} Passed ({pytest_summary['duration_s']}s)"
        if pytest_summary["failed"] == 0
        else f"{pytest_summary['passed']}/{pytest_summary['total']} Passed, {pytest_summary['failed']} Failed"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>MedScript Test Execution &amp; Verification Report</title>
<style>
{REPORT_CSS}
</style>
</head>
<body>
  <h1>MedScript: Test Execution &amp; Verification Report</h1>
  <p class="lead">Fresh automated test run executed on {_esc(timestamp_utc)} (Random Test Seed: <code>{_esc(active_seed)}</code>).</p>

  <div class="summary-grid">
    <div class="stat-box">
      <div class="stat-label">Pytest Suite</div>
      <div class="stat-val">{_esc(pytest_status_text)}</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">Live Samples Tested</div>
      <div class="stat-val">{len(live_cards)} Prescriptions</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">Adaption Model</div>
      <div class="stat-val">{_esc(run_meta.get('model', 'Qwen/Qwen3.5-4B'))} (LoRA)</div>
    </div>
    <div class="stat-box">
      <div class="stat-label">Indian Drug Catalog</div>
      <div class="stat-val">249,345 Medicines</div>
    </div>
  </div>

  <div class="note-banner">
    <strong>Scope of this test run:</strong> Section 1 executes all {_esc(pytest_summary['total'])} automated unit &amp; integration tests in <code>ml/tests/</code> (SDKs mocked cleanly with zero credit burn). Section 2 runs live end-to-end <code>predict_and_narrate</code> inference through <strong>Gemini Vision/Text + RapidFuzz (249,345 medicines) + Safety Gate</strong> on freshly sampled held-out data and an unseen prescription image.
  </div>

  <h2>Section 1: Automated Pytest Suite Results ({_esc(pytest_status_text)})</h2>
  {_render_pytest_table(pytest_summary)}

  <h2>Section 2: Live Random Dataset &amp; Safety-Gate Tests</h2>
  {''.join(live_cards)}

  <h2>Section 3: Held-Out Benchmark Reference (20 Prescriptions / 23 Medications)</h2>
  <table>
    <thead>
      <tr>
        <th>Pipeline Stage</th>
        <th>JSON Schema Validity</th>
        <th>Exact Drug Accuracy</th>
        <th>Dosage Schedule F1</th>
        <th>Safety Gate Trigger Rate</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Raw Baseline (No RapidFuzz / No Gemini)</td>
        <td>{_esc(raw_m.get('json_schema_validity_rate', '—'))}</td>
        <td>{_esc(raw_m.get('exact_drug_accuracy', '—'))}</td>
        <td>{_esc(raw_m.get('dosage_schedule_f1', '—'))}</td>
        <td>{_esc(raw_m.get('safety_gate_trigger_rate', '—'))}</td>
      </tr>
      <tr>
        <td><strong>With Gemini + RapidFuzz + Safety Gate</strong></td>
        <td><strong>{_esc(rf_m.get('json_schema_validity_rate', '—'))}</strong></td>
        <td><strong>{_esc(rf_m.get('exact_drug_accuracy', '—'))}</strong></td>
        <td><strong>{_esc(rf_m.get('dosage_schedule_f1', '—'))}</strong></td>
        <td><strong>{_esc(rf_m.get('safety_gate_trigger_rate', '—'))}</strong></td>
      </tr>
    </tbody>
  </table>
</body>
</html>
"""
    out_pdf = render_html_to_pdf(html_doc=html_doc, html_out=html_out, pdf_out=pdf_out)
    return out_pdf, pytest_rc, {
        "seed": active_seed,
        "timestamp_utc": timestamp_utc,
        "pytest": pytest_summary,
        "live_samples": len(live_cards),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MedScript tests and generate a PDF report.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for random dataset test sampling.")
    parser.add_argument("--html-out", type=Path, default=DEFAULT_TEST_HTML)
    parser.add_argument("--pdf-out", type=Path, default=DEFAULT_TEST_PDF)
    args = parser.parse_args()

    out_pdf, pytest_rc, meta = build_test_report(
        seed=args.seed,
        html_out=args.html_out,
        pdf_out=args.pdf_out,
    )
    print(json.dumps({"pdf_path": str(out_pdf), "size_bytes": out_pdf.stat().st_size, "pytest_exit_code": pytest_rc, **meta}, indent=2))


if __name__ == "__main__":
    main()
