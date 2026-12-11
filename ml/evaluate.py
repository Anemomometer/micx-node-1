"""Evaluate raw vs. Adaption-trained + RapidFuzz outputs on held-out test_split.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ml.config import (
    ADAPTION_RUN_JSON,
    FALLBACK_MEDICINES_CSV,
    INDIAN_MEDICINES_CSV,
    METRICS_JSON_PATH,
    TEST_SPLIT_JSONL_PATH,
    ensure_dirs,
)
from ml.gemini_hybrid import run_hybrid_extraction
from ml.infer import (
    call_adaption_model,
    extract_json_from_model_text,
    parse_prescription_text_baseline,
)
from ml.lora_runtime import TrainedLoraPredictor
from ml.postprocess import MedicineCatalog, load_medicine_catalog, postprocess_prescription


def is_valid_prediction_schema(payload: Any) -> bool:
    """Return True if payload matches the strict MedScript medications schema."""
    if not isinstance(payload, dict):
        return False
    meds = payload.get("medications")
    if not isinstance(meds, list) or not meds:
        return False
    for med in meds:
        if not isinstance(med, dict):
            return False
        if not isinstance(med.get("drug_name"), str) or not med["drug_name"].strip():
            return False
        sched = med.get("schedule")
        if not isinstance(sched, dict):
            return False
        if not {"morning", "afternoon", "night"}.issubset(sched.keys()):
            return False
        for slot in ("morning", "afternoon", "night"):
            val = sched.get(slot)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False
        scripts = med.get("patient_script")
        if not isinstance(scripts, dict):
            return False
        if not all(isinstance(scripts.get(lang), str) and scripts[lang].strip() for lang in ("en", "hi", "ta")):
            return False
    return True


def _extract_ocr_from_prompt(prompt: str) -> str:
    marker = "Prescription OCR:\n"
    if marker in prompt:
        return prompt.split(marker, 1)[1].strip()
    return prompt.strip()


def _normalize_name_key(name: str) -> str:
    return " ".join((name or "").lower().split())


def compute_metrics(
    gold_records: list[dict[str, Any]],
    pred_records: list[dict[str, Any] | None],
) -> dict[str, Any]:
    """Compute JSON schema validity rate, exact drug accuracy, and dosage schedule F1."""
    total_rows = len(gold_records)
    if total_rows == 0:
        raise ValueError("Cannot evaluate on an empty test split.")

    valid_schema_count = 0
    total_gold_meds = 0
    exact_drug_hits = 0

    # Slot-level F1 over (med_idx, slot, value) across morning/afternoon/night
    tp = 0
    fp = 0
    fn = 0
    exact_schedule_hits = 0

    fuzzy_scores: list[float] = []
    gated_count = 0

    for gold, pred in zip(gold_records, pred_records):
        gold_meds = gold.get("medications") or []
        total_gold_meds += len(gold_meds)

        if pred is not None and is_valid_prediction_schema(pred):
            valid_schema_count += 1

        if pred is not None and pred.get("needs_pharmacist_review"):
            gated_count += 1

        pred_meds = (pred or {}).get("medications") or []

        for idx, g_med in enumerate(gold_meds):
            g_name = _normalize_name_key(str(g_med.get("drug_name", "")))
            g_sched = g_med.get("schedule") or {}

            p_med = pred_meds[idx] if idx < len(pred_meds) and isinstance(pred_meds[idx], dict) else None
            if p_med is None:
                fn += 3
                continue

            p_name = _normalize_name_key(str(p_med.get("drug_name", "")))
            if p_name == g_name and g_name:
                exact_drug_hits += 1

            if isinstance(p_med.get("fuzzy_match_score"), (int, float)):
                fuzzy_scores.append(float(p_med["fuzzy_match_score"]))

            p_sched = p_med.get("schedule")
            if not isinstance(p_sched, dict):
                fn += 3
                continue

            slots_match = True
            for slot in ("morning", "afternoon", "night"):
                g_val = float(g_sched.get(slot, 0))
                p_raw = p_sched.get(slot)
                if isinstance(p_raw, bool) or not isinstance(p_raw, (int, float)):
                    fn += 1
                    slots_match = False
                else:
                    p_val = float(p_raw)
                    if p_val == g_val:
                        tp += 1
                    else:
                        fp += 1
                        fn += 1
                        slots_match = False
            if slots_match:
                exact_schedule_hits += 1

        # Extra predicted medications count as false positives on schedule slots
        if len(pred_meds) > len(gold_meds):
            fp += 3 * (len(pred_meds) - len(gold_meds))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "rows_evaluated": total_rows,
        "medications_evaluated": total_gold_meds,
        "json_schema_validity_rate": round(valid_schema_count / total_rows, 4),
        "exact_drug_accuracy": round(exact_drug_hits / max(1, total_gold_meds), 4),
        "dosage_schedule_f1": round(f1, 4),
        "dosage_schedule_precision": round(precision, 4),
        "dosage_schedule_recall": round(recall, 4),
        "exact_schedule_accuracy": round(exact_schedule_hits / max(1, total_gold_meds), 4),
        "mean_fuzzy_match_score": round(sum(fuzzy_scores) / len(fuzzy_scores), 4) if fuzzy_scores else None,
        "safety_gate_trigger_rate": round(gated_count / total_rows, 4),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _parse_prediction_row(row: dict[str, Any]) -> dict[str, Any] | None:
    if "medications" in row:
        return row
    text = row.get("prediction") or row.get("completion") or ""
    if isinstance(text, dict):
        return text
    if isinstance(text, str) and text.strip():
        try:
            return extract_json_from_model_text(text)
        except Exception:  # noqa: BLE001
            return None
    return None


def evaluate_test_split(
    test_path: Path = TEST_SPLIT_JSONL_PATH,
    metrics_output: Path = METRICS_JSON_PATH,
    csv_path: Path | None = None,
    raw_preds_path: Path | None = None,
    trained_preds_path: Path | None = None,
    adaption_model: str | None = None,
    adaption_client: Any | None = None,
    gemini_client: Any | None = None,
    gemini_model: str | None = None,
    lora_predictor: TrainedLoraPredictor | None = None,
    mode: str = "baseline",
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Evaluate raw vs. Adaption-trained / Gemini hybrid + RapidFuzz predictions and write metrics.json."""
    ensure_dirs()
    if not test_path.exists():
        raise FileNotFoundError(
            f"Held-out test split not found at {test_path}. Run ml/prepare_adaption_data.py first."
        )

    rows = _load_jsonl(test_path)
    if max_rows is not None and max_rows > 0:
        rows = rows[:max_rows]

    gold_records = [json.loads(r["completion"]) for r in rows]
    catalog: MedicineCatalog = load_medicine_catalog(
        csv_path or (INDIAN_MEDICINES_CSV if INDIAN_MEDICINES_CSV.exists() else FALLBACK_MEDICINES_CSV)
    )

    # 1. Raw outputs (before RapidFuzz normalization)
    raw_preds: list[dict[str, Any] | None] = []
    if raw_preds_path is not None:
        raw_loaded = _load_jsonl(raw_preds_path)[: len(rows)]
        raw_preds = [_parse_prediction_row(r) for r in raw_loaded]
    else:
        for row in rows:
            ocr_text = _extract_ocr_from_prompt(row["prompt"])
            raw_preds.append(parse_prescription_text_baseline(ocr_text))

    # 2. Adaption-trained / Gemini hybrid (or baseline) outputs + RapidFuzz normalization
    trained_raw_outputs: list[dict[str, Any] | None] = []
    comparison_mode = "offline_baseline_vs_rapidfuzz"

    if trained_preds_path is not None:
        comparison_mode = "raw_vs_trained_predictions_plus_rapidfuzz"
        loaded = _load_jsonl(trained_preds_path)[: len(rows)]
        trained_raw_outputs = [_parse_prediction_row(r) for r in loaded]
    elif adaption_model is not None:
        comparison_mode = "raw_vs_adaption_api_plus_rapidfuzz"
        for row in rows:
            ocr_text = _extract_ocr_from_prompt(row["prompt"])
            try:
                trained_raw_outputs.append(
                    call_adaption_model(ocr_text, model=adaption_model, client=adaption_client)
                )
            except Exception:  # noqa: BLE001
                trained_raw_outputs.append(None)
    elif mode != "baseline":
        backends_seen: set[str] = set()
        for row in rows:
            ocr_text = _extract_ocr_from_prompt(row["prompt"])
            try:
                pred, backend = run_hybrid_extraction(
                    ocr_text,
                    catalog=catalog,
                    lora_predictor=lora_predictor,
                    gemini_client=gemini_client,
                    gemini_model=gemini_model,
                    mode=mode,
                )
                backends_seen.add(backend)
                trained_raw_outputs.append(
                    pred if pred is not None else parse_prescription_text_baseline(ocr_text)
                )
            except Exception:  # noqa: BLE001
                trained_raw_outputs.append(None)
        if backends_seen:
            comparison_mode = f"raw_vs_{'+'.join(sorted(backends_seen))}+rapidfuzz"
    else:
        trained_raw_outputs = raw_preds

    postprocessed_trained: list[dict[str, Any] | None] = [
        postprocess_prescription(pred, catalog=catalog) if pred is not None else None
        for pred in trained_raw_outputs
    ]

    raw_metrics = compute_metrics(gold_records, raw_preds)
    trained_metrics = compute_metrics(gold_records, postprocessed_trained)

    adaption_run_meta = None
    if ADAPTION_RUN_JSON.exists():
        try:
            adaption_run_meta = json.loads(ADAPTION_RUN_JSON.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            adaption_run_meta = None

    report = {
        "test_split_path": str(test_path),
        "catalog_csv": str(catalog.source_csv),
        "comparison_mode": comparison_mode,
        "adaption_run": adaption_run_meta,
        "raw": raw_metrics,
        "adaption_trained_with_rapidfuzz": trained_metrics,
        "deltas": {
            "json_schema_validity_rate": round(
                trained_metrics["json_schema_validity_rate"] - raw_metrics["json_schema_validity_rate"], 4
            ),
            "exact_drug_accuracy": round(
                trained_metrics["exact_drug_accuracy"] - raw_metrics["exact_drug_accuracy"], 4
            ),
            "dosage_schedule_f1": round(
                trained_metrics["dosage_schedule_f1"] - raw_metrics["dosage_schedule_f1"], 4
            ),
        },
    }

    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MedScript on held-out test_split.jsonl.")
    parser.add_argument("--test-path", type=Path, default=TEST_SPLIT_JSONL_PATH)
    parser.add_argument("--metrics-output", type=Path, default=METRICS_JSON_PATH)
    parser.add_argument("--csv-path", type=Path, default=None)
    parser.add_argument("--raw-preds", type=Path, default=None, help="Optional raw predictions JSONL.")
    parser.add_argument("--trained-preds", type=Path, default=None, help="Optional Adaption predictions JSONL.")
    parser.add_argument("--adaption-model", type=str, default=None, help="Optional live Adaption model ID.")
    parser.add_argument(
        "--mode",
        default="baseline",
        choices=("auto", "hybrid", "gemini", "lora", "baseline"),
        help="Inference backend to compare against raw baseline.",
    )
    parser.add_argument("--gemini-model", type=str, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    report = evaluate_test_split(
        test_path=args.test_path,
        metrics_output=args.metrics_output,
        csv_path=args.csv_path,
        raw_preds_path=args.raw_preds,
        trained_preds_path=args.trained_preds,
        adaption_model=args.adaption_model,
        gemini_model=args.gemini_model,
        mode=args.mode,
        max_rows=args.max_rows,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

