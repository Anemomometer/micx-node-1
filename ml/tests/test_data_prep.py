"""Tests for fallback medicine CSV, dataset download fallbacks, and SFT preparation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

from ml.config import FALLBACK_MEDICINES_CSV
from ml.download_data import download_kaggle_dataset
from ml.prepare_adaption_data import _parse_hf_ground_truth, prepare_datasets


def test_parse_hf_ground_truth_single_line_donut_format() -> None:
    sample = (
        "<s_ocr> doctor_name: Dr. C. Rossi clinic_name: City Health Clinic "
        "patient_name: Aisha Khan date: 2024-12-16 "
        "medications: - Prednisone 25 mg - After meals - Metformin 500 mg - Twice daily "
        "signature: Dr. C. Rossi </s>"
    )
    meds = _parse_hf_ground_truth(sample)
    assert meds == ["Prednisone 25 mg - After meals", "Metformin 500 mg - Twice daily"]


def test_fallback_csv_has_300_drugs_and_valid_schema() -> None:
    assert FALLBACK_MEDICINES_CSV.exists()
    with FALLBACK_MEDICINES_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 300
    required_cols = {
        "id",
        "name",
        "price(₹)",
        "Is_discontinued",
        "manufacturer_name",
        "type",
        "pack_size_label",
        "short_composition1",
        "short_composition2",
    }
    assert required_cols.issubset(rows[0].keys())


def test_kaggle_download_graceful_fallback_without_creds(tmp_path: Path) -> None:
    target = tmp_path / "indian_medicines"
    with patch("kagglehub.dataset_download", side_effect=RuntimeError("401 Unauthorized")):
        result = download_kaggle_dataset(
            "shudhanshusingh/az-medicine-dataset-of-india",
            target,
            "reference",
        )
    assert result["status"] == "fallback"
    assert "401 Unauthorized" in result["error"]


def test_prepare_datasets_stratified_split_and_excludes_demo_illegible(tmp_path: Path) -> None:
    sft_path = tmp_path / "medscript_sft.jsonl"
    test_path = tmp_path / "test_split.jsonl"

    # Put sentinel file in demo_illegible to verify it is never ingested into SFT/test
    demo_dir = tmp_path / "demo_illegible"
    demo_dir.mkdir(parents=True, exist_ok=True)
    (demo_dir / "sentinel.txt").write_text("ILLEGIBLE_SENTINEL_DRUG_XYZ", encoding="utf-8")

    summary = prepare_datasets(
        sft_output=sft_path,
        test_output=test_path,
        csv_path=FALLBACK_MEDICINES_CSV,
        synthetic_count=200,
        seed=42,
    )

    assert summary["train_rows"] > 0
    assert summary["test_rows"] > 0
    total = summary["train_rows"] + summary["test_rows"]
    assert 0.08 <= summary["test_rows"] / total <= 0.13

    train_lines = [json.loads(ln) for ln in sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    test_lines = [json.loads(ln) for ln in test_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    for row in train_lines + test_lines:
        assert set(row.keys()) == {"prompt", "completion", "context"}
        assert "ILLEGIBLE_SENTINEL_DRUG_XYZ" not in row["prompt"]
        comp = json.loads(row["completion"])
        assert isinstance(comp["medications"], list) and len(comp["medications"]) >= 1
        med = comp["medications"][0]
        assert {"en", "hi", "ta"} == set(med["patient_script"].keys())
        assert {"morning", "afternoon", "night"} == set(med["schedule"].keys())

    train_prompts = {r["prompt"] for r in train_lines}
    test_prompts = {r["prompt"] for r in test_lines}
    assert train_prompts.isdisjoint(test_prompts)
