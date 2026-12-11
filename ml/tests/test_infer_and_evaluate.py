"""Tests for unified predict_and_narrate inference and evaluate_test_split metrics."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from ml.config import FALLBACK_MEDICINES_CSV
from ml.evaluate import evaluate_test_split
from ml.infer import predict_and_narrate
from ml.prepare_adaption_data import prepare_datasets


def test_predict_and_narrate_returns_strict_schema_and_gates_flagged_audio(tmp_path: Path) -> None:
    mock_el = MagicMock()
    mock_el.text_to_speech.convert.return_value = iter([b"ID3audio"])

    # Clean prescription generates MP3 and matches strict schema
    clean_res = predict_and_narrate(
        "Tab Augmentin 625 Duo 1-0-1 After food x 5d",
        language="en",
        csv_path=FALLBACK_MEDICINES_CSV,
        elevenlabs_client=mock_el,
        audio_cache_dir=tmp_path / "cache",
    )
    expected_top_keys = {
        "medications",
        "overall_confidence",
        "needs_pharmacist_review",
        "review_reasons",
        "adaption_model_id",
        "audio_files",
    }
    assert set(clean_res.keys()) == expected_top_keys
    assert clean_res["needs_pharmacist_review"] is False
    assert clean_res["audio_files"]["en"] is not None
    assert Path(clean_res["audio_files"]["en"]).exists()

    # Flagged prescription (missing schedule) returns null audio and skips ElevenLabs
    mock_el.reset_mock()
    flagged_res = predict_and_narrate(
        "Tab Dolo 650",
        language="en",
        pharmacist_approved=False,
        csv_path=FALLBACK_MEDICINES_CSV,
        elevenlabs_client=mock_el,
        audio_cache_dir=tmp_path / "cache",
    )
    assert flagged_res["needs_pharmacist_review"] is True
    assert flagged_res["audio_files"] == {"en": None}
    mock_el.text_to_speech.convert.assert_not_called()


def test_evaluate_test_split_writes_metrics_json(tmp_path: Path) -> None:
    sft = tmp_path / "sft.jsonl"
    test_split = tmp_path / "test_split.jsonl"
    metrics_out = tmp_path / "metrics.json"

    prepare_datasets(
        sft_output=sft,
        test_output=test_split,
        csv_path=FALLBACK_MEDICINES_CSV,
        synthetic_count=100,
        seed=42,
    )

    report = evaluate_test_split(
        test_path=test_split,
        metrics_output=metrics_out,
        csv_path=FALLBACK_MEDICINES_CSV,
    )
    assert metrics_out.exists()
    saved = json.loads(metrics_out.read_text(encoding="utf-8"))
    assert "raw" in saved and "adaption_trained_with_rapidfuzz" in saved
    assert report["adaption_trained_with_rapidfuzz"]["json_schema_validity_rate"] == 1.0
    assert report["adaption_trained_with_rapidfuzz"]["exact_drug_accuracy"] >= report["raw"]["exact_drug_accuracy"]
    assert 0.0 <= report["adaption_trained_with_rapidfuzz"]["dosage_schedule_f1"] <= 1.0

