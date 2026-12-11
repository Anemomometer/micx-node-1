"""Mocked tests for TrainedLoraPredictor and Gemini API hybrid integration."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from ml.config import CHECKPOINT_TGZ_PATH, FALLBACK_MEDICINES_CSV
from ml.evaluate import evaluate_test_split
from ml.gemini_hybrid import run_hybrid_extraction
from ml.infer import predict_and_narrate
from ml.lora_runtime import TrainedLoraPredictor, extract_checkpoint, read_checkpoint_metadata
from ml.postprocess import extract_strength, load_medicine_catalog, postprocess_prescription


def _make_mock_gemini_client(payload: dict) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(payload),
        parsed=None,
    )
    return client


def test_extract_strength_ignores_schedule_dashes() -> None:
    assert extract_strength("Tba. Baclon 1-0-1 Before food x 5d") == ""
    assert extract_strength("Tab Augmentin 625 Duo 1-0-1 x 5d") == "625mg"


def test_postprocess_combines_split_drug_name_and_strength_for_catalog_match() -> None:
    catalog = load_medicine_catalog(FALLBACK_MEDICINES_CSV)
    raw = {
        "medications": [
            {
                "raw_text": "Tab Dolo 650 1-0-1 After food x 3d",
                "drug_name": "Dolo",
                "strength": "650mg",
                "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                "food_instruction": "after_food",
                "duration_days": 3,
                "ocr_confidence": 0.94,
            }
        ]
    }
    plan = postprocess_prescription(raw, catalog=catalog)
    assert plan["needs_pharmacist_review"] is False
    assert plan["medications"][0]["drug_name"] == "Dolo 650 Tablet"
    assert plan["medications"][0]["fuzzy_match_score"] >= 0.85


def test_gemini_daily_quota_falls_back_to_flash_lite() -> None:
    calls: list[str] = []

    def side_effect(*, model: str, contents, config):
        calls.append(model)
        if model == "gemini-3.5-flash":
            raise RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        return SimpleNamespace(
            text=json.dumps({"extracted_ocr_text": "Tab Dolo 650 1-0-1", "medications": []}),
            parsed=None,
        )

    client = MagicMock()
    client.models.generate_content.side_effect = side_effect
    from ml.gemini_hybrid import extract_with_gemini

    out = extract_with_gemini("Tab Dolo 650 1-0-1", client=client, model="gemini-3.5-flash")
    assert calls == ["gemini-3.5-flash", "gemini-3.5-flash-lite"]
    assert out["extracted_ocr_text"] == "Tab Dolo 650 1-0-1"


def test_postprocess_refreshes_patient_script_after_typo_correction() -> None:
    catalog = load_medicine_catalog(FALLBACK_MEDICINES_CSV)
    raw = {
        "medications": [
            {
                "raw_text": "Tab Augmntin 625 Duo 1-0-1 After food x 5d",
                "drug_name": "Augmntin 625 Duo",
                "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                "food_instruction": "after_food",
                "duration_days": 5,
                "ocr_confidence": 0.92,
                "patient_script": {
                    "en": "Take Augmntin 625 Duo, 1 in the morning, 1 at night after food for 5 days.",
                    "hi": "Augmntin 625 Duo लें।",
                    "ta": "Augmntin 625 Duo எடுத்துக்கொள்ளுங்கள்.",
                },
            }
        ]
    }
    plan = postprocess_prescription(raw, catalog=catalog)
    med = plan["medications"][0]
    assert med["drug_name"] == "Augmentin 625 Duo Tablet"
    assert "Augmentin 625 Duo" in med["patient_script"]["en"]
    assert "Augmntin" not in med["patient_script"]["en"]


def test_extract_checkpoint_and_real_or_synthetic_lora_metadata(tmp_path: Path) -> None:
    # Verify gzip tar extraction path
    src_cfg = tmp_path / "adapter_config.json"
    src_cfg.write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-4B", "r": 16, "lora_alpha": 32}),
        encoding="utf-8",
    )
    tgz = tmp_path / "ckpt.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(src_cfg, arcname="adapter_config.json")

    out_dir = extract_checkpoint(tgz_path=tgz, extract_dir=tmp_path / "extracted")
    meta = read_checkpoint_metadata(extract_dir=out_dir, run_json=tmp_path / "missing.json")
    assert meta["model"] == "Qwen/Qwen3.5-4B"
    assert meta["adapter_config"]["r"] == 16

    # Also verify real downloaded zstd archive if present locally
    if CHECKPOINT_TGZ_PATH.exists():
        real_dir = extract_checkpoint()
        real_meta = read_checkpoint_metadata(real_dir)
        assert (real_dir / "adapter_config.json").exists()
        assert real_meta.get("model") == "Qwen/Qwen3.5-4B"


def test_gemini_vision_extracts_image_and_integrates_with_predict_and_narrate(tmp_path: Path) -> None:
    img = tmp_path / "rx.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")

    gemini_payload = {
        "extracted_ocr_text": "Tab Augmentin 625 Duo 1-0-1 After food x 5d",
        "medications": [
            {
                "raw_text": "Tab Augmentin 625 Duo 1-0-1 After food x 5d",
                "drug_name": "Augmentin 625 Duo",
                "generic_composition": "Amoxycillin (500mg) + Clavulanic Acid (125mg)",
                "strength": "625mg",
                "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                "food_instruction": "after_food",
                "duration_days": 5,
                "ocr_confidence": 0.94,
                "patient_script": {
                    "en": "Take Augmentin 625 Duo twice daily after food for 5 days.",
                    "hi": "ऑगमेंटिन 625 डुओ की एक गोली सुबह और रात खाने के बाद 5 दिनों तक लें।",
                    "ta": "ஆக்மென்டின் 625 டியோவை காலை, இரவு உணவுக்குப் பிறகு 5 நாட்கள் எடுத்துக்கொள்ளுங்கள்.",
                },
            }
        ],
    }
    mock_gemini = _make_mock_gemini_client(gemini_payload)
    mock_el = MagicMock()
    mock_el.text_to_speech.convert.return_value = iter([b"mp3-bytes"])

    res = predict_and_narrate(
        img,
        language="en",
        csv_path=FALLBACK_MEDICINES_CSV,
        gemini_client=mock_gemini,
        elevenlabs_client=mock_el,
        audio_cache_dir=tmp_path / "cache",
        mode="gemini",
    )

    assert set(res.keys()) == {
        "medications",
        "overall_confidence",
        "needs_pharmacist_review",
        "review_reasons",
        "adaption_model_id",
        "audio_files",
    }
    assert res["needs_pharmacist_review"] is False
    assert res["medications"][0]["drug_name"] == "Augmentin 625 Duo Tablet"
    assert res["audio_files"]["en"] is not None
    mock_gemini.models.generate_content.assert_called_once()


def test_hybrid_lora_plus_gemini_refinement_workflow() -> None:
    catalog = load_medicine_catalog(FALLBACK_MEDICINES_CSV)
    mock_lora = MagicMock(spec=TrainedLoraPredictor)
    mock_lora.is_ready.return_value = True
    mock_lora.predict.return_value = {
        "medications": [
            {
                "raw_text": "Tab Dolo 650 1-0-1 PC x 3d",
                "drug_name": "Dolo 650",
                "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                "food_instruction": "after_food",
                "duration_days": 3,
            }
        ]
    }
    mock_gemini = _make_mock_gemini_client(
        {
            "extracted_ocr_text": "Tab Dolo 650 1-0-1 PC x 3d",
            "medications": [
                {
                    "raw_text": "Tab Dolo 650 1-0-1 PC x 3d",
                    "drug_name": "Dolo 650 Tablet",
                    "generic_composition": "Paracetamol (650mg)",
                    "strength": "650mg",
                    "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                    "food_instruction": "after_food",
                    "duration_days": 3,
                    "ocr_confidence": 0.95,
                    "patient_script": {
                        "en": "Take Dolo 650 morning and night after food for 3 days.",
                        "hi": "डोलो 650 सुबह और रात खाने के बाद 3 दिन लें।",
                        "ta": "டோலோ 650 காலை மற்றும் இரவு உணவுக்குப் பிறகு 3 நாட்கள் எடுக்கவும்.",
                    },
                }
            ],
        }
    )

    raw_pred, backend = run_hybrid_extraction(
        "Tab Dolo 650 1-0-1 PC x 3d",
        catalog=catalog,
        lora_predictor=mock_lora,
        gemini_client=mock_gemini,
        mode="hybrid",
    )
    assert backend == "adaption_lora+gemini_refine"
    assert raw_pred is not None
    mock_lora.predict.assert_called_once()
    # Verify Gemini prompt included RapidFuzz catalog candidate hints and LoRA prediction
    sent_prompt = mock_gemini.models.generate_content.call_args.kwargs["contents"]
    assert "Dolo 650 Tablet" in sent_prompt
    assert "Fine-Tuned Adaption LoRA Prediction" in sent_prompt


def test_evaluate_hybrid_mode_writes_metrics(tmp_path: Path) -> None:
    test_file = tmp_path / "test_split.jsonl"
    row = {
        "prompt": "Prescription OCR:\nTab Dolo 650 1-0-1 After food x 3d",
        "completion": json.dumps(
            {
                "medications": [
                    {
                        "raw_text": "Tab Dolo 650 1-0-1 After food x 3d",
                        "drug_name": "Dolo 650 Tablet",
                        "generic_composition": "Paracetamol (650mg)",
                        "strength": "650mg",
                        "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                        "food_instruction": "after_food",
                        "duration_days": 3,
                        "patient_script": {"en": "Take Dolo.", "hi": "लें।", "ta": "எடு."},
                    }
                ]
            }
        ),
        "context": "source=indian_synthetic",
    }
    test_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    mock_gemini = _make_mock_gemini_client(
        {
            "extracted_ocr_text": "Tab Dolo 650 1-0-1 After food x 3d",
            "medications": [
                {
                    "raw_text": "Tab Dolo 650 1-0-1 After food x 3d",
                    "drug_name": "Dolo 650 Tablet",
                    "generic_composition": "Paracetamol (650mg)",
                    "strength": "650mg",
                    "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                    "food_instruction": "after_food",
                    "duration_days": 3,
                    "ocr_confidence": 0.96,
                    "patient_script": {"en": "Take Dolo 650.", "hi": "डोलो लें।", "ta": "டோலோ."},
                }
            ],
        }
    )

    metrics_out = tmp_path / "metrics.json"
    report = evaluate_test_split(
        test_path=test_file,
        metrics_output=metrics_out,
        csv_path=FALLBACK_MEDICINES_CSV,
        gemini_client=mock_gemini,
        mode="hybrid",
    )
    assert metrics_out.exists()
    assert "gemini_text" in report["comparison_mode"]
    assert report["adaption_trained_with_rapidfuzz"]["exact_drug_accuracy"] == 1.0
    assert report["adaption_trained_with_rapidfuzz"]["dosage_schedule_f1"] == 1.0


def test_postprocess_flags_strength_mismatch_for_pharmacist_review(tmp_path: Path) -> None:
    csv_file = tmp_path / "tiny_catalog.csv"
    csv_file.write_text(
        "name,Is_discontinued,short_composition1,short_composition2,pack_size_label\n"
        "Digoxin 0.25mg Tablet,FALSE,Digoxin (0.25mg),,strip of 10 tablets\n",
        encoding="utf-8",
    )
    catalog = load_medicine_catalog(csv_file)
    raw = {
        "medications": [
            {
                "raw_text": "Digoxin 0.125 mg 1 tab OD",
                "drug_name": "Digoxin 0.125 mg",
                "generic_composition": "Digoxin",
                "strength": "0.125mg",
                "schedule": {"morning": 1, "afternoon": 0, "night": 0},
                "food_instruction": "after_food",
                "duration_days": 30,
                "ocr_confidence": 0.95,
            }
        ]
    }
    plan = postprocess_prescription(raw, catalog=catalog)
    assert plan["needs_pharmacist_review"] is True
    assert any("strength mismatch" in reason.lower() for reason in plan["review_reasons"])
    assert plan["overall_confidence"] < 0.85
    assert plan["medications"][0]["drug_name"] == "Digoxin 0.125 mg"
    assert plan["medications"][0]["strength"] == "0.125mg"


def test_extract_checkpoint_reassembles_split_parts(tmp_path: Path) -> None:
    src_cfg = tmp_path / "adapter_config.json"
    src_cfg.write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-4B", "r": 16}),
        encoding="utf-8",
    )
    tgz = tmp_path / "artifacts" / "best-checkpoint.tgz"
    tgz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(src_cfg, arcname="adapter_config.json")

    raw_bytes = tgz.read_bytes()
    tgz.unlink()

    parts_dir = tgz.parent / "checkpoint_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    mid = len(raw_bytes) // 2
    (parts_dir / "best-checkpoint.tgz.part00").write_bytes(raw_bytes[:mid])
    (parts_dir / "best-checkpoint.tgz.part01").write_bytes(raw_bytes[mid:])

    out_dir = extract_checkpoint(tgz_path=tgz, extract_dir=tmp_path / "extracted")
    assert tgz.exists()
    assert (out_dir / "adapter_config.json").exists()


