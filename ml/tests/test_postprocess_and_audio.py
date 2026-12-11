"""Tests for RapidFuzz normalization, pharmacist safety gate, and mocked ElevenLabs audio."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ml.audio_elevenlabs import (
    PharmacistReviewRequiredError,
    generate_patient_audio,
    transcribe_pharmacist_note,
)
from ml.config import FALLBACK_MEDICINES_CSV
from ml.postprocess import load_medicine_catalog, postprocess_prescription


def test_rapidfuzz_normalizes_noisy_indian_drug_and_passes_clean_plan() -> None:
    catalog = load_medicine_catalog(FALLBACK_MEDICINES_CSV)
    raw = {
        "medications": [
            {
                "raw_text": "Tab Augmntin 625 Duo 1-0-1 After food x 5d",
                "drug_name": "Tab Augmntin 625 Duo",
                "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                "food_instruction": "After food",
                "duration_days": 5,
                "ocr_confidence": 0.93,
            }
        ]
    }
    plan = postprocess_prescription(raw, catalog=catalog, adaption_model_id="as_run_test")
    assert plan["needs_pharmacist_review"] is False
    assert plan["review_reasons"] == []
    med = plan["medications"][0]
    assert med["drug_name"] == "Augmentin 625 Duo Tablet"
    assert "Amoxycillin" in med["generic_composition"]
    assert med["fuzzy_match_score"] >= 0.82
    assert plan["overall_confidence"] >= 0.85


@pytest.mark.parametrize(
    "raw_med,expected_fragment",
    [
        (
            {
                "raw_text": "Tab Augmentin 625 Duo 1-0-1",
                "drug_name": "Augmentin 625 Duo",
                "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                "ocr_confidence": 0.72,
            },
            "OCR/extraction confidence",
        ),
        (
            {
                "raw_text": "Tab Xyzqwkj 999 1-0-1",
                "drug_name": "Xyzqwkj 999",
                "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                "ocr_confidence": 0.94,
            },
            "unmatched",
        ),
        (
            {
                "raw_text": "Tab Augmn Xyz 1-0-1",
                "drug_name": "Augmn Xyz",
                "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                "ocr_confidence": 0.94,
            },
            "fuzzy match score",
        ),
        (
            {
                "raw_text": "Tab Dolo 650",
                "drug_name": "Dolo 650",
                "schedule": None,
                "ocr_confidence": 0.94,
            },
            "dosage schedule is missing",
        ),
    ],
)
def test_safety_gate_flags_low_confidence_unmatched_and_missing_schedule(
    raw_med: dict,
    expected_fragment: str,
) -> None:
    catalog = load_medicine_catalog(FALLBACK_MEDICINES_CSV)
    plan = postprocess_prescription({"medications": [raw_med]}, catalog=catalog)
    assert plan["needs_pharmacist_review"] is True
    assert any(expected_fragment in reason for reason in plan["review_reasons"])


def test_elevenlabs_audio_blocked_until_pharmacist_approved_and_cached(tmp_path: Path) -> None:
    catalog = load_medicine_catalog(FALLBACK_MEDICINES_CSV)
    flagged_plan = postprocess_prescription(
        {
            "medications": [
                {
                    "raw_text": "Tab Dolo 650",
                    "drug_name": "Dolo 650",
                    "schedule": None,
                    "ocr_confidence": 0.95,
                }
            ]
        },
        catalog=catalog,
    )
    mock_client = MagicMock()
    mock_client.text_to_speech.convert.return_value = iter([b"ID3", b"fake-mp3-data"])

    with pytest.raises(PharmacistReviewRequiredError):
        generate_patient_audio(
            flagged_plan,
            language="en",
            pharmacist_approved=False,
            cache_dir=tmp_path,
            client=mock_client,
        )
    mock_client.text_to_speech.convert.assert_not_called()

    # Approving unlocks generation, uses eleven_v4, and caches deterministically
    path1 = generate_patient_audio(
        flagged_plan,
        language="hi",
        pharmacist_approved=True,
        cache_dir=tmp_path,
        client=mock_client,
    )
    assert Path(path1).exists()
    assert mock_client.text_to_speech.convert.call_count == 1
    tts_kwargs = mock_client.text_to_speech.convert.call_args.kwargs
    assert tts_kwargs["model_id"] == "eleven_v4"
    assert tts_kwargs["output_format"] == "mp3_44100_128"
    assert tts_kwargs["language_code"] == "hi"

    # Repeat click hits cache without another ElevenLabs call
    path2 = generate_patient_audio(
        flagged_plan,
        language="hi",
        pharmacist_approved=True,
        cache_dir=tmp_path,
        client=mock_client,
    )
    assert path2 == path1
    assert mock_client.text_to_speech.convert.call_count == 1


def test_elevenlabs_demo_fast_uses_flash_v2_5_and_stt_note(tmp_path: Path) -> None:
    clean_plan = {
        "needs_pharmacist_review": False,
        "medications": [
            {
                "drug_name": "Dolo 650 Tablet",
                "schedule": {"morning": 1, "afternoon": 0, "night": 1},
                "food_instruction": "after_food",
                "duration_days": 3,
                "patient_script": {"en": "Take one tablet.", "hi": "एक गोली लें।", "ta": "ஒரு மாத்திரை."},
            }
        ],
    }
    mock_client = MagicMock()
    mock_client.text_to_speech.convert.return_value = iter([b"mp3"])
    mock_client.speech_to_text.convert.return_value = SimpleNamespace(
        text="Override: give Dolo 650 one tablet twice daily after food."
    )

    out = generate_patient_audio(
        clean_plan,
        language="ta",
        demo_fast=True,
        cache_dir=tmp_path,
        client=mock_client,
    )
    assert Path(out).exists()
    kwargs = mock_client.text_to_speech.convert.call_args.kwargs
    assert kwargs["model_id"] == "eleven_flash_v2_5"
    assert kwargs["voice_settings"].speed == 0.85

    note_wav = tmp_path / "note.wav"
    note_wav.write_bytes(b"RIFF")
    transcript = transcribe_pharmacist_note(note_wav, client=mock_client)
    assert "Dolo 650" in transcript
    assert mock_client.speech_to_text.convert.call_args.kwargs["model_id"] == "scribe_v2_medical"
