"""Unified MedScript inference + RapidFuzz safety gate + ElevenLabs patient narration."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any, Callable

from ml.audio_elevenlabs import generate_patient_audio
from ml.config import (
    ADAPTION_RUN_JSON,
    AUDIO_CACHE_DIR,
    FALLBACK_MEDICINES_CSV,
    INDIAN_MEDICINES_CSV,
    get_adaption_api_key,
)
from ml.gemini_hybrid import run_hybrid_extraction
from ml.lora_runtime import TrainedLoraPredictor
from ml.postprocess import (
    MedicineCatalog,
    _parse_schedule,
    build_patient_script,
    extract_strength,
    load_medicine_catalog,
    normalize_food_instruction,
    postprocess_prescription,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

_SCHEDULE_TOKEN_RE = re.compile(
    r"\b(\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?|"
    r"every\s*8\s*hours?|every\s*12\s*hours?|twice\s*daily|once\s*daily|"
    r"at\s*bedtime|as\s*directed|as\s*needed|when\s*needed|OD|BD|BID|TDS|TID|HS|QDS|SOS)\b",
    re.IGNORECASE,
)
_FOOD_TOKEN_RE = re.compile(
    r"\b(after\s+food|before\s+food|with\s+food|after\s+meals?|before\s+meals?|empty\s+stomach|AC|PC)\b",
    re.IGNORECASE,
)
_DURATION_TOKEN_RE = re.compile(
    r"(?:\bx\s*|\bfor\s+)(\d+)\s*(?:d|days?)\b",
    re.IGNORECASE,
)
_FORM_PREFIX_RE = re.compile(
    r"^(?:rx[:\s]*|tab\.?|tqb\.?|tba\.?|tob\.?|tablet|cap\.?|cop\.?|cpa\.?|capsule|syp\.?|syurp|syrup|"
    r"inj\.?|injection|oint\.?|ointment|cream|gel|drops?|inh\.?|mdi|tb|e/d)\s+",
    re.IGNORECASE,
)


def load_adaption_model_id(run_json_path: Path = ADAPTION_RUN_JSON) -> str:
    """Read trained Adaption run/model identifier from adaption_run.json if present."""
    if run_json_path.exists():
        try:
            data = json.loads(run_json_path.read_text(encoding="utf-8"))
            return str(data.get("run_id") or data.get("model") or "local-baseline")
        except (json.JSONDecodeError, OSError):
            pass
    return "local-baseline"


def _is_image_input(image_or_text: str | Path | bytes) -> bool:
    if isinstance(image_or_text, bytes):
        return True
    if isinstance(image_or_text, Path):
        return True
    if isinstance(image_or_text, str):
        stripped = image_or_text.strip()
        if "\n" not in stripped and len(stripped) < 300:
            p = Path(stripped)
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                return True
    return False


def _encode_image_data_url(image_input: str | Path | bytes) -> str:
    if isinstance(image_input, bytes):
        b64 = base64.b64encode(image_input).decode("ascii")
        return f"data:image/png;base64,{b64}"
    path = Path(image_input)
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _infer_schedule_dict(token: str | None) -> dict[str, int | float] | None:
    if not token:
        return None
    parsed = _parse_schedule(token)
    if parsed is not None:
        return parsed
    lower = token.strip().lower()
    if "every 8" in lower or "thrice" in lower:
        return {"morning": 1, "afternoon": 1, "night": 1}
    if "every 12" in lower or "twice" in lower:
        return {"morning": 1, "afternoon": 0, "night": 1}
    if "once" in lower:
        return {"morning": 1, "afternoon": 0, "night": 0}
    if "bedtime" in lower:
        return {"morning": 0, "afternoon": 0, "night": 1}
    if "as directed" in lower or "as needed" in lower or "when needed" in lower or "sos" in lower:
        return {"morning": 0, "afternoon": 0, "night": 0}
    return None


def parse_prescription_text_baseline(ocr_text: str) -> dict[str, Any]:
    """Deterministic rule-based parser baseline for noisy Indian prescription OCR text."""
    lines = [ln.strip(" \t-*•") for ln in ocr_text.splitlines() if ln.strip()]
    medications: list[dict[str, Any]] = []

    for line in lines:
        # Skip non-medication header lines if obvious
        if re.match(r"^(?:dr\.?|patient|date|age|sex|diagnosis|rx)\s*:?$", line, re.IGNORECASE):
            continue

        sched_match = _SCHEDULE_TOKEN_RE.search(line)
        food_match = _FOOD_TOKEN_RE.search(line)
        dur_match = _DURATION_TOKEN_RE.search(line)

        # Strip schedule/food/duration and standalone HF "take " connector to isolate candidate drug
        drug_span = line
        for match in (sched_match, food_match, dur_match):
            if match:
                drug_span = drug_span.replace(match.group(0), " ")
        drug_span = re.sub(r"\btake\b", " ", drug_span, flags=re.IGNORECASE)
        drug_span = re.sub(r"\s*-\s*$", "", drug_span)
        drug_span = re.sub(r"\s+", " ", drug_span).strip(" ,;-")
        while True:
            trimmed = _FORM_PREFIX_RE.sub("", drug_span).strip()
            if trimmed == drug_span:
                break
            drug_span = trimmed

        # Estimate heuristic OCR confidence based on readability / noise signals
        alnum_ratio = sum(c.isalnum() or c.isspace() for c in line) / max(1, len(line))
        has_illegible_marker = any(tok in line.lower() for tok in ("???", "[illegible]", "unclear"))
        est_ocr_conf = 0.45 if has_illegible_marker else round(min(0.95, 0.78 + 0.17 * alnum_ratio), 4)
        if sched_match is None:
            est_ocr_conf = min(est_ocr_conf, 0.72)

        schedule_dict = _infer_schedule_dict(sched_match.group(1) if sched_match else None)
        food_norm = normalize_food_instruction(food_match.group(1) if food_match else None)
        dur_days = int(dur_match.group(1)) if dur_match else None
        candidate_drug = drug_span or line

        medications.append(
            {
                "raw_text": line,
                "drug_name": candidate_drug,
                "strength": extract_strength(candidate_drug),
                "schedule": schedule_dict,
                "food_instruction": food_norm,
                "duration_days": dur_days,
                "patient_script": build_patient_script(
                    candidate_drug, schedule_dict, food_norm, dur_days
                ),
                "ocr_confidence": est_ocr_conf,
            }
        )

    return {"medications": medications}


def extract_json_from_model_text(text: str) -> dict[str, Any]:
    """Parse JSON from model response text, stripping markdown code fences if present."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Model output JSON root must be an object.")
    return parsed


def call_adaption_model(
    image_or_text: str | Path | bytes,
    *,
    model: str,
    client: Any | None = None,
) -> dict[str, Any]:
    """Run structured JSON extraction via Adaption's OpenAI-compatible chat completions API."""
    if client is None:
        api_key = get_adaption_api_key()
        if not api_key:
            raise ValueError("ADAPTION_API_KEY is required to call Adaption inference API.")
        from adaption import Adaption

        client = Adaption(api_key=api_key)

    system_prompt = (
        "You are MedScript, a clinical prescription parsing assistant. "
        "Return strict JSON with key 'medications': a list of objects containing "
        "raw_text, drug_name, generic_composition, strength, schedule "
        "({morning, afternoon, night}), food_instruction (after_food|before_food|with_food|anytime), "
        "duration_days, ocr_confidence (0-1), and patient_script ({en, hi, ta})."
    )

    if _is_image_input(image_or_text):
        data_url = _encode_image_data_url(image_or_text)
        user_content: Any = [
            {"type": "text", "text": "Extract all medications from this prescription image into strict JSON."},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
    else:
        user_content = f"Prescription OCR:\n{image_or_text}"

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    content = response.choices[0].message.content or "{}"
    return extract_json_from_model_text(content)


def predict_and_narrate(
    image_or_text: str | Path | bytes,
    language: str = "en",
    pharmacist_approved: bool = False,
    *,
    ocr_confidence: float | None = None,
    catalog: MedicineCatalog | None = None,
    csv_path: Path | str | None = None,
    adaption_client: Any | None = None,
    adaption_model: str | None = None,
    gemini_client: Any | None = None,
    gemini_model: str | None = None,
    lora_predictor: TrainedLoraPredictor | None = None,
    mode: str = "auto",
    elevenlabs_client: Any | None = None,
    voice_id: str | None = None,
    demo_fast: bool = False,
    generate_audio: bool = True,
    audio_cache_dir: Path = AUDIO_CACHE_DIR,
    ocr_fn: Callable[[str | Path | bytes], str] | None = None,
) -> dict[str, Any]:
    """Run full MedScript prediction (Adaption LoRA + Gemini + RapidFuzz + safety gate + audio).

    Returns strict JSON matching the MedScript contract, with `audio_files[language]`
    populated when safe/approved or `None` when gated for pharmacist review.
    """
    active_catalog = catalog or load_medicine_catalog(
        csv_path or (INDIAN_MEDICINES_CSV if INDIAN_MEDICINES_CSV.exists() else FALLBACK_MEDICINES_CSV)
    )
    model_id = adaption_model or load_adaption_model_id()

    raw_prediction: dict[str, Any] | None = None
    if adaption_client is not None and adaption_model:
        raw_prediction = call_adaption_model(image_or_text, model=adaption_model, client=adaption_client)
    elif ocr_fn is not None and _is_image_input(image_or_text):
        ocr_text = ocr_fn(image_or_text)
        raw_prediction, _ = run_hybrid_extraction(
            ocr_text,
            catalog=active_catalog,
            lora_predictor=lora_predictor,
            gemini_client=gemini_client,
            gemini_model=gemini_model,
            mode=mode,
        )
        if raw_prediction is None:
            raw_prediction = parse_prescription_text_baseline(ocr_text)
    else:
        raw_prediction, _ = run_hybrid_extraction(
            image_or_text,
            catalog=active_catalog,
            lora_predictor=lora_predictor,
            gemini_client=gemini_client,
            gemini_model=gemini_model,
            mode=mode,
        )

    if raw_prediction is None:
        if _is_image_input(image_or_text):
            if adaption_client is not None or (get_adaption_api_key() and adaption_model):
                raw_prediction = call_adaption_model(
                    image_or_text,
                    model=adaption_model or "Qwen/Qwen3.5-4B",
                    client=adaption_client,
                )
            else:
                raw_prediction = {
                    "medications": [],
                    "ocr_confidence": 0.0,
                }
        else:
            raw_prediction = parse_prescription_text_baseline(str(image_or_text))

    plan = postprocess_prescription(
        raw_prediction,
        catalog=active_catalog,
        ocr_confidence=ocr_confidence,
        adaption_model_id=model_id,
    )

    if _is_image_input(image_or_text) and not plan["medications"]:
        plan["needs_pharmacist_review"] = True
        msg = "Image OCR backend unavailable or prescription illegible; manual transcription required."
        if msg not in plan["review_reasons"]:
            plan["review_reasons"].append(msg)

    lang = language.lower().strip()
    if not generate_audio:
        plan["audio_files"] = {lang: None}
        return plan

    if plan["needs_pharmacist_review"] and not pharmacist_approved:
        plan["audio_files"] = {lang: None}
        return plan

    mp3_path = generate_patient_audio(
        plan,
        language=lang,
        voice_id=voice_id,
        pharmacist_approved=pharmacist_approved,
        demo_fast=demo_fast,
        cache_dir=audio_cache_dir,
        client=elevenlabs_client,
    )
    plan["audio_files"] = {lang: mp3_path}
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MedScript end-to-end inference and audio generation.")
    parser.add_argument("input", type=str, help="Prescription OCR text or path to prescription image.")
    parser.add_argument("--language", default="en", choices=("en", "hi", "ta"))
    parser.add_argument("--mode", default="auto", choices=("auto", "hybrid", "gemini", "lora", "baseline"))
    parser.add_argument("--gemini-model", default=None, help="Override Gemini model ID (default gemini-3.5-flash).")
    parser.add_argument("--pharmacist-approved", action="store_true")
    parser.add_argument("--demo-fast", action="store_true", help="Use eleven_flash_v2_5 for low-latency demo.")
    parser.add_argument("--no-audio", action="store_true", help="Skip ElevenLabs TTS generation.")
    args = parser.parse_args()

    input_val: str | Path = Path(args.input) if Path(args.input).exists() else args.input
    result = predict_and_narrate(
        input_val,
        language=args.language,
        pharmacist_approved=args.pharmacist_approved,
        gemini_model=args.gemini_model,
        mode=args.mode,
        demo_fast=args.demo_fast,
        generate_audio=not args.no_audio,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

