"""Google Gemini API integration + hybrid fusion with the trained Adaption LoRA model."""

from __future__ import annotations

import json
import mimetypes
import time
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from ml.config import get_gemini_api_key, get_gemini_model
from ml.lora_runtime import TrainedLoraPredictor, extract_json_payload
from ml.postprocess import MedicineCatalog

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

SYSTEM_INSTRUCTION = """You are MedScript, a clinical prescription parsing and safety assistant specializing in Indian and international prescriptions.

Your job:
1. Extract EVERY medication line accurately from noisy OCR text or handwritten prescription images.
2. Expand clinical shorthand faithfully:
   - 1-0-1 / BD / BID / twice daily -> morning=1, afternoon=0, night=1
   - 1-1-1 / TDS / TID / every 8 hours -> morning=1, afternoon=1, night=1
   - 1-0-0 / OD / once daily / 1 dd -> morning=1, afternoon=0, night=0
   - 0-0-1 / HS / at bedtime -> morning=0, afternoon=0, night=1
   - SOS / as needed / PRN -> morning=0, afternoon=0, night=0 (mark raw_text with SOS/when needed)
   - AC / empty stomach / before breakfast -> food_instruction="before_food"
   - PC / after meals / after food -> food_instruction="after_food"
   - with food / with meals -> food_instruction="with_food"
   - "x 5d" / "x 5 days" / "da no. 7" -> duration_days integer
3. Fix obvious OCR form typos (e.g., "Tba.", "Tqb.", "Syurp", "Ultarclav") ONLY when confident; if any drug name or dose is genuinely smudged or illegible, DO NOT guess — set ocr_confidence below 0.70 so the Pharmacist Safety Gate flags it for human review. Only include prescribed medications/topicals/medicated rinses (skip non-drug hardware like toothbrushes unless no drugs exist).
4. Provide natural, clear, slow-paced patient instructions in English (en), Hindi strictly in Devanagari script (hi), and Tamil strictly in Tamil script (ta) — never mix other scripts (e.g., no Bengali words in Tamil).
5. Return strict JSON adhering to the requested schema."""


class ScheduleSchema(BaseModel):
    morning: float = Field(description="Morning dose count (e.g., 1, 0.5, or 0).")
    afternoon: float = Field(description="Afternoon dose count.")
    night: float = Field(description="Night/bedtime dose count.")


class PatientScriptSchema(BaseModel):
    en: str = Field(description="Clear plain-language instruction in English.")
    hi: str = Field(description="Clear plain-language instruction in Hindi (Devanagari).")
    ta: str = Field(description="Clear plain-language instruction in Tamil.")


class MedicationSchema(BaseModel):
    raw_text: str = Field(description="Original prescription line or transcribed medication text.")
    drug_name: str = Field(description="Normalized brand or generic medication name.")
    generic_composition: str = Field(default="", description="Active salt(s) with strengths if known.")
    strength: str = Field(default="", description="Dosage strength e.g. '625mg', '500mg', '0.125mg'.")
    schedule: ScheduleSchema
    food_instruction: Literal["after_food", "before_food", "with_food", "anytime"] = "after_food"
    duration_days: Optional[int] = Field(default=None, description="Duration in days, or null if unspecified.")
    ocr_confidence: float = Field(ge=0.0, le=1.0, description="Calibrated legibility/extraction confidence in [0, 1].")
    patient_script: PatientScriptSchema


class PrescriptionSchema(BaseModel):
    extracted_ocr_text: str = Field(description="Full prescription text read or cleaned from input.")
    medications: list[MedicationSchema]


def _is_image_input(image_or_text: str | Path | bytes) -> bool:
    if isinstance(image_or_text, bytes):
        return True
    if isinstance(image_or_text, Path):
        return True
    if isinstance(image_or_text, str):
        stripped = image_or_text.strip()
        if "\n" not in stripped and len(stripped) < 300:
            return Path(stripped).suffix.lower() in IMAGE_EXTENSIONS
    return False


def _create_gemini_client(client: Any | None = None) -> Any:
    if client is not None:
        return client
    api_key = get_gemini_api_key()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=... to .env or environment."
        )
    from google import genai

    return genai.Client(api_key=api_key)


def _gather_catalog_hints(
    text: str,
    catalog: MedicineCatalog | None,
    limit_per_line: int = 4,
) -> list[str]:
    if catalog is None or not text.strip():
        return []
    hints: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        for rec, score in catalog.top_matches(cleaned, limit=limit_per_line, score_cutoff=62.0):
            if rec.name in seen:
                continue
            seen.add(rec.name)
            salt = f" [{rec.generic_composition}]" if rec.generic_composition else ""
            hints.append(f"- {rec.name}{salt} (fuzzy={score:.2f})")
            if len(hints) >= 12:
                return hints
    return hints


def _response_to_dict(response: Any) -> dict[str, Any]:
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        if hasattr(parsed, "model_dump"):
            return parsed.model_dump()
        if isinstance(parsed, dict):
            return parsed
    text = getattr(response, "text", None) or "{}"
    return extract_json_payload(str(text))


GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
)


def _generate_with_retry(
    genai_client: Any,
    model: str,
    contents: Any,
    config: Any,
    max_attempts: int = 3,
) -> Any:
    """Call models.generate_content with backoff on transient 429/503 and fallback on daily quota."""
    candidate_models = [model] + [m for m in GEMINI_FALLBACK_MODELS if m != model]
    last_exc: Exception | None = None

    for candidate_model in candidate_models:
        delay = 2.0
        for attempt in range(1, max_attempts + 1):
            try:
                return genai_client.models.generate_content(
                    model=candidate_model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                msg = str(exc)
                daily_quota = (
                    "PerDay" in msg
                    or "free_tier_requests" in msg
                    or "GenerateRequestsPerDay" in msg
                    or "404" in msg
                    or "NOT_FOUND" in msg
                )
                if daily_quota:
                    break  # Move immediately to next fallback model
                retryable = any(
                    tok in msg
                    for tok in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "ConnectError", "Timeout")
                )
                if retryable and attempt < max_attempts:
                    time.sleep(delay)
                    delay *= 2.0
                    continue
                raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Gemini generation failed without an exception.")


def extract_with_gemini(
    image_or_text: str | Path | bytes,
    *,
    catalog: MedicineCatalog | None = None,
    client: Any | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Use Gemini (multimodal Vision or text) with structured JSON output to extract medications."""
    from google.genai import types

    genai_client = _create_gemini_client(client)
    resolved_model = model or get_gemini_model()

    if _is_image_input(image_or_text):
        if isinstance(image_or_text, bytes):
            img_bytes = image_or_text
            mime_type = "image/png"
        else:
            img_path = Path(image_or_text)
            img_bytes = img_path.read_bytes()
            mime_type = mimetypes.guess_type(str(img_path))[0] or "image/jpeg"

        prompt_text = (
            "Read this handwritten or printed medical prescription image carefully. "
            "Transcribe every medication line into extracted_ocr_text, and parse all medications "
            "into strict JSON with schedules, strengths, food instructions, duration, and patient scripts "
            "in English, Hindi, and Tamil. If handwriting is illegible or ambiguous, lower ocr_confidence below 0.70."
        )
        contents: Any = [
            types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
            prompt_text,
        ]
    else:
        ocr_text = str(image_or_text)
        hints = _gather_catalog_hints(ocr_text, catalog)
        hint_block = (
            "\n\nCandidate Indian Medicine Catalog Matches (use exact brand & generic salt if valid):\n"
            + "\n".join(hints)
            if hints
            else ""
        )
        contents = (
            f"Parse this medical prescription OCR text into strict JSON:\n\n{ocr_text}{hint_block}"
        )

    response = _generate_with_retry(
        genai_client,
        resolved_model,
        contents,
        types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=PrescriptionSchema,
            temperature=0.1,
        ),
    )
    return _response_to_dict(response)


def verify_and_refine_with_gemini(
    ocr_text: str,
    lora_prediction: dict[str, Any],
    *,
    catalog: MedicineCatalog | None = None,
    client: Any | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Cross-check and refine the trained Adaption LoRA model output using Gemini + catalog hints."""
    from google.genai import types

    genai_client = _create_gemini_client(client)
    resolved_model = model or get_gemini_model()

    candidate_names = [
        str(m.get("drug_name") or "")
        for m in (lora_prediction.get("medications") or [])
        if isinstance(m, dict)
    ]
    hints = _gather_catalog_hints("\n".join([ocr_text, *candidate_names]), catalog)
    hint_block = "\n".join(hints) if hints else "None available."

    prompt = (
        "You are verifying and refining the output of our fine-tuned MedScript Qwen3.5-4B LoRA model.\n\n"
        f"1) Original Prescription Text:\n{ocr_text}\n\n"
        f"2) Fine-Tuned Adaption LoRA Prediction:\n{json.dumps(lora_prediction, ensure_ascii=False, indent=2)}\n\n"
        f"3) Top Indian Medicine Catalog Candidates:\n{hint_block}\n\n"
        "Instructions:\n"
        "- Keep verified drug names, strengths, and schedules where the LoRA output matches the prescription.\n"
        "- Fix any OCR prefix typos (e.g., 'Tba.'), missed shorthand ('As needed', '1 dd', 'da no. 7'), "
        "missing generic compositions, or weak Hindi/Tamil phrasing.\n"
        "- If any drug or dose remains genuinely ambiguous or unreadable, keep ocr_confidence below 0.80 "
        "so the Pharmacist Safety Gate holds it for human approval."
    )

    response = _generate_with_retry(
        genai_client,
        resolved_model,
        prompt,
        types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=PrescriptionSchema,
            temperature=0.1,
        ),
    )
    return _response_to_dict(response)


def run_hybrid_extraction(
    image_or_text: str | Path | bytes,
    *,
    catalog: MedicineCatalog | None = None,
    lora_predictor: TrainedLoraPredictor | None = None,
    gemini_client: Any | None = None,
    gemini_model: str | None = None,
    mode: str = "auto",
) -> tuple[dict[str, Any] | None, str]:
    """Run hybrid Adaption-LoRA + Gemini extraction and return (raw_prediction, backend_used).

    Supported modes:
      - 'auto': uses Gemini + LoRA when both are available, Gemini when key is set, or LoRA if ready.
      - 'hybrid': requires Gemini (with LoRA if ready, otherwise Gemini + catalog grounding).
      - 'gemini': forces Gemini API extraction directly.
      - 'lora': forces trained Adaption LoRA checkpoint locally/via vLLM.
      - 'baseline': skips Gemini and LoRA (returns None so caller uses local baseline).
    """
    selected_mode = (mode or "auto").strip().lower()
    if selected_mode == "baseline":
        return None, "local_baseline"

    has_gemini = gemini_client is not None or bool(get_gemini_api_key())
    lora = lora_predictor or TrainedLoraPredictor()
    has_lora = lora.is_ready()

    if selected_mode == "lora":
        if _is_image_input(image_or_text):
            raise ValueError("Trained text LoRA checkpoint requires text OCR or Gemini Vision OCR for images.")
        return lora.predict(str(image_or_text)), "adaption_lora"

    if selected_mode == "gemini":
        return (
            extract_with_gemini(
                image_or_text,
                catalog=catalog,
                client=gemini_client,
                model=gemini_model,
            ),
            "gemini_vision" if _is_image_input(image_or_text) else "gemini_text",
        )

    if selected_mode == "hybrid" and not has_gemini:
        raise ValueError("Hybrid mode requires GEMINI_API_KEY (or an injected gemini_client).")

    if selected_mode in {"auto", "hybrid"}:
        if has_gemini and has_lora:
            if _is_image_input(image_or_text):
                vision_out = extract_with_gemini(
                    image_or_text,
                    catalog=catalog,
                    client=gemini_client,
                    model=gemini_model,
                )
                ocr_text = str(vision_out.get("extracted_ocr_text") or "").strip()
                if not ocr_text:
                    return vision_out, "gemini_vision"
                lora_out = lora.predict(ocr_text)
                refined = verify_and_refine_with_gemini(
                    ocr_text,
                    lora_out,
                    catalog=catalog,
                    client=gemini_client,
                    model=gemini_model,
                )
                return refined, "gemini_vision+adaption_lora"

            ocr_text = str(image_or_text)
            lora_out = lora.predict(ocr_text)
            refined = verify_and_refine_with_gemini(
                ocr_text,
                lora_out,
                catalog=catalog,
                client=gemini_client,
                model=gemini_model,
            )
            return refined, "adaption_lora+gemini_refine"

        if has_gemini:
            return (
                extract_with_gemini(
                    image_or_text,
                    catalog=catalog,
                    client=gemini_client,
                    model=gemini_model,
                ),
                "gemini_vision" if _is_image_input(image_or_text) else "gemini_text",
            )

        if has_lora and not _is_image_input(image_or_text):
            return lora.predict(str(image_or_text)), "adaption_lora"

    return None, "local_baseline"
