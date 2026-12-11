"""ElevenLabs multilingual patient audio narration and pharmacist note transcription."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from elevenlabs import VoiceSettings
from elevenlabs.client import ElevenLabs

from ml.config import (
    AUDIO_CACHE_DIR,
    SUPPORTED_LANGUAGES,
    get_elevenlabs_api_key,
    get_stt_model,
    get_tts_model,
    get_voice_id,
)
from ml.postprocess import build_patient_script

INTROS = {
    "en": "Here is your verified medication plan.",
    "hi": "यहाँ आपकी सत्यापित दवा योजना है।",
    "ta": "உங்கள் சரிபார்க்கப்பட்ட மருந்து திட்டம் இதோ.",
}

OUTROS = {
    "en": "Please follow these instructions carefully and ask your pharmacist if anything is unclear.",
    "hi": "कृपया इन निर्देशों का ध्यानपूर्वक पालन करें और किसी भी संदेह के लिए अपने फार्मासिस्ट से पूछें।",
    "ta": "தயவுசெய்து இந்த வழிமுறைகளை கவனமாகப் பின்பற்றுங்கள், சந்தேகம் இருந்தால் மருந்தாளரிடம் கேளுங்கள்.",
}


class PharmacistReviewRequiredError(RuntimeError):
    """Raised when attempting to generate patient audio for an unapproved flagged plan."""


def format_plan_script(plan: dict[str, Any], language: str = "en") -> str:
    """Assemble calm, clearly paced patient narration text from a structured plan."""
    lang = language.lower().strip()
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language '{language}'. Supported: {SUPPORTED_LANGUAGES}")

    medications = plan.get("medications") or []
    if not medications:
        raise ValueError("Medication plan contains no medications to narrate.")

    lines = [INTROS[lang]]
    for idx, med in enumerate(medications, start=1):
        scripts = med.get("patient_script") or {}
        text = str(scripts.get(lang) or "").strip()
        if not text:
            fallback = build_patient_script(
                drug_name=str(med.get("drug_name") or "your medicine"),
                schedule=med.get("schedule"),
                food_instruction=str(med.get("food_instruction") or "after_food"),
                duration_days=med.get("duration_days"),
            )
            text = fallback[lang]
        lines.append(f"{idx}. {text}")
    lines.append(OUTROS[lang])
    # Ellipses + line breaks encourage calm, slow pacing across eleven_v4 without SSML tags.
    return " ... \n".join(lines)


def compute_audio_cache_key(text: str, language: str, voice_id: str) -> str:
    """Deterministic SHA-256 cache key for (text, language, voice_id)."""
    payload = f"{text}|{language.lower().strip()}|{voice_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def _build_voice_settings(model_id: str) -> VoiceSettings:
    """Build model-compatible VoiceSettings (speed is supported on eleven_flash_v2_5, not eleven_v4)."""
    if model_id == "eleven_flash_v2_5":
        return VoiceSettings(
            stability=0.75,
            similarity_boost=0.75,
            style=0.0,
            use_speaker_boost=True,
            speed=0.85,
        )
    # eleven_v4 supports stability, similarity_boost, and use_speaker_boost (no speed or style)
    return VoiceSettings(
        stability=0.75,
        similarity_boost=0.75,
        use_speaker_boost=True,
    )


def generate_patient_audio(
    plan: dict[str, Any],
    language: str = "en",
    voice_id: str | None = None,
    *,
    pharmacist_approved: bool = False,
    demo_fast: bool = False,
    model_id: str | None = None,
    cache_dir: Path = AUDIO_CACHE_DIR,
    client: Any | None = None,
) -> str:
    """Generate (or return cached) slow-paced patient MP3 audio for an approved plan.

    Enforces the safety gate: refuses to generate audio when `needs_pharmacist_review`
    is True unless `pharmacist_approved=True` is explicitly provided.
    """
    if plan.get("needs_pharmacist_review", False) and not pharmacist_approved:
        reasons = "; ".join(plan.get("review_reasons") or ["Pharmacist review required"])
        raise PharmacistReviewRequiredError(
            f"Safety gate blocked audio generation until pharmacist approval: {reasons}"
        )

    lang = language.lower().strip()
    resolved_voice_id = get_voice_id(lang, override=voice_id)
    resolved_model_id = model_id or get_tts_model(demo_fast=demo_fast)
    script_text = format_plan_script(plan, language=lang)

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = compute_audio_cache_key(script_text, lang, resolved_voice_id)
    output_path = cache_dir / f"{cache_key}.mp3"

    if output_path.exists() and output_path.stat().st_size > 0:
        return str(output_path)

    if client is None:
        api_key = get_elevenlabs_api_key()
        if not api_key:
            raise ValueError("ELEVENLABS_API_KEY is not set in environment or .env.")
        client = ElevenLabs(api_key=api_key)

    audio_stream = client.text_to_speech.convert(
        voice_id=resolved_voice_id,
        text=script_text,
        model_id=resolved_model_id,
        language_code=lang,
        output_format="mp3_44100_128",
        voice_settings=_build_voice_settings(resolved_model_id),
    )

    tmp_path = cache_dir / f".{cache_key}.tmp"
    with tmp_path.open("wb") as fh:
        if isinstance(audio_stream, (bytes, bytearray)):
            fh.write(audio_stream)
        else:
            for chunk in audio_stream:
                if chunk:
                    fh.write(chunk)
    tmp_path.replace(output_path)
    return str(output_path)


def transcribe_pharmacist_note(
    audio_path: str | Path,
    *,
    model_id: str | None = None,
    language_code: str | None = None,
    client: Any | None = None,
) -> str:
    """Transcribe a pharmacist's dictated override note using ElevenLabs Scribe STT."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio note not found: {path}")

    if client is None:
        api_key = get_elevenlabs_api_key()
        if not api_key:
            raise ValueError("ELEVENLABS_API_KEY is not set in environment or .env.")
        client = ElevenLabs(api_key=api_key)

    resolved_model = model_id or get_stt_model()
    kwargs: dict[str, Any] = {"model_id": resolved_model}
    if language_code:
        kwargs["language_code"] = language_code

    with path.open("rb") as audio_file:
        kwargs["file"] = audio_file
        result = client.speech_to_text.convert(**kwargs)

    return str(getattr(result, "text", "") or "").strip()

