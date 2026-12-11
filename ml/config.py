"""Centralized paths, environment settings, and safety thresholds for MedScript ML."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
DATA_DIR = ML_DIR / "data"
ARTIFACTS_DIR = ML_DIR / "artifacts"
AUDIO_CACHE_DIR = ARTIFACTS_DIR / "audio_cache"

# Dataset subdirectories
HF_PRESCRIPTIONS_DIR = DATA_DIR / "hf_prescriptions"
BD_HANDWRITTEN_DIR = DATA_DIR / "bd_handwritten"
INDIAN_MEDICINES_DIR = DATA_DIR / "indian_medicines"
DEMO_ILLEGIBLE_DIR = DATA_DIR / "demo_illegible"

# Core dataset files
INDIAN_MEDICINES_CSV = INDIAN_MEDICINES_DIR / "A_Z_medicines_dataset_of_India.csv"
FALLBACK_MEDICINES_CSV = DATA_DIR / "medicines_fallback.csv"
SFT_JSONL_PATH = DATA_DIR / "medscript_sft.jsonl"
TEST_SPLIT_JSONL_PATH = DATA_DIR / "test_split.jsonl"

# Artifacts
ADAPTION_RUN_JSON = ARTIFACTS_DIR / "adaption_run.json"
CHECKPOINT_TGZ_PATH = ARTIFACTS_DIR / "best-checkpoint.tgz"
CHECKPOINT_EXTRACT_DIR = ARTIFACTS_DIR / "checkpoint"
METRICS_JSON_PATH = ARTIFACTS_DIR / "metrics.json"

# Safety gate thresholds
OCR_CONFIDENCE_THRESHOLD = 0.85
FUZZY_SCORE_THRESHOLD = 0.82
TEST_SPLIT_RATIO = 0.10
RANDOM_SEED = 42

SUPPORTED_LANGUAGES = ("en", "hi", "ta")

# Default multilingual voice (George - calm, clear) overridable per language via .env
DEFAULT_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"
TTS_MODELS = ("eleven_v4", "eleven_flash_v2_5")
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"


def load_env() -> None:
    """Load environment variables from repo root or ml/.env without overwriting shell vars."""
    for candidate in (REPO_ROOT / ".env", ML_DIR / ".env"):
        if candidate.exists():
            load_dotenv(dotenv_path=candidate, override=False)


def _clean_secret(value: str | None) -> str:
    raw = (value or "").strip()
    if not raw or (raw.startswith("your_") and raw.endswith("_here")):
        return ""
    return raw


def get_adaption_api_key() -> str:
    load_env()
    return _clean_secret(os.getenv("ADAPTION_API_KEY"))


def get_elevenlabs_api_key() -> str:
    load_env()
    return _clean_secret(os.getenv("ELEVENLABS_API_KEY"))


def get_gemini_api_key() -> str:
    load_env()
    return _clean_secret(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def get_gemini_model() -> str:
    load_env()
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def get_local_vllm_url() -> str:
    load_env()
    return os.getenv("LOCAL_ADAPTION_VLLM_URL", "").strip()


def get_voice_id(language: str, override: str | None = None) -> str:
    """Resolve voice ID for a supported language ('en', 'hi', 'ta')."""
    if override:
        return override
    load_env()
    lang = language.lower().strip()
    env_map = {
        "en": "ELEVENLABS_VOICE_EN",
        "hi": "ELEVENLABS_VOICE_HI",
        "ta": "ELEVENLABS_VOICE_TA",
    }
    env_key = env_map.get(lang, "ELEVENLABS_VOICE_EN")
    return os.getenv(env_key, "").strip() or DEFAULT_VOICE_ID


def get_tts_model(demo_fast: bool = False) -> str:
    """Return 'eleven_flash_v2_5' in low-latency demo mode or configured model (default 'eleven_v4')."""
    if demo_fast:
        return "eleven_flash_v2_5"
    load_env()
    model_id = os.getenv("ELEVENLABS_TTS_MODEL", "eleven_v4").strip()
    return model_id or "eleven_v4"


def get_stt_model() -> str:
    load_env()
    return os.getenv("ELEVENLABS_STT_MODEL", "scribe_v2_medical").strip() or "scribe_v2_medical"


def ensure_dirs() -> None:
    """Create required data and artifact directories if missing."""
    for d in (
        DATA_DIR,
        ARTIFACTS_DIR,
        AUDIO_CACHE_DIR,
        HF_PRESCRIPTIONS_DIR,
        BD_HANDWRITTEN_DIR,
        INDIAN_MEDICINES_DIR,
        DEMO_ILLEGIBLE_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

