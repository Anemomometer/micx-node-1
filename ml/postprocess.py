"""RapidFuzz Indian drug normalization and pharmacist safety gate."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz, process

from ml.config import (
    FALLBACK_MEDICINES_CSV,
    FUZZY_SCORE_THRESHOLD,
    INDIAN_MEDICINES_CSV,
    OCR_CONFIDENCE_THRESHOLD,
)

_FORM_PREFIX_RE = re.compile(
    r"^(?:tab\.?|tqb\.?|tba\.?|tob\.?|tablet|cap\.?|cop\.?|cpa\.?|capsule|syp\.?|syurp|syrup|"
    r"inj\.?|injection|oint\.?|ointment|cream|gel|drops?|susp\.?|suspension|"
    r"inh\.?|mdi|tb|e/d|rx)\s+",
    re.IGNORECASE,
)
_FORM_SUFFIX_RE = re.compile(
    r"\s+(?:tablet|capsule|syrup|injection|ointment|cream|gel|drops?|suspension|"
    r"oral\s+(?:solution|liquid|gel)|respules|inhaler|powder|sachet|pr|sr|dr|mr|dt|er|xl)$",
    re.IGNORECASE,
)
_STRENGTH_RE = re.compile(
    r"\b(\d+(?:\.\d+)?\s*(?:mg|mcg|gm|g|ml|iu|%|k)(?:/\d+(?:\.\d+)?\s*(?:mg|ml))?)\b",
    re.IGNORECASE,
)
_SINGLE_STRENGTH_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(mg|mcg|gm|g|ml|iu|%|k)\s*$",
    re.IGNORECASE,
)

FOOD_LABELS = {
    "after_food": {
        "en": "after food",
        "hi": "खाने के बाद",
        "ta": "உணவுக்குப் பிறகு",
    },
    "before_food": {
        "en": "before food",
        "hi": "खाने से पहले",
        "ta": "உணவுக்கு முன்",
    },
    "with_food": {
        "en": "with food",
        "hi": "खाने के साथ",
        "ta": "உணவுடன்",
    },
    "anytime": {
        "en": "at any time",
        "hi": "किसी भी समय",
        "ta": "எப்போது வேண்டுமானாலும்",
    },
}


@dataclass(frozen=True)
class DrugRecord:
    name: str
    generic_composition: str
    strength: str
    pack_size_label: str = ""
    is_discontinued: bool = False


class MedicineCatalog:
    """In-memory Indian medicine catalog backed by A-Z CSV or fallback CSV."""

    def __init__(self, records: list[DrugRecord], source_csv: Path) -> None:
        self.records = records
        self.source_csv = source_csv
        self._names = [r.name for r in records]
        self._lower_names = [r.name.lower() for r in records]
        self._normalized_names = [_normalize_drug_query(r.name, strip_suffix=True) for r in records]
        self._exact_lower: dict[str, int] = {}
        self._exact_norm: dict[str, int] = {}
        for idx, (low, norm) in enumerate(zip(self._lower_names, self._normalized_names)):
            self._exact_lower.setdefault(low, idx)
            if norm:
                self._exact_norm.setdefault(norm, idx)
        self._match_cache: dict[tuple[str, float], tuple[DrugRecord | None, float]] = {}

    @staticmethod
    def _is_plausible_match(query: str, candidate: str) -> bool:
        if not query or not candidate:
            return False
        len_ratio = min(len(query), len(candidate)) / max(len(query), len(candidate))
        return len_ratio >= 0.55 and fuzz.ratio(query, candidate) >= 55.0

    def match(
        self,
        raw_drug_name: str,
        score_cutoff: float = 40.0,
    ) -> tuple[DrugRecord | None, float]:
        """Match a noisy drug string against catalog using rapidfuzz.process.extractOne(WRatio)."""
        raw_norm = _normalize_drug_query(raw_drug_name, strip_suffix=False)
        query = _normalize_drug_query(raw_drug_name, strip_suffix=True)
        if not query or not self.records:
            return None, 0.0

        cache_key = (raw_norm, float(score_cutoff))
        cached = self._match_cache.get(cache_key)
        if cached is not None:
            return cached

        # O(1) exact matches before scanning catalog
        if raw_norm in self._exact_lower:
            res = (self.records[self._exact_lower[raw_norm]], 1.0)
            self._match_cache[cache_key] = res
            return res
        if query in self._exact_norm and raw_norm == query:
            res = (self.records[self._exact_norm[query]], 1.0)
            self._match_cache[cache_key] = res
            return res

        # Run extractOne with WRatio against full names first, then suffix-stripped names.
        match_full = process.extractOne(
            raw_norm,
            self._lower_names,
            scorer=fuzz.WRatio,
            score_cutoff=score_cutoff,
        )
        if match_full is not None and not self._is_plausible_match(raw_norm, self._lower_names[match_full[2]]):
            match_full = None

        if match_full is not None and match_full[1] >= 95.0:
            res = (self.records[match_full[2]], round(float(match_full[1]) / 100.0, 4))
            self._match_cache[cache_key] = res
            return res

        match_norm: Any = None
        if query in self._exact_norm:
            idx = self._exact_norm[query]
            # Slight discount when suffix differs (e.g. "Asthalin Respules" vs "Asthalin Syrup")
            match_norm = (query, 94.0, idx)
        else:
            cand = process.extractOne(
                query,
                self._normalized_names,
                scorer=fuzz.WRatio,
                score_cutoff=score_cutoff,
            )
            if cand is not None and self._is_plausible_match(query, self._normalized_names[cand[2]]):
                match_norm = cand

        best = None
        if match_norm and match_full:
            best = match_full if match_full[1] >= match_norm[1] else match_norm
        else:
            best = match_full or match_norm

        if best is None:
            res = (None, 0.0)
        else:
            _, score_pct, idx = best
            res = (self.records[idx], round(float(score_pct) / 100.0, 4))

        if len(self._match_cache) < 16384:
            self._match_cache[cache_key] = res
        return res

    def top_matches(
        self,
        raw_drug_name: str,
        limit: int = 5,
        score_cutoff: float = 60.0,
    ) -> list[tuple[DrugRecord, float]]:
        """Return top candidate catalog matches using RapidFuzz WRatio for prompt grounding."""
        raw_norm = _normalize_drug_query(raw_drug_name, strip_suffix=False)
        query = _normalize_drug_query(raw_drug_name, strip_suffix=True)
        if not query or not self.records:
            return []

        results = process.extract(
            query,
            self._normalized_names,
            scorer=fuzz.WRatio,
            limit=limit,
            score_cutoff=score_cutoff,
        )
        out: list[tuple[DrugRecord, float]] = []
        seen: set[str] = set()
        for _, score_pct, idx in results:
            rec = self.records[idx]
            if rec.name in seen:
                continue
            cand = self._normalized_names[idx]
            if self._is_plausible_match(query, cand) or self._is_plausible_match(raw_norm, rec.name.lower()):
                seen.add(rec.name)
                out.append((rec, round(float(score_pct) / 100.0, 4)))
        return out


def _normalize_drug_query(text: str, strip_suffix: bool = True) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    while True:
        updated = _FORM_PREFIX_RE.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    if strip_suffix:
        while True:
            updated = _FORM_SUFFIX_RE.sub("", cleaned).strip()
            if updated == cleaned:
                break
            cleaned = updated
    return cleaned.lower()


def extract_strength(text: str) -> str:
    """Extract dosage strength such as '625mg' or '500mg' from drug text or composition."""
    if not text:
        return ""
    match = _STRENGTH_RE.search(text)
    if match:
        return re.sub(r"\s+", "", match.group(1)).lower()
    # Strip schedule patterns (1-0-1) and durations (x 5d) before bare strength fallback
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\b", " ", text)
    cleaned = re.sub(r"(?:\bx\s*|\bfor\s+)\d+\s*(?:d|days?|weeks?)\b", " ", cleaned, flags=re.IGNORECASE)
    bare = re.search(r"\b(\d+(?:\.\d+)?)\b", cleaned)
    if bare and float(bare.group(1)) >= 5:
        return f"{bare.group(1)}mg"
    return ""


def _parse_single_strength(text: str) -> tuple[float, str] | None:
    match = _SINGLE_STRENGTH_RE.match(text or "")
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "gm":
        unit = "g"
    return val, unit


def _strengths_conflict(prescribed_strength: str, catalog_strength: str) -> bool:
    """Return True when both strengths are single values with the same unit that differ by >1%."""
    parsed_prescribed = _parse_single_strength(prescribed_strength)
    parsed_catalog = _parse_single_strength(catalog_strength)
    if parsed_prescribed is None or parsed_catalog is None:
        return False
    val_a, unit_a = parsed_prescribed
    val_b, unit_b = parsed_catalog
    if unit_a != unit_b:
        return False
    denom = max(val_a, val_b)
    return denom > 0 and (abs(val_a - val_b) / denom) > 0.01


def _resolve_catalog_path(csv_path: Path | str | None = None) -> Path:
    if csv_path is not None:
        return Path(csv_path)
    if INDIAN_MEDICINES_CSV.exists():
        return INDIAN_MEDICINES_CSV
    return FALLBACK_MEDICINES_CSV


@lru_cache(maxsize=4)
def _load_catalog_cached(resolved_path: str, mtime_ns: int) -> MedicineCatalog:
    path = Path(resolved_path)
    records: list[DrugRecord] = []
    seen_names: set[str] = set()

    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            name = (row.get("name") or "").strip()
            if not name:
                continue
            key = name.lower()
            is_disc = (row.get("Is_discontinued") or "").strip().upper() == "TRUE"
            if key in seen_names:
                continue
            seen_names.add(key)

            comp1 = re.sub(r"\s+", " ", (row.get("short_composition1") or "")).strip()
            comp2 = re.sub(r"\s+", " ", (row.get("short_composition2") or "")).strip()
            generic = " + ".join(c for c in (comp1, comp2) if c)
            strength = extract_strength(name) or extract_strength(generic)

            records.append(
                DrugRecord(
                    name=name,
                    generic_composition=generic,
                    strength=strength,
                    pack_size_label=(row.get("pack_size_label") or "").strip(),
                    is_discontinued=is_disc,
                )
            )

    return MedicineCatalog(records=records, source_csv=path)


def load_medicine_catalog(csv_path: Path | str | None = None) -> MedicineCatalog:
    """Load and cache the Indian medicine dataset CSV (or bundled fallback CSV)."""
    path = _resolve_catalog_path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Medicine catalog CSV not found at {path}")
    mtime_ns = path.stat().st_mtime_ns
    return _load_catalog_cached(str(path.resolve()), mtime_ns)


def normalize_food_instruction(value: str | None) -> str:
    """Normalize food instruction strings into canonical enum tokens."""
    raw = (value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in {"after_food", "pc", "post_meals", "after_meals", "after_meal"}:
        return "after_food"
    if raw in {"before_food", "ac", "empty_stomach", "before_meals", "before_meal"}:
        return "before_food"
    if raw in {"with_food", "with_meals", "with_meal"}:
        return "with_food"
    if raw in {"anytime", "as_directed", "sos", ""}:
        return "anytime" if raw else "after_food"
    if "before" in raw or "empty" in raw:
        return "before_food"
    if "with" in raw:
        return "with_food"
    if "after" in raw:
        return "after_food"
    return "anytime"


def _parse_schedule(schedule_val: Any) -> dict[str, int | float] | None:
    """Validate and coerce schedule into {morning, afternoon, night} or return None if missing."""
    if isinstance(schedule_val, dict):
        if not {"morning", "afternoon", "night"}.issubset(schedule_val.keys()):
            return None
        parsed: dict[str, int | float] = {}
        for slot in ("morning", "afternoon", "night"):
            raw = schedule_val.get(slot)
            if raw is None or isinstance(raw, bool):
                return None
            try:
                num = float(raw)
            except (TypeError, ValueError):
                return None
            if num < 0:
                return None
            parsed[slot] = int(num) if num.is_integer() else num
        return parsed

    if isinstance(schedule_val, str):
        m = re.search(r"\b(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\b", schedule_val)
        if m:
            vals = [float(x) for x in m.groups()]
            return {
                "morning": int(vals[0]) if vals[0].is_integer() else vals[0],
                "afternoon": int(vals[1]) if vals[1].is_integer() else vals[1],
                "night": int(vals[2]) if vals[2].is_integer() else vals[2],
            }
        token = schedule_val.strip().upper()
        shorthand = {
            "OD": {"morning": 1, "afternoon": 0, "night": 0},
            "BD": {"morning": 1, "afternoon": 0, "night": 1},
            "BID": {"morning": 1, "afternoon": 0, "night": 1},
            "TDS": {"morning": 1, "afternoon": 1, "night": 1},
            "TID": {"morning": 1, "afternoon": 1, "night": 1},
            "HS": {"morning": 0, "afternoon": 0, "night": 1},
            "QDS": {"morning": 1, "afternoon": 1, "night": 1},
        }
        if token in shorthand:
            return shorthand[token]
    return None


def build_patient_script(
    drug_name: str,
    schedule: dict[str, int | float] | None,
    food_instruction: str,
    duration_days: int | None,
) -> dict[str, str]:
    """Generate deterministic fallback patient scripts in English, Hindi, and Tamil."""
    clean_name = _FORM_SUFFIX_RE.sub("", drug_name).strip() or drug_name
    food_key = food_instruction if food_instruction in FOOD_LABELS else "after_food"
    days = duration_days if duration_days and duration_days > 0 else None

    if schedule is None:
        return {
            "en": f"Please verify the dosage schedule for {clean_name} with your pharmacist.",
            "hi": f"कृपया {clean_name} की खुराक का समय अपने फार्मासिस्ट से सत्यापित करें।",
            "ta": f"தயவுசெய்து {clean_name} மருந்தின் அளவை உங்கள் மருந்தாளரிடம் சரிபார்க்கவும்.",
        }

    m_dose, a_dose, n_dose = schedule["morning"], schedule["afternoon"], schedule["night"]
    if m_dose == 0 and a_dose == 0 and n_dose == 0:
        en_sched = "only when needed as directed"
        hi_sched = "केवल आवश्यकता पड़ने पर निर्देशानुसार"
        ta_sched = "தேவைப்படும்போது மட்டும் மருத்துவர் அறிவுரைப்படி"
    else:
        en_parts = []
        hi_parts = []
        ta_parts = []
        if m_dose > 0:
            en_parts.append(f"{m_dose} in the morning")
            hi_parts.append(f"सुबह {m_dose} खुराक")
            ta_parts.append(f"காலை {m_dose}")
        if a_dose > 0:
            en_parts.append(f"{a_dose} in the afternoon")
            hi_parts.append(f"दोपहर {a_dose} खुराक")
            ta_parts.append(f"மதியம் {a_dose}")
        if n_dose > 0:
            en_parts.append(f"{n_dose} at night")
            hi_parts.append(f"रात को {n_dose} खुराक")
            ta_parts.append(f"இரவு {n_dose}")
        en_sched = ", ".join(en_parts)
        hi_sched = " और ".join(hi_parts)
        ta_sched = ", ".join(ta_parts)

    en_food = FOOD_LABELS[food_key]["en"]
    hi_food = FOOD_LABELS[food_key]["hi"]
    ta_food = FOOD_LABELS[food_key]["ta"]

    en_dur = f" for {days} days" if days else ""
    hi_dur = f" {days} दिनों तक" if days else ""
    ta_dur = f" {days} நாட்கள்" if days else ""

    return {
        "en": f"Take {clean_name}, {en_sched} {en_food}{en_dur}.",
        "hi": f"{clean_name} की {hi_sched} {hi_food}{hi_dur} लें।",
        "ta": f"{clean_name} மருந்தை {ta_sched} {ta_food}{ta_dur} எடுத்துக்கொள்ளுங்கள்.",
    }


def calibrate_confidence(
    ocr_confidence: float,
    fuzzy_match_score: float,
    has_valid_schedule: bool,
    matched: bool,
) -> float:
    """Compute calibrated confidence in [0.0, 1.0]."""
    ocr_c = max(0.0, min(1.0, float(ocr_confidence)))
    fuzzy_c = max(0.0, min(1.0, float(fuzzy_match_score)))
    combined = 0.55 * ocr_c + 0.45 * fuzzy_c
    if not matched:
        combined = min(combined, max(0.35, fuzzy_c))
    if not has_valid_schedule:
        combined = min(combined, 0.70)
    return round(max(0.0, min(1.0, combined)), 4)


def postprocess_prescription(
    raw_prediction: dict[str, Any],
    catalog: MedicineCatalog | None = None,
    csv_path: Path | str | None = None,
    ocr_confidence: float | None = None,
    adaption_model_id: str | None = None,
) -> dict[str, Any]:
    """Normalize extracted medications via RapidFuzz and enforce the pharmacist safety gate."""
    active_catalog = catalog or load_medicine_catalog(csv_path)
    raw_meds = raw_prediction.get("medications")
    if not isinstance(raw_meds, list):
        raw_meds = [raw_prediction] if raw_prediction.get("drug_name") or raw_prediction.get("raw_text") else []

    review_reasons: list[str] = []
    normalized_meds: list[dict[str, Any]] = []

    if not raw_meds:
        review_reasons.append("No medications could be extracted from the prescription.")

    default_ocr_conf = (
        float(ocr_confidence)
        if ocr_confidence is not None
        else float(raw_prediction.get("ocr_confidence", 0.90))
    )

    for idx, item in enumerate(raw_meds, start=1):
        if not isinstance(item, dict):
            review_reasons.append(f"Medication #{idx}: invalid structured entry.")
            continue

        raw_text = str(item.get("raw_text") or "").strip()
        candidate_name = str(item.get("drug_name") or raw_text).strip()
        item_strength = str(item.get("strength") or "").strip()
        item_ocr_conf = float(item.get("ocr_confidence", item.get("confidence", default_ocr_conf)))

        record, fuzzy_score = active_catalog.match(candidate_name)
        if (record is None or fuzzy_score < FUZZY_SCORE_THRESHOLD) and item_strength:
            if item_strength.lower() not in candidate_name.lower():
                rec_with_str, score_with_str = active_catalog.match(f"{candidate_name} {item_strength}")
                if rec_with_str is not None and score_with_str > fuzzy_score:
                    record, fuzzy_score = rec_with_str, score_with_str
        matched = record is not None and fuzzy_score >= FUZZY_SCORE_THRESHOLD
        prescribed_strength = item_strength or extract_strength(candidate_name) or extract_strength(raw_text)
        strength_conflict = (
            matched
            and record is not None
            and _strengths_conflict(prescribed_strength, record.strength)
        )

        if strength_conflict and record is not None:
            compact_cand = re.sub(r"\s+", "", candidate_name).lower()
            compact_str = re.sub(r"\s+", "", prescribed_strength).lower()
            if candidate_name and compact_str and compact_str not in compact_cand:
                resolved_name = f"{candidate_name} {prescribed_strength}".strip()
            else:
                resolved_name = candidate_name or f"Medication #{idx}"
            generic_comp = str(item.get("generic_composition") or "").strip()
            strength = prescribed_strength
        elif record is not None and fuzzy_score >= 0.60:
            resolved_name = record.name if matched else (candidate_name or record.name)
            generic_comp = str(item.get("generic_composition") or "").strip() or record.generic_composition
            strength = prescribed_strength or record.strength
        else:
            resolved_name = candidate_name or "Unknown Medication"
            generic_comp = str(item.get("generic_composition") or "").strip()
            strength = prescribed_strength

        schedule = _parse_schedule(item.get("schedule"))
        is_sos = "sos" in raw_text.lower() or "when needed" in raw_text.lower()
        total_dose = sum(schedule.values()) if schedule is not None else 0
        has_valid_schedule = schedule is not None and (total_dose > 0 or is_sos)

        food_instruction = normalize_food_instruction(item.get("food_instruction"))
        raw_days = item.get("duration_days")
        try:
            duration_days = int(raw_days) if raw_days is not None else None
        except (TypeError, ValueError):
            duration_days = None

        calibrated_conf = calibrate_confidence(
            ocr_confidence=item_ocr_conf,
            fuzzy_match_score=fuzzy_score,
            has_valid_schedule=has_valid_schedule,
            matched=matched,
        )
        if strength_conflict:
            calibrated_conf = min(calibrated_conf, round(OCR_CONFIDENCE_THRESHOLD - 0.10, 4))

        # Evaluate explicit safety-gate triggers
        label = resolved_name or f"Medication #{idx}"
        if item_ocr_conf < OCR_CONFIDENCE_THRESHOLD:
            review_reasons.append(
                f"Medication #{idx} ({label}): OCR/extraction confidence {item_ocr_conf:.2f} < {OCR_CONFIDENCE_THRESHOLD:.2f}."
            )
        if record is None:
            review_reasons.append(
                f"Medication #{idx} ({label}): drug unmatched against medicine catalog "
                f"(fuzzy match score {fuzzy_score:.2f} < {FUZZY_SCORE_THRESHOLD:.2f})."
            )
        elif fuzzy_score < FUZZY_SCORE_THRESHOLD:
            review_reasons.append(
                f"Medication #{idx} ({label}): fuzzy match score {fuzzy_score:.2f} < {FUZZY_SCORE_THRESHOLD:.2f}."
            )
        if strength_conflict and record is not None:
            review_reasons.append(
                f"Medication #{idx} ({label}): strength mismatch between prescribed "
                f"'{prescribed_strength}' and closest catalog entry '{record.name}' ({record.strength})."
            )
        if not has_valid_schedule:
            review_reasons.append(
                f"Medication #{idx} ({label}): dosage schedule is missing or incomplete."
            )
        if not strength:
            review_reasons.append(
                f"Medication #{idx} ({label}): dosage strength is missing."
            )

        raw_scripts = item.get("patient_script") if isinstance(item.get("patient_script"), dict) else {}
        fallback_scripts = build_patient_script(resolved_name, schedule, food_instruction, duration_days)
        # If RapidFuzz corrected a typo in the drug name, refresh scripts that still contain the raw typo.
        typo_corrected = (
            matched
            and not strength_conflict
            and bool(candidate_name)
            and candidate_name.lower() not in resolved_name.lower()
        )
        patient_script = {}
        for lang in ("en", "hi", "ta"):
            existing_txt = str(raw_scripts.get(lang) or "").strip()
            if existing_txt and not (typo_corrected and candidate_name.lower() in existing_txt.lower()):
                patient_script[lang] = existing_txt
            else:
                patient_script[lang] = fallback_scripts[lang]

        normalized_meds.append(
            {
                "raw_text": raw_text or candidate_name,
                "drug_name": resolved_name,
                "generic_composition": generic_comp,
                "strength": strength,
                "schedule": schedule if schedule is not None else {"morning": 0, "afternoon": 0, "night": 0},
                "food_instruction": food_instruction,
                "duration_days": duration_days,
                "patient_script": patient_script,
                "fuzzy_match_score": fuzzy_score,
                "confidence": calibrated_conf,
            }
        )

    overall_confidence = (
        round(min(m["confidence"] for m in normalized_meds), 4)
        if normalized_meds
        else 0.0
    )
    if normalized_meds and overall_confidence < OCR_CONFIDENCE_THRESHOLD:
        reason = f"Overall calibrated confidence {overall_confidence:.2f} < {OCR_CONFIDENCE_THRESHOLD:.2f}."
        if reason not in review_reasons:
            review_reasons.append(reason)

    deduped_reasons = list(dict.fromkeys(review_reasons))
    return {
        "medications": normalized_meds,
        "overall_confidence": overall_confidence,
        "needs_pharmacist_review": len(deduped_reasons) > 0,
        "review_reasons": deduped_reasons,
        "adaption_model_id": adaption_model_id or str(raw_prediction.get("adaption_model_id") or "local-baseline"),
        "audio_files": {},
    }

