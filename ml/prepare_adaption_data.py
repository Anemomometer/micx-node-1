"""Prepare SFT training data (prompt, completion, context) and a stratified 10% test split."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from ml.config import (
    BD_HANDWRITTEN_DIR,
    FALLBACK_MEDICINES_CSV,
    HF_PRESCRIPTIONS_DIR,
    INDIAN_MEDICINES_CSV,
    RANDOM_SEED,
    SFT_JSONL_PATH,
    TEST_SPLIT_JSONL_PATH,
    TEST_SPLIT_RATIO,
    ensure_dirs,
)
from ml.postprocess import (
    MedicineCatalog,
    build_patient_script,
    extract_strength,
    load_medicine_catalog,
)

PROMPT_PREFIX = (
    "Parse the following noisy prescription OCR text into strict JSON with normalized "
    "drug names, generic composition, strength, morning-afternoon-night schedule, food timing, "
    "duration in days, and patient instructions in English, Hindi, and Tamil.\n\n"
    "Prescription OCR:\n"
)

SHORTHAND_SPECS: list[tuple[str, str, dict[str, int | float]]] = [
    ("1-0-1", "1-0-1", {"morning": 1, "afternoon": 0, "night": 1}),
    ("0-0-1", "0-0-1", {"morning": 0, "afternoon": 0, "night": 1}),
    ("1-0-0", "1-0-0", {"morning": 1, "afternoon": 0, "night": 0}),
    ("1-1-1", "1-1-1", {"morning": 1, "afternoon": 1, "night": 1}),
    ("0-1-0", "0-1-0", {"morning": 0, "afternoon": 1, "night": 0}),
    ("OD", "OD", {"morning": 1, "afternoon": 0, "night": 0}),
    ("BD", "BD", {"morning": 1, "afternoon": 0, "night": 1}),
    ("TDS", "TDS", {"morning": 1, "afternoon": 1, "night": 1}),
    ("HS", "HS", {"morning": 0, "afternoon": 0, "night": 1}),
    ("SOS", "SOS", {"morning": 0, "afternoon": 0, "night": 0}),
    ("0.5-0-0.5", "0.5-0-0.5", {"morning": 0.5, "afternoon": 0, "night": 0.5}),
]

FOOD_SHORTHANDS: list[tuple[str, str]] = [
    ("After food", "after_food"),
    ("PC", "after_food"),
    ("after meals", "after_food"),
    ("AC", "before_food"),
    ("Before food", "before_food"),
    ("empty stomach", "before_food"),
    ("with food", "with_food"),
]

DURATION_SHORTHANDS: list[tuple[str, int]] = [
    ("x 3d", 3),
    ("x 5d", 5),
    ("x 7d", 7),
    ("x 10d", 10),
    ("for 5 days", 5),
    ("for 14 days", 14),
    ("x 30d", 30),
]

OCR_CHAR_NOISE = {
    "o": "0",
    "O": "0",
    "l": "1",
    "I": "1",
    "S": "5",
    "a": "q",
    "e": "c",
    "m": "rn",
}


def inject_ocr_noise(text: str, rng: random.Random, prob: float = 0.35) -> str:
    """Inject realistic handwriting/OCR typos into prescription strings."""
    if not text or rng.random() > prob:
        return text
    tokens = text.split()
    if not tokens:
        return text

    # Pick a drug/form token rather than breaking schedule digits completely
    idx = rng.randrange(min(len(tokens), 3))
    tok = tokens[idx]
    if len(tok) >= 4:
        op = rng.choice(("sub", "drop", "swap", "case"))
        pos = rng.randrange(1, len(tok) - 1)
        if op == "sub" and tok[pos] in OCR_CHAR_NOISE:
            tok = tok[:pos] + OCR_CHAR_NOISE[tok[pos]] + tok[pos + 1 :]
        elif op == "drop":
            tok = tok[:pos] + tok[pos + 1 :]
        elif op == "swap":
            tok = tok[:pos] + tok[pos + 1] + tok[pos] + tok[pos + 2 :]
        else:
            tok = tok.lower() if rng.random() < 0.5 else tok.upper()
        tokens[idx] = tok
    return " ".join(tokens)


def _form_prefix(name: str, rng: random.Random) -> str:
    lower = name.lower()
    if "capsule" in lower:
        return rng.choice(["Cap", "Cap.", "Capsule"])
    if "syrup" in lower or "solution" in lower or "suspension" in lower or "liquid" in lower:
        return rng.choice(["Syp", "Syp.", "Syrup"])
    if "cream" in lower or "ointment" in lower or "gel" in lower:
        return rng.choice(["Apply", "Oint", "Gel"])
    if "drops" in lower:
        return rng.choice(["Drops", "E/D"])
    if "inhaler" in lower:
        return rng.choice(["Inh", "MDI"])
    return rng.choice(["Tab", "Tab.", "Tb"])


def _strip_dosage_form(name: str) -> str:
    return re.sub(
        r"\s+(?:Tablet|Capsule|Syrup|Injection|Cream|Ointment|Gel|Drops|Oral Solution|Oral Liquid|Oral Gel|Suspension|PR|SR|DR|MR|DT)\b",
        "",
        name,
        flags=re.IGNORECASE,
    ).strip()


def _parse_hf_ground_truth(raw_gt: str) -> list[str]:
    """Extract medication strings from Hugging Face Donut XML/JSON ground_truth text."""
    if not raw_gt:
        return []
    text = raw_gt.strip()
    # Try JSON first
    if text.startswith("{") or text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                meds = parsed.get("medications") or parsed.get("medicines") or []
                if isinstance(meds, list):
                    return [str(m) for m in meds if str(m).strip()]
        except json.JSONDecodeError:
            pass

    # Handle single-line Donut <s_ocr> ... medications: - Drug - Timing signature: ... </s>
    med_section_match = re.search(
        r"medications:\s*(.*?)(?:\s+signature:|\s*</s>|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if med_section_match:
        med_body = re.sub(r"<[^>]+>", " ", med_section_match.group(1)).strip()
        # Split on " - " items; combine drug segment + timing segment when paired
        parts = [p.strip(" -") for p in re.split(r"\s+-\s+", med_body) if p.strip(" -")]
        if parts:
            combined: list[str] = []
            for part in parts:
                has_dose = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:mg|ml|mcg|gm|iu|%)\b", part, re.IGNORECASE))
                if combined and not has_dose:
                    combined[-1] = f"{combined[-1]} - {part}"
                else:
                    combined.append(part)
            return combined

    # Parse Donut-style <s_medication> tags
    med_tags = re.findall(r"<s_medication[^>]*>(.*?)</s_medication>", text, flags=re.IGNORECASE | re.DOTALL)
    if med_tags:
        return [re.sub(r"<[^>]+>", " ", m).strip() for m in med_tags if m.strip()]

    # Fallback: extract lines containing dosage units
    lines = []
    for line in text.splitlines():
        stripped = re.sub(r"<[^>]+>", "", line).strip(" -*\t")
        if stripped and re.search(r"\b\d+\s*(?:mg|ml|mcg|gm|tab|cap)\b", stripped, re.IGNORECASE):
            lines.append(stripped)
    return lines


def _extract_schedule_and_duration(text: str, rng: random.Random) -> tuple[str, dict[str, int | float], str, str, int]:
    """Infer schedule, food instruction, and duration from free text or sample realistic Indian shorthand."""
    lower = text.lower()

    # Check explicit 1-0-1 pattern
    m_dash = re.search(r"\b(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\b", text)
    if m_dash:
        vals = [float(x) for x in m_dash.groups()]
        sched = {
            "morning": int(vals[0]) if vals[0].is_integer() else vals[0],
            "afternoon": int(vals[1]) if vals[1].is_integer() else vals[1],
            "night": int(vals[2]) if vals[2].is_integer() else vals[2],
        }
        shorthand_key = m_dash.group(0)
    elif re.search(r"\b(?:every\s*8\s*hours|tds|tid|thrice)\b", lower):
        shorthand_key, sched = "TDS", {"morning": 1, "afternoon": 1, "night": 1}
    elif re.search(r"\b(?:every\s*12\s*hours|twice|bd|bid)\b", lower):
        shorthand_key, sched = "BD", {"morning": 1, "afternoon": 0, "night": 1}
    elif re.search(r"\b(?:once\s*daily|od|daily)\b", lower):
        shorthand_key, sched = "OD", {"morning": 1, "afternoon": 0, "night": 0}
    elif re.search(r"\b(?:bedtime|night|hs)\b", lower):
        shorthand_key, sched = "HS", {"morning": 0, "afternoon": 0, "night": 1}
    elif re.search(r"\b(?:sos|as\s*needed|when\s*needed)\b", lower):
        shorthand_key, sched = "SOS", {"morning": 0, "afternoon": 0, "night": 0}
    else:
        shorthand_key, _, sched = rng.choice(SHORTHAND_SPECS)

    if "before" in lower or re.search(r"\bac\b", lower):
        food_phrase, food_norm = "AC", "before_food"
    elif "with food" in lower or "with meal" in lower:
        food_phrase, food_norm = "with food", "with_food"
    elif "after" in lower or re.search(r"\bpc\b", lower):
        food_phrase, food_norm = "After food", "after_food"
    else:
        food_phrase, food_norm = rng.choice(FOOD_SHORTHANDS)

    m_days = re.search(r"(?:x|for)\s*(\d+)\s*(?:d|days?)\b", lower)
    if m_days:
        duration_days = max(1, min(90, int(m_days.group(1))))
        dur_phrase = m_days.group(0)
    else:
        dur_phrase, duration_days = rng.choice(DURATION_SHORTHANDS)

    return shorthand_key, sched, food_phrase, food_norm, duration_days


def _build_med_entry(
    raw_line: str,
    drug_name: str,
    generic_comp: str,
    strength: str,
    schedule: dict[str, int | float],
    food_instruction: str,
    duration_days: int,
) -> dict[str, Any]:
    return {
        "raw_text": raw_line,
        "drug_name": drug_name,
        "generic_composition": generic_comp,
        "strength": strength,
        "schedule": schedule,
        "food_instruction": food_instruction,
        "duration_days": duration_days,
        "patient_script": build_patient_script(
            drug_name=drug_name,
            schedule=schedule,
            food_instruction=food_instruction,
            duration_days=duration_days,
        ),
    }


def _make_record(
    ocr_lines: list[str],
    med_entries: list[dict[str, Any]],
    source: str,
    stratum: str,
) -> dict[str, str]:
    ocr_block = "\n".join(ocr_lines)
    prompt = f"{PROMPT_PREFIX}{ocr_block}"
    completion = json.dumps({"medications": med_entries}, ensure_ascii=False)
    context = (
        f"source={source}; stratum={stratum}; "
        f"med_count={len(med_entries)}; "
        f"drugs={', '.join(m['drug_name'] for m in med_entries)}"
    )
    return {
        "prompt": prompt,
        "completion": completion,
        "context": context,
    }


def _load_hf_examples(
    catalog: MedicineCatalog,
    rng: random.Random,
    max_samples: int = 400,
) -> list[tuple[str, dict[str, str]]]:
    jsonl_path = HF_PRESCRIPTIONS_DIR / "prescriptions.jsonl"
    if not jsonl_path.exists():
        return []

    examples: list[tuple[str, dict[str, str]]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if len(examples) >= max_samples:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            med_lines = _parse_hf_ground_truth(row.get("ground_truth", ""))
            if not med_lines:
                continue

            ocr_lines: list[str] = []
            med_entries: list[dict[str, Any]] = []
            for raw_line in med_lines[:4]:
                cleaned_name = re.sub(
                    r"\s*\d+(?:\.\d+)?\s*(?:mg|ml|mcg|gm|iu|%)\b.*",
                    "",
                    raw_line,
                    flags=re.IGNORECASE,
                ).strip(" -:")
                strength = extract_strength(raw_line) or "500mg"
                # HF prescriptions already contain canonical generic drug names
                drug_name = cleaned_name.title() if cleaned_name else raw_line
                generic_comp = f"{drug_name} ({strength})" if strength else drug_name

                _, sched, _, food_norm, duration_days = _extract_schedule_and_duration(raw_line, rng)
                noisy_line = inject_ocr_noise(raw_line, rng, prob=0.25)
                ocr_lines.append(noisy_line)
                med_entries.append(
                    _build_med_entry(
                        raw_line=noisy_line,
                        drug_name=drug_name,
                        generic_comp=generic_comp,
                        strength=strength,
                        schedule=sched,
                        food_instruction=food_norm,
                        duration_days=duration_days,
                    )
                )

            if med_entries:
                stratum = "hf_prescriptions"
                examples.append((stratum, _make_record(ocr_lines, med_entries, "hf_prescriptions", stratum)))
    return examples


def _load_bd_examples(
    catalog: MedicineCatalog,
    rng: random.Random,
    max_samples: int = 400,
) -> list[tuple[str, dict[str, str]]]:
    if not BD_HANDWRITTEN_DIR.exists():
        return []
    # Prefer Training/Validation CSVs and avoid Testing CSV leakage when split CSVs exist
    all_csvs = sorted(BD_HANDWRITTEN_DIR.rglob("*.csv"))
    train_csvs = [p for p in all_csvs if "testing" not in p.as_posix().lower()]
    csv_files = train_csvs or all_csvs
    if not csv_files:
        return []

    unique_pairs: dict[tuple[str, str], tuple[str, str]] = {}
    all_rows: list[tuple[str, str]] = []
    for csv_file in csv_files:
        with csv_file.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                med_name = (
                    row.get("MEDICINE_NAME")
                    or row.get("medicine_name")
                    or row.get("name")
                    or ""
                ).strip()
                if not med_name:
                    continue
                generic = (
                    row.get("GENERIC_NAME")
                    or row.get("generic_name")
                    or ""
                ).strip()
                pair = (med_name, generic)
                unique_pairs[(med_name.lower(), generic.lower())] = pair
                all_rows.append(pair)

    if not all_rows:
        return []

    # Sample balanced across unique (medicine, generic) brands up to max_samples
    distinct_list = list(unique_pairs.values())
    rng.shuffle(distinct_list)
    selected_pairs: list[tuple[str, str]] = []
    while len(selected_pairs) < min(max_samples, len(all_rows)):
        for pair in distinct_list:
            selected_pairs.append(pair)
            if len(selected_pairs) >= min(max_samples, len(all_rows)):
                break

    examples: list[tuple[str, dict[str, str]]] = []
    for med_name, generic in selected_pairs:
        record, score = catalog.match(med_name, score_cutoff=75.0)
        generic_agrees = (
            not generic
            or (record is not None and generic.lower().split()[0] in record.generic_composition.lower())
        )
        if record and score >= 0.88 and generic_agrees:
            canon_name = record.name
            generic_comp = record.generic_composition or generic
            strength = record.strength or extract_strength(med_name) or "500mg"
        else:
            canon_name = med_name
            generic_comp = generic
            strength = extract_strength(med_name) or "500mg"

        sh_key, sh_tok, sched = rng.choice(SHORTHAND_SPECS)
        food_tok, food_norm = rng.choice(FOOD_SHORTHANDS)
        dur_tok, duration_days = rng.choice(DURATION_SHORTHANDS)
        raw_line = f"{_form_prefix(canon_name, rng)} {med_name} {sh_tok} {food_tok} {dur_tok}"
        noisy_line = inject_ocr_noise(raw_line, rng, prob=0.45)

        med_entry = _build_med_entry(
            raw_line=noisy_line,
            drug_name=canon_name,
            generic_comp=generic_comp,
            strength=strength,
            schedule=sched,
            food_instruction=food_norm,
            duration_days=duration_days,
        )
        stratum = f"bd_{sh_key}"
        examples.append((stratum, _make_record([noisy_line], [med_entry], "bd_handwritten", stratum)))
    return examples


def _synthesize_indian_examples(
    catalog: MedicineCatalog,
    rng: random.Random,
    target_count: int = 1200,
) -> list[tuple[str, dict[str, str]]]:
    """Synthesize noisy Indian shorthand prescriptions from the medicine catalog."""
    records = [r for r in catalog.records if not r.is_discontinued] or catalog.records
    if not records:
        return []

    examples: list[tuple[str, dict[str, str]]] = []
    # Cap base drug pool so 250k CSVs stay balanced and representative
    pool = records if len(records) <= 2000 else rng.sample(records, 2000)

    for idx in range(target_count):
        # Mix single-drug (~65%) and multi-drug 2-3 item (~35%) prescriptions
        num_meds = 1 if rng.random() < 0.65 else rng.choice((2, 3))
        chosen = rng.sample(pool, min(num_meds, len(pool)))

        ocr_lines: list[str] = []
        med_entries: list[dict[str, Any]] = []
        primary_shorthand = "1-0-1"

        for j, rec in enumerate(chosen):
            sh_key, sh_tok, sched = SHORTHAND_SPECS[(idx + j) % len(SHORTHAND_SPECS)]
            if j == 0:
                primary_shorthand = sh_key
            food_tok, food_norm = rng.choice(FOOD_SHORTHANDS)
            dur_tok, duration_days = rng.choice(DURATION_SHORTHANDS)
            short_brand = _strip_dosage_form(rec.name)
            prefix = _form_prefix(rec.name, rng)
            clean_line = f"{prefix} {short_brand} {sh_tok} {food_tok} {dur_tok}"
            noisy_line = inject_ocr_noise(clean_line, rng, prob=0.55)
            ocr_lines.append(noisy_line)
            med_entries.append(
                _build_med_entry(
                    raw_line=noisy_line,
                    drug_name=rec.name,
                    generic_comp=rec.generic_composition,
                    strength=rec.strength or extract_strength(rec.name) or "500mg",
                    schedule=sched,
                    food_instruction=food_norm,
                    duration_days=duration_days,
                )
            )

        stratum = f"indian_{primary_shorthand}_{'multi' if num_meds > 1 else 'single'}"
        examples.append((stratum, _make_record(ocr_lines, med_entries, "indian_synthetic", stratum)))

    return examples


def stratified_split(
    labeled_examples: list[tuple[str, dict[str, str]]],
    test_ratio: float = TEST_SPLIT_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Perform a deterministic stratified train/test split (seed 42, 10% test)."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
    for stratum, record in labeled_examples:
        buckets[stratum].append(record)

    train_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []

    for stratum in sorted(buckets.keys()):
        group = list(buckets[stratum])
        rng.shuffle(group)
        if len(group) == 1:
            train_rows.extend(group)
            continue
        n_test = max(1, round(len(group) * test_ratio))
        if n_test >= len(group):
            n_test = len(group) - 1
        test_rows.extend(group[:n_test])
        train_rows.extend(group[n_test:])

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_datasets(
    sft_output: Path = SFT_JSONL_PATH,
    test_output: Path = TEST_SPLIT_JSONL_PATH,
    csv_path: Path | None = None,
    synthetic_count: int = 1200,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Build medscript_sft.jsonl (train) and held-out test_split.jsonl (10%, seed=42)."""
    ensure_dirs()
    rng = random.Random(seed)
    active_csv = csv_path or (INDIAN_MEDICINES_CSV if INDIAN_MEDICINES_CSV.exists() else FALLBACK_MEDICINES_CSV)
    catalog = load_medicine_catalog(active_csv)

    hf_examples = _load_hf_examples(catalog, rng)
    bd_examples = _load_bd_examples(catalog, rng)
    synth_examples = _synthesize_indian_examples(catalog, rng, target_count=synthetic_count)

    # Note: ml/data/demo_illegible/ is deliberately NEVER ingested into training or test splits.
    all_examples = hf_examples + bd_examples + synth_examples
    train_rows, test_rows = stratified_split(all_examples, test_ratio=TEST_SPLIT_RATIO, seed=seed)

    _write_jsonl(sft_output, train_rows)
    _write_jsonl(test_output, test_rows)

    return {
        "catalog_csv": str(active_csv),
        "catalog_size": len(catalog.records),
        "hf_examples": len(hf_examples),
        "bd_examples": len(bd_examples),
        "synthetic_examples": len(synth_examples),
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "sft_jsonl": str(sft_output),
        "test_split_jsonl": str(test_output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MedScript SFT JSONL and 10% stratified test split.")
    parser.add_argument("--synthetic-count", type=int, default=1200, help="Number of synthetic Indian Rx rows.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed for synthesis & split.")
    parser.add_argument("--csv-path", type=Path, default=None, help="Optional override path for medicines CSV.")
    args = parser.parse_args()

    summary = prepare_datasets(
        csv_path=args.csv_path,
        synthetic_count=args.synthetic_count,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

