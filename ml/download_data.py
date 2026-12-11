"""Download Hugging Face and Kaggle datasets for MedScript with graceful fallback."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

from ml.config import (
    BD_HANDWRITTEN_DIR,
    DATA_DIR,
    DEMO_ILLEGIBLE_DIR,
    FALLBACK_MEDICINES_CSV,
    HF_PRESCRIPTIONS_DIR,
    INDIAN_MEDICINES_CSV,
    INDIAN_MEDICINES_DIR,
    ensure_dirs,
    load_env,
)

HF_DATASET_ID = "chinmays18/medical-prescription-dataset"
KAGGLE_DATASETS = {
    "bd_handwritten": (
        "mamun1113/doctors-handwritten-prescription-bd-dataset",
        BD_HANDWRITTEN_DIR,
        "training",
    ),
    "indian_medicines": (
        "shudhanshusingh/az-medicine-dataset-of-india",
        INDIAN_MEDICINES_DIR,
        "reference",
    ),
    "demo_illegible": (
        "mehaksingal/illegible-medical-prescription-images-dataset",
        DEMO_ILLEGIBLE_DIR,
        "demo_only",
    ),
}


def has_kaggle_credentials() -> bool:
    """Return True if Kaggle credentials appear configured locally."""
    load_env()
    if os.getenv("KAGGLE_API_TOKEN"):
        return True
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists()


def _copy_tree_contents(src: Path, dst: Path) -> int:
    """Copy downloaded Kaggle dataset files into target directory; return file count."""
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in src.rglob("*"):
        if item.is_file():
            rel = item.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != item.stat().st_size:
                shutil.copy2(item, target)
            copied += 1
    return copied


def download_hf_prescriptions(
    output_dir: Path = HF_PRESCRIPTIONS_DIR,
    save_images: bool = False,
) -> dict[str, Any]:
    """Pull chinmays18/medical-prescription-dataset from Hugging Face (no auth required)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "prescriptions.jsonl"

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        return {"status": "error", "error": f"huggingface_hub package unavailable: {exc}"}

    patterns = ["*/annotations/*.json"]
    if save_images:
        patterns.append("*/images/*.png")

    try:
        snapshot_download(
            repo_id=HF_DATASET_ID,
            repo_type="dataset",
            local_dir=str(output_dir),
            allow_patterns=patterns,
        )
    except Exception as exc:  # noqa: BLE001 - network/hub failures degrade gracefully
        return {"status": "failed", "dataset": HF_DATASET_ID, "error": str(exc)}

    row_count = 0
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for split_name in ("train", "val", "test"):
            ann_dir = output_dir / split_name / "annotations"
            if not ann_dir.exists():
                continue
            for idx, ann_file in enumerate(sorted(ann_dir.glob("*.json"))):
                payload = json.loads(ann_file.read_text(encoding="utf-8"))
                record: dict[str, Any] = {
                    "split": split_name,
                    "index": idx,
                    "file": ann_file.name,
                    "ground_truth": payload.get("ground_truth", ""),
                }
                if save_images:
                    img_candidate = output_dir / split_name / "images" / f"{ann_file.stem}.png"
                    if img_candidate.exists():
                        record["image_path"] = str(img_candidate)
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                row_count += 1

    return {
        "status": "downloaded",
        "dataset": HF_DATASET_ID,
        "rows": row_count,
        "output_jsonl": str(jsonl_path),
    }


def download_kaggle_dataset(
    handle: str,
    target_dir: Path,
    role: str,
) -> dict[str, Any]:
    """Download a Kaggle dataset via kagglehub, falling back gracefully on missing auth/errors."""
    target_dir.mkdir(parents=True, exist_ok=True)

    # Reuse already-materialized local files if present
    existing_files = [p for p in target_dir.rglob("*") if p.is_file()]
    if existing_files:
        return {
            "status": "cached_local",
            "dataset": handle,
            "role": role,
            "target_dir": str(target_dir),
            "files": len(existing_files),
        }

    try:
        import kagglehub
    except ImportError as exc:
        return {
            "status": "skipped",
            "dataset": handle,
            "role": role,
            "reason": f"kagglehub not installed: {exc}",
        }

    try:
        cached_path = Path(kagglehub.dataset_download(handle))
        copied = _copy_tree_contents(cached_path, target_dir)
        return {
            "status": "downloaded",
            "dataset": handle,
            "role": role,
            "target_dir": str(target_dir),
            "files": copied,
        }
    except Exception as exc:  # noqa: BLE001 - handle missing Kaggle creds or offline mode
        hint = (
            "Configure ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY."
            if not has_kaggle_credentials()
            else "Check Kaggle API access or network connectivity."
        )
        return {
            "status": "fallback",
            "dataset": handle,
            "role": role,
            "target_dir": str(target_dir),
            "error": str(exc),
            "hint": hint,
        }


def download_all(
    skip_hf: bool = False,
    skip_kaggle: bool = False,
    save_hf_images: bool = False,
) -> dict[str, Any]:
    """Download all configured datasets and verify Indian medicine fallback availability."""
    ensure_dirs()
    load_env()
    manifest: dict[str, Any] = {
        "hf_prescriptions": {"status": "skipped"} if skip_hf else download_hf_prescriptions(save_images=save_hf_images),
        "kaggle": {},
        "indian_medicines_active_csv": None,
    }

    for key, (handle, target_dir, role) in KAGGLE_DATASETS.items():
        if skip_kaggle:
            manifest["kaggle"][key] = {"status": "skipped", "dataset": handle, "role": role}
        else:
            manifest["kaggle"][key] = download_kaggle_dataset(handle, target_dir, role)

    if INDIAN_MEDICINES_CSV.exists():
        manifest["indian_medicines_active_csv"] = str(INDIAN_MEDICINES_CSV)
    elif FALLBACK_MEDICINES_CSV.exists():
        manifest["indian_medicines_active_csv"] = str(FALLBACK_MEDICINES_CSV)

    manifest_path = DATA_DIR / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MedScript datasets from Hugging Face and Kaggle.")
    parser.add_argument("--skip-hf", action="store_true", help="Skip Hugging Face prescription download.")
    parser.add_argument("--skip-kaggle", action="store_true", help="Skip Kaggle dataset downloads.")
    parser.add_argument(
        "--save-hf-images",
        action="store_true",
        help="Also extract prescription PNG images from Hugging Face dataset.",
    )
    args = parser.parse_args()

    manifest = download_all(
        skip_hf=args.skip_hf,
        skip_kaggle=args.skip_kaggle,
        save_hf_images=args.save_hf_images,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

