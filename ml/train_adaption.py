"""Adaption Labs Adaptive Data optimization and AutoScientist fine-tuning pipeline."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.config import (
    ADAPTION_RUN_JSON,
    CHECKPOINT_TGZ_PATH,
    SFT_JSONL_PATH,
    ensure_dirs,
    get_adaption_api_key,
    load_env,
)

COLUMN_MAPPING = {
    "prompt": "prompt",
    "completion": "completion",
    "context": ["context"],
}

SMALL_DATASET_ROW_THRESHOLD = 1500
DEFAULT_AUGMENTATION_DOMAIN_ROWS = 1000
DEFAULT_AUGMENTATION_GENERAL_ROWS = 400


def _parse_model_size_billions(size_label: str | None) -> float | None:
    """Parse parameter size labels like '0.8B', '4B', '8B', '700M' into billions."""
    if not size_label:
        return None
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*([BMbm])\s*$", size_label)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    return val / 1000.0 if unit == "M" else val


def select_lightweight_model(
    client: Any,
    preferred_model: str | None = None,
    max_params_b: float = 10.0,
) -> tuple[str | None, bool]:
    """Select an eligible <10B model and return (model_id, supports_lora)."""
    load_env()
    explicit = preferred_model or os.getenv("ADAPTION_TARGET_MODEL", "").strip()
    if explicit:
        return explicit, True

    try:
        catalog = client.autoscientist.list_models()
    except Exception:  # noqa: BLE001 - fall back to platform default selection
        return None, False

    candidates: list[tuple[float, str, bool]] = []
    for model in getattr(catalog, "models", []) or []:
        size_b = _parse_model_size_billions(getattr(model, "api_model_size", None))
        methods = [str(m).lower() for m in (getattr(model, "methods", None) or [])]
        training_types = [str(t).lower() for t in (getattr(model, "training_types", None) or [])]
        if methods and "sft" not in methods and "instruction" not in methods:
            continue
        if size_b is not None and size_b < max_params_b:
            candidates.append((size_b, model.id, "lora" in training_types))

    if not candidates:
        return None, False

    # Prefer instruct 3B-9B models over Base/PT/tiny models while staying under 10B
    def _rank(item: tuple[float, str, bool]) -> tuple[int, int, float]:
        size_b, model_id, _ = item
        is_base_or_pt = 1 if ("-base" in model_id.lower() or "-pt" in model_id.lower()) else 0
        in_sweet_spot = 0 if 3.0 <= size_b <= 9.5 else 1
        return (is_base_or_pt, in_sweet_spot, size_b)

    candidates.sort(key=_rank)
    _, best_id, supports_lora = candidates[0]
    return best_id, supports_lora


def _is_transient_network_error(exc: Exception) -> bool:
    """Return True for transient DNS/socket/HTTP timeout/5xx errors during polling."""
    if isinstance(exc, (OSError, TimeoutError)):
        return True
    name = type(exc).__name__
    if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "ReadTimeout", "RemoteProtocolError"}:
        return True
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and status_code in {429, 502, 503, 504}


def poll_dataset_ready(
    client: Any,
    dataset_id: str,
    poll_interval: float = 15.0,
    timeout_seconds: float = 7200.0,
    require_succeeded: bool = False,
) -> Any:
    """Poll client.datasets.get_status(dataset_id) until row_count (and optional succeeded) is ready."""
    deadline = time.monotonic() + timeout_seconds
    last_log = 0.0
    while True:
        try:
            status_resp = client.datasets.get_status(dataset_id)
        except Exception as exc:  # noqa: BLE001
            if _is_transient_network_error(exc) and time.monotonic() < deadline:
                print(f"[adaption] transient poll error ({type(exc).__name__}); retrying...", flush=True)
                time.sleep(min(poll_interval, 15.0))
                continue
            raise

        status_val = getattr(status_resp, "status", None)
        row_count = getattr(status_resp, "row_count", None)
        progress = getattr(status_resp, "progress", None)
        pct = getattr(progress, "percent", None) if progress is not None else None

        if status_val == "failed":
            err = getattr(status_resp, "error_data", None)
            raise RuntimeError(f"Dataset {dataset_id} processing failed: {err}")

        if require_succeeded:
            if status_val == "succeeded" and row_count is not None:
                return status_resp
        else:
            if row_count is not None and status_val in {"awaiting_input", "succeeded"}:
                return status_resp

        now = time.monotonic()
        if now - last_log >= 30.0:
            print(
                f"[adaption] dataset={dataset_id} status={status_val} row_count={row_count} progress={pct}%",
                flush=True,
            )
            last_log = now

        if now >= deadline:
            raise TimeoutError(f"Timed out waiting for dataset {dataset_id} (last status={status_val}).")
        time.sleep(poll_interval)


def wait_autoscientist_resilient(
    client: Any,
    run_id: str,
    timeout_seconds: float = 14400.0,
) -> Any:
    """Wait for AutoScientist completion while surviving transient DNS/connection glitches."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return client.autoscientist.wait_for_completion(run_id)
        except Exception as exc:  # noqa: BLE001
            if _is_transient_network_error(exc) and time.monotonic() < deadline:
                print(
                    f"[autoscientist] transient poll error ({type(exc).__name__}); resuming wait for {run_id}...",
                    flush=True,
                )
                time.sleep(20.0)
                continue
            raise


def _count_jsonl_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def run_training_pipeline(
    sft_path: Path = SFT_JSONL_PATH,
    confirm: bool = False,
    dry_run: bool = False,
    dataset_id: str | None = None,
    model: str | None = None,
    use_lora: bool = True,
    augmentation_domain_rows: int | None = None,
    augmentation_general_rows: int | None = None,
    max_iterations: int | None = None,
    target_win_rate: float | None = None,
    run_output_path: Path = ADAPTION_RUN_JSON,
    checkpoint_output_path: Path = CHECKPOINT_TGZ_PATH,
    client: Any | None = None,
) -> dict[str, Any]:
    """Upload SFT JSONL, estimate credits via Adaptive Data, and (with --confirm) train & download."""
    ensure_dirs()
    if not sft_path.exists():
        raise FileNotFoundError(
            f"Training file not found at {sft_path}. Run ml/prepare_adaption_data.py first."
        )

    local_rows = _count_jsonl_rows(sft_path)
    if dry_run:
        return {
            "mode": "dry_run",
            "sft_path": str(sft_path),
            "local_rows": local_rows,
            "confirm": confirm,
            "column_mapping": COLUMN_MAPPING,
            "message": "Dry-run complete; no Adaption API calls were made.",
        }

    if client is None:
        api_key = get_adaption_api_key()
        if not api_key:
            raise ValueError(
                "ADAPTION_API_KEY is not set. Add it to .env or environment, or pass --dry-run."
            )
        from adaption import Adaption

        client = Adaption(api_key=api_key)

    # 1. Upload dataset (or reuse existing dataset_id) and wait for row_count
    if not dataset_id:
        upload_resp = client.datasets.upload_file(str(sft_path))
        dataset_id = upload_resp.dataset_id

    status_resp = poll_dataset_ready(client, dataset_id, require_succeeded=False)
    row_count = int(status_resp.row_count or local_rows)
    current_status = getattr(status_resp, "status", None)

    # 2. Adaptive Data credit estimation (never spends credits; skip if dataset already adapted)
    if current_status == "succeeded":
        est_credits = 0.0
        est_minutes = 0.0
    else:
        estimate_resp = client.datasets.adapt(
            dataset_id,
            column_mapping=COLUMN_MAPPING,
            estimate=True,
        )
        est_credits = float(getattr(estimate_resp, "estimated_credits_consumed", 0.0))
        est_minutes = float(getattr(estimate_resp, "estimated_minutes", 0.0))

    summary: dict[str, Any] = {
        "mode": "confirmed" if confirm else "estimate_only",
        "dataset_id": dataset_id,
        "row_count": row_count,
        "estimated_credits_consumed": est_credits,
        "estimated_minutes": est_minutes,
        "column_mapping": COLUMN_MAPPING,
    }

    if not confirm:
        summary["message"] = (
            "Estimate complete. No paid adapt() or autoscientist.create() run was launched. "
            f"Re-run with --confirm --dataset-id {dataset_id} to execute."
        )
        return summary

    # 3. Execute Adaptive Data optimization (skip if already adapted/succeeded)
    prior_adapt_run_id = None
    if run_output_path.exists():
        try:
            prior = json.loads(run_output_path.read_text(encoding="utf-8"))
            if prior.get("dataset_id") == dataset_id:
                prior_adapt_run_id = prior.get("adapt_run_id")
                if est_credits == 0.0 and isinstance(prior.get("estimated_credits_consumed"), (int, float)):
                    est_credits = float(prior["estimated_credits_consumed"])
        except (json.JSONDecodeError, OSError):
            pass

    if current_status == "succeeded":
        adapt_run_id = prior_adapt_run_id
        print(f"[adaption] dataset={dataset_id} already succeeded; launching AutoScientist.", flush=True)
    else:
        adapt_resp = client.datasets.adapt(
            dataset_id,
            column_mapping=COLUMN_MAPPING,
            estimate=False,
        )
        adapt_run_id = getattr(adapt_resp, "run_id", None)
        print(
            f"[adaption] started adapt run_id={adapt_run_id} est_credits={est_credits} est_minutes={est_minutes}",
            flush=True,
        )
        run_output_path.parent.mkdir(parents=True, exist_ok=True)
        run_output_path.write_text(
            json.dumps(
                {
                    "dataset_id": dataset_id,
                    "adapt_run_id": adapt_run_id,
                    "status": "adapting_dataset",
                    "estimated_credits_consumed": est_credits,
                    "estimated_minutes": est_minutes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        poll_dataset_ready(
            client,
            dataset_id,
            timeout_seconds=max(7200.0, est_minutes * 120.0),
            require_succeeded=True,
        )

    # 4. Select <10B model and optional data augmentation for small datasets
    resolved_model, supports_lora = select_lightweight_model(client, preferred_model=model)
    create_kwargs: dict[str, Any] = {
        "dataset_id": dataset_id,
        "training_method": "instruction",
        "idempotency_key": f"medscript-{dataset_id}-{(resolved_model or 'auto').replace('/', '-')}",
    }
    if resolved_model:
        create_kwargs["model"] = resolved_model
    if use_lora and supports_lora:
        create_kwargs["hyperparams"] = {"training_type": "lora"}

    dom_rows = (
        augmentation_domain_rows
        if augmentation_domain_rows is not None
        else (DEFAULT_AUGMENTATION_DOMAIN_ROWS if row_count < SMALL_DATASET_ROW_THRESHOLD else 0)
    )
    gen_rows = (
        augmentation_general_rows
        if augmentation_general_rows is not None
        else (DEFAULT_AUGMENTATION_GENERAL_ROWS if row_count < SMALL_DATASET_ROW_THRESHOLD else 0)
    )
    if dom_rows > 0:
        create_kwargs["augmentation_domain_rows"] = dom_rows
    if gen_rows > 0:
        create_kwargs["augmentation_general_rows"] = gen_rows
    if max_iterations is not None:
        create_kwargs["max_iterations"] = max_iterations
    if target_win_rate is not None:
        create_kwargs["target_win_rate"] = target_win_rate

    run = client.autoscientist.create(**create_kwargs)
    print(f"[autoscientist] started run_id={run.id} model={resolved_model}", flush=True)
    run_output_path.parent.mkdir(parents=True, exist_ok=True)
    run_output_path.write_text(
        json.dumps(
            {
                "run_id": run.id,
                "adapt_run_id": adapt_run_id,
                "dataset_id": dataset_id,
                "model": resolved_model,
                "status": getattr(run, "status", "running"),
                "estimated_credits_consumed": est_credits,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    completed_run = wait_autoscientist_resilient(client, run.id)

    if getattr(completed_run, "status", None) != "succeeded":
        raise RuntimeError(
            f"AutoScientist run {completed_run.id} ended with status={completed_run.status}: "
            f"{getattr(completed_run, 'error', None)}"
        )

    best_hp = getattr(completed_run, "best_hyperparams", None)
    best_hp_dict = best_hp.model_dump() if hasattr(best_hp, "model_dump") else best_hp

    run_metadata = {
        "run_id": completed_run.id,
        "adapt_run_id": adapt_run_id,
        "dataset_id": getattr(completed_run, "dataset_id", dataset_id),
        "model": getattr(completed_run, "model", resolved_model),
        "status": completed_run.status,
        "best_win_rate": getattr(completed_run, "best_win_rate", None),
        "iterations_completed": getattr(completed_run, "iterations_completed", None),
        "max_iterations": getattr(completed_run, "max_iterations", None),
        "target_win_rate": getattr(completed_run, "target_win_rate", None),
        "training_method": getattr(completed_run, "training_method", "instruction"),
        "best_hyperparams": best_hp_dict,
        "download_available": bool(getattr(completed_run, "download_available", False)),
        "estimated_credits_consumed": est_credits,
        "checkpoint_path": str(checkpoint_output_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    run_output_path.parent.mkdir(parents=True, exist_ok=True)
    run_output_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    # 5. Stream-download the best checkpoint archive
    if not getattr(completed_run, "download_available", False):
        raise RuntimeError(f"AutoScientist run {completed_run.id} succeeded, but download_available=False.")

    checkpoint_output_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        try:
            with client.autoscientist.with_streaming_response.download(completed_run.id) as stream_resp:
                stream_resp.stream_to_file(str(checkpoint_output_path))
            break
        except Exception as exc:  # noqa: BLE001
            if _is_transient_network_error(exc) and attempt < 3:
                print(f"[autoscientist] transient download error ({type(exc).__name__}); retry {attempt}/3...", flush=True)
                time.sleep(10.0)
                continue
            raise

    summary["adaption_run"] = run_metadata
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize MedScript SFT data and train via Adaption AutoScientist.")
    parser.add_argument("--sft-path", type=Path, default=SFT_JSONL_PATH, help="Path to medscript_sft.jsonl")
    parser.add_argument("--dataset-id", type=str, default=None, help="Reuse an already uploaded dataset ID.")
    parser.add_argument("--model", type=str, default=None, help="Explicit <10B model ID override.")
    parser.add_argument(
        "--no-lora",
        action="store_true",
        help="Let AutoScientist pick training strategy instead of requesting LoRA.",
    )
    parser.add_argument("--augmentation-domain-rows", type=int, default=None)
    parser.add_argument("--augmentation-general-rows", type=int, default=None)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--target-win-rate", type=float, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate local dataset and print planned pipeline without making any API calls.",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Required to run paid datasets.adapt() and autoscientist.create() calls.",
    )
    args = parser.parse_args()

    result = run_training_pipeline(
        sft_path=args.sft_path,
        confirm=args.confirm,
        dry_run=args.dry_run,
        dataset_id=args.dataset_id,
        model=args.model,
        use_lora=not args.no_lora,
        augmentation_domain_rows=args.augmentation_domain_rows,
        augmentation_general_rows=args.augmentation_general_rows,
        max_iterations=args.max_iterations,
        target_win_rate=args.target_win_rate,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

