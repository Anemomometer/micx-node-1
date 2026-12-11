"""Local LoRA runtime for Adaption AutoScientist checkpoints (best-checkpoint.tgz)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import httpx

from ml.config import (
    ADAPTION_RUN_JSON,
    CHECKPOINT_EXTRACT_DIR,
    CHECKPOINT_TGZ_PATH,
    get_local_vllm_url,
)
from ml.prepare_adaption_data import PROMPT_PREFIX


class CheckpointUnavailableError(RuntimeError):
    """Raised when the trained LoRA checkpoint or local inference runtime is unavailable."""


def extract_json_payload(text: str) -> dict[str, Any]:
    """Parse JSON from model generation output, stripping markdown code fences if present."""
    cleaned = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Model JSON output must be an object.")
    return parsed


def extract_checkpoint(
    tgz_path: Path = CHECKPOINT_TGZ_PATH,
    extract_dir: Path = CHECKPOINT_EXTRACT_DIR,
) -> Path:
    """Extract Adaption's zstd- or gzip-compressed best-checkpoint.tgz archive idempotently."""
    adapter_cfg = extract_dir / "adapter_config.json"
    if adapter_cfg.exists():
        return extract_dir

    if not tgz_path.exists():
        parts_dir = tgz_path.parent / "checkpoint_parts"
        part_files = sorted(parts_dir.glob(f"{tgz_path.name}.part*")) if parts_dir.exists() else []
        if part_files:
            tgz_path.parent.mkdir(parents=True, exist_ok=True)
            with tgz_path.open("wb") as out_fh:
                for part in part_files:
                    out_fh.write(part.read_bytes())
        else:
            raise CheckpointUnavailableError(f"Trained checkpoint not found at {tgz_path}.")

    extract_dir.mkdir(parents=True, exist_ok=True)
    with tgz_path.open("rb") as fh:
        header = fh.read(4)

    # Zstandard magic bytes: 28 b5 2f fd
    if header == b"\x28\xb5\x2f\xfd":
        tar_bin = shutil.which("tar")
        if tar_bin:
            subprocess.run(
                [tar_bin, "--zstd", "-xf", str(tgz_path), "-C", str(extract_dir)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            return extract_dir
        try:
            import zstandard  # type: ignore[import-not-found]
        except ImportError as exc:
            raise CheckpointUnavailableError(
                "Checkpoint is zstd-compressed and neither 'tar --zstd' nor 'zstandard' package is available."
            ) from exc
        with tgz_path.open("rb") as fh:
            dctx = zstandard.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                with tarfile.open(fileobj=reader, mode="r|") as tf:
                    tf.extractall(extract_dir, filter="data")
        return extract_dir

    with tarfile.open(tgz_path, mode="r:*") as tf:
        tf.extractall(extract_dir, filter="data")
    return extract_dir


def read_checkpoint_metadata(
    extract_dir: Path = CHECKPOINT_EXTRACT_DIR,
    run_json: Path = ADAPTION_RUN_JSON,
) -> dict[str, Any]:
    """Read base_model_name_or_path and LoRA config from extracted checkpoint + adaption_run.json."""
    meta: dict[str, Any] = {}
    if run_json.exists():
        try:
            meta.update(json.loads(run_json.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass

    cfg_path = extract_dir / "adapter_config.json"
    if cfg_path.exists():
        adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        meta["adapter_config"] = adapter_cfg
        meta.setdefault("model", adapter_cfg.get("base_model_name_or_path"))
    return meta


class TrainedLoraPredictor:
    """Runs inference using the Adaption-trained LoRA checkpoint via vLLM or local PEFT."""

    def __init__(
        self,
        checkpoint_tgz: Path = CHECKPOINT_TGZ_PATH,
        extract_dir: Path = CHECKPOINT_EXTRACT_DIR,
        vllm_url: str | None = None,
        base_model: str | None = None,
        max_new_tokens: int = 768,
    ) -> None:
        self.checkpoint_tgz = checkpoint_tgz
        self.extract_dir = extract_dir
        self.vllm_url = (vllm_url or get_local_vllm_url()).rstrip("/")
        self.base_model = base_model
        self.max_new_tokens = max_new_tokens
        self._model: Any = None
        self._tokenizer: Any = None

    def is_ready(self) -> bool:
        """Return True if a local vLLM endpoint is set or local PEFT/transformers stack + checkpoint exist."""
        if self.vllm_url:
            return True
        if not (self.checkpoint_tgz.exists() or (self.extract_dir / "adapter_config.json").exists()):
            return False
        try:
            import peft  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401

            return True
        except ImportError:
            return False

    def _ensure_local_peft_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise CheckpointUnavailableError(
                "Local PEFT inference requires 'torch', 'transformers', and 'peft' "
                "(install ml/requirements-gpu.txt) or set LOCAL_ADAPTION_VLLM_URL."
            ) from exc

        ckpt_dir = extract_checkpoint(self.checkpoint_tgz, self.extract_dir)
        meta = read_checkpoint_metadata(ckpt_dir)
        model_name = self.base_model or meta.get("model") or "Qwen/Qwen3.5-4B"

        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
        load_kwargs: dict[str, Any] = {"device_map": "auto"}
        if torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
            except ImportError:
                load_kwargs["torch_dtype"] = torch.float16
        else:
            load_kwargs["torch_dtype"] = torch.float32

        base = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        self._model = PeftModel.from_pretrained(base, str(ckpt_dir))
        self._model.eval()
        self._tokenizer = tokenizer

    def _predict_via_vllm(self, ocr_text: str) -> dict[str, Any]:
        meta = read_checkpoint_metadata(self.extract_dir)
        served_model = self.base_model or meta.get("model") or "medscript-lora"
        prompt = f"{PROMPT_PREFIX}{ocr_text}"
        resp = httpx.post(
            f"{self.vllm_url}/chat/completions",
            json={
                "model": served_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": self.max_new_tokens,
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return extract_json_payload(content)

    def predict(self, ocr_text: str) -> dict[str, Any]:
        """Parse prescription OCR text into structured JSON using the trained Adaption LoRA model."""
        if self.vllm_url:
            return self._predict_via_vllm(ocr_text)

        self._ensure_local_peft_loaded()
        import torch

        prompt = f"{PROMPT_PREFIX}{ocr_text}"
        if hasattr(self._tokenizer, "apply_chat_template"):
            rendered = self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            rendered = prompt

        inputs = self._tokenizer(rendered, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        decoded = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
        return extract_json_payload(decoded)
