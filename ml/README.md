# MedScript ML Pipeline (`ml/`)

End-to-end dataset ingestion, Adaption Labs (`Adaptive Data` + `AutoScientist`) training, RapidFuzz Indian drug normalization, pharmacist safety gating, evaluation, and ElevenLabs (`eleven_v4`) multilingual patient audio narration.

## Setup

```powershell
python -m venv ml\.venv
ml\.venv\Scripts\pip.exe install -r ml\requirements.txt
copy ml\.env.example .env
```

Fill in `ADAPTION_API_KEY` and `ELEVENLABS_API_KEY` in `.env` (and optional Kaggle credentials if downloading Kaggle datasets).

## Pipeline Usage

1. **Download datasets** (Hugging Face + optional Kaggle with local 300-drug fallback):
   ```powershell
   ml\.venv\Scripts\python.exe -m ml.download_data
   ```
2. **Prepare SFT training JSONL + stratified 10% held-out test split (seed 42)**:
   ```powershell
   ml\.venv\Scripts\python.exe -m ml.prepare_adaption_data
   ```
3. **Check Adaptive Data credit estimate (no credits spent without `--confirm`)**:
   ```powershell
   ml\.venv\Scripts\python.exe -m ml.train_adaption --dry-run
   ml\.venv\Scripts\python.exe -m ml.train_adaption
   ```
4. **Run Adaptive Data + AutoScientist training & download best checkpoint**:
   ```powershell
   ml\.venv\Scripts\python.exe -m ml.train_adaption --confirm
   ```
5. **Evaluate on held-out `ml/data/test_split.jsonl`**:
   ```powershell
   ml\.venv\Scripts\python.exe -m ml.evaluate
   # With Gemini + Trained LoRA Hybrid mode:
   ml\.venv\Scripts\python.exe -m ml.evaluate --mode hybrid --max-rows 50
   ```
6. **Run unified inference + Gemini Vision/Hybrid + safety gate + ElevenLabs audio (`en`, `hi`, `ta`)**:
   ```powershell
   ml\.venv\Scripts\python.exe -m ml.infer "Tab Augmentin 625 Duo 1-0-1 After food x 5d" --language en
   # Image prescription using Gemini Vision + Trained LoRA + RapidFuzz:
   ml\.venv\Scripts\python.exe -m ml.infer ml\data\demo_illegible\data\30.jpg --language en --mode hybrid
   ```

## Local GPU LoRA Serving (Optional for `best-checkpoint.tgz`)

To run the fine-tuned `Qwen/Qwen3.5-4B` LoRA adapter (`ml\artifacts\best-checkpoint.tgz`) locally on your RTX GPU alongside Gemini:
```powershell
ml\.venv\Scripts\pip.exe install -r ml\requirements-gpu.txt
```
Or point `LOCAL_ADAPTION_VLLM_URL` in `.env` to a running OpenAI-compatible vLLM endpoint. When `GEMINI_API_KEY` is set without local GPU deps, `--mode auto` / `--mode hybrid` automatically runs **Gemini Multimodal OCR + RapidFuzz catalog grounding + Safety Gate**.

## Tests (Zero External API Credits Used)

```powershell
ml\.venv\Scripts\pytest.exe ml\tests -v
```

