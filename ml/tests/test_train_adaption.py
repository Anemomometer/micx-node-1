"""Mocked tests for Adaption Labs Adaptive Data and AutoScientist pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from ml.train_adaption import run_training_pipeline


def _write_sample_sft(path: Path, n_rows: int = 12) -> None:
    lines = [
        json.dumps(
            {
                "prompt": f"Tab Augmentin 625 Duo 1-0-1 After food x 5d #{i}",
                "completion": json.dumps({"medications": [{"drug_name": "Augmentin 625 Duo Tablet"}]}),
                "context": "source=indian_synthetic; stratum=1-0-1",
            }
        )
        for i in range(n_rows)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_mock_adaption_client() -> MagicMock:
    client = MagicMock()
    client.datasets.upload_file.return_value = SimpleNamespace(dataset_id="ds_123", status="pending")

    status_sequence = [
        SimpleNamespace(dataset_id="ds_123", status="awaiting_input", row_count=12, error_data=None),
        SimpleNamespace(dataset_id="ds_123", status="succeeded", row_count=12, error_data=None),
    ]
    client.datasets.get_status.side_effect = status_sequence

    def adapt_side_effect(dataset_id: str, column_mapping=None, estimate: bool = False):
        if estimate:
            return SimpleNamespace(
                run_id=None,
                dataset_id=None,
                estimated_credits_consumed=2.5,
                estimated_minutes=1.0,
                estimate=True,
            )
        return SimpleNamespace(
            run_id="adapt_run_1",
            dataset_id=dataset_id,
            estimated_credits_consumed=2.5,
            estimated_minutes=1.0,
            estimate=False,
        )

    client.datasets.adapt.side_effect = adapt_side_effect

    client.autoscientist.list_models.return_value = SimpleNamespace(
        models=[
            SimpleNamespace(
                id="Qwen/Qwen3.5-4B",
                display_name="Qwen 3.5 4B",
                api_model_size="4B",
                methods=["sft"],
                training_types=["lora", "full"],
            ),
            SimpleNamespace(
                id="Qwen/Qwen3.5-72B",
                display_name="Qwen 3.5 72B",
                api_model_size="72B",
                methods=["sft"],
                training_types=["lora"],
            ),
        ]
    )

    client.autoscientist.create.return_value = SimpleNamespace(id="as_run_99", status="pending")
    client.autoscientist.wait_for_completion.return_value = SimpleNamespace(
        id="as_run_99",
        dataset_id="ds_123",
        model="Qwen/Qwen3.5-4B",
        status="succeeded",
        best_win_rate=0.84,
        iterations_completed=2,
        max_iterations=3,
        target_win_rate=0.7,
        training_method="instruction",
        best_hyperparams=SimpleNamespace(model_dump=lambda: {"training_type": "lora"}),
        download_available=True,
        error=None,
    )

    stream_ctx = MagicMock()
    stream_resp = MagicMock()
    stream_resp.stream_to_file.side_effect = lambda out_path: Path(out_path).write_bytes(b"fake-tgz-bytes")
    stream_ctx.__enter__.return_value = stream_resp
    stream_ctx.__exit__.return_value = False
    client.autoscientist.with_streaming_response.download.return_value = stream_ctx
    return client


def test_train_dry_run_makes_no_api_calls(tmp_path: Path) -> None:
    sft = tmp_path / "sft.jsonl"
    _write_sample_sft(sft)
    mock_client = _make_mock_adaption_client()

    result = run_training_pipeline(sft_path=sft, dry_run=True, client=mock_client)
    assert result["mode"] == "dry_run"
    assert result["local_rows"] == 12
    mock_client.datasets.upload_file.assert_not_called()
    mock_client.datasets.adapt.assert_not_called()
    mock_client.autoscientist.create.assert_not_called()


def test_train_without_confirm_stops_after_estimate(tmp_path: Path) -> None:
    sft = tmp_path / "sft.jsonl"
    _write_sample_sft(sft)
    mock_client = _make_mock_adaption_client()

    result = run_training_pipeline(sft_path=sft, confirm=False, client=mock_client)
    assert result["mode"] == "estimate_only"
    assert result["estimated_credits_consumed"] == 2.5
    mock_client.datasets.adapt.assert_called_once_with(
        "ds_123",
        column_mapping={"prompt": "prompt", "completion": "completion", "context": ["context"]},
        estimate=True,
    )
    mock_client.autoscientist.create.assert_not_called()


def test_train_with_confirm_executes_adapt_and_downloads_checkpoint(tmp_path: Path) -> None:
    sft = tmp_path / "sft.jsonl"
    _write_sample_sft(sft)
    mock_client = _make_mock_adaption_client()

    run_json = tmp_path / "artifacts" / "adaption_run.json"
    ckpt = tmp_path / "artifacts" / "best-checkpoint.tgz"

    result = run_training_pipeline(
        sft_path=sft,
        confirm=True,
        run_output_path=run_json,
        checkpoint_output_path=ckpt,
        client=mock_client,
    )

    assert result["mode"] == "confirmed"
    assert run_json.exists()
    assert ckpt.exists() and ckpt.read_bytes() == b"fake-tgz-bytes"

    saved_meta = json.loads(run_json.read_text(encoding="utf-8"))
    assert saved_meta["run_id"] == "as_run_99"
    assert saved_meta["best_win_rate"] == 0.84
    assert saved_meta["model"] == "Qwen/Qwen3.5-4B"

    create_kwargs = mock_client.autoscientist.create.call_args.kwargs
    assert create_kwargs["model"] == "Qwen/Qwen3.5-4B"
    assert create_kwargs["hyperparams"] == {"training_type": "lora"}
    assert create_kwargs["augmentation_domain_rows"] == 1000
    assert create_kwargs["augmentation_general_rows"] == 400

