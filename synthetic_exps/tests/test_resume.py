"""CPU resume check for the LSTM trainer. Skips if the model stack cannot import."""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def _close(a, b):
    if abs(a - b) > 1e-5 + 1e-5 * abs(b):
        raise AssertionError(f"{a} != {b}")


def _argv(out, stop_after):
    return [
        "--model", "lstm",
        "--seed", "1",
        "--output_dir", out,
        "--device", "cpu",
        "--layers", "1",
        "--hidden_size", "32",
        "--dropout", "0",
        "--epochs", "1",
        "--steps", "6",
        "--warmup_steps", "1",
        "--lr", "1e-3",
        "--weight_decay", "0",
        "--train_batch_size", "2",
        "--eval_batch_size", "2",
        "--eval_num_batches", "1",
        "--min_train_len", "4",
        "--max_train_len", "4",
        "--context_len", "32",
        "--eval_every", "2",
        "--ar_every", "2",
        "--grad_clip", "1",
        "--stop_after", str(stop_after),
    ]


def _losses(path):
    rows = []
    with open(os.path.join(path, "train_log.jsonl")) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def test_interrupted_run_matches_a_straight_run(tmp_path=None):
    try:
        import torch
        import run_train
    except Exception as exc:
        try:
            import pytest
            pytest.skip(f"trainer import failed: {exc}")
        except ImportError:
            raise AssertionError(f"trainer import failed: {exc}") from exc

    if tmp_path is None:
        tmp_path = Path(tempfile.mkdtemp())
    torch.set_num_threads(1)
    interrupted = tmp_path / "stop"
    straight = tmp_path / "full"
    run_train.main(_argv(str(interrupted), stop_after=3))
    assert not (interrupted / "DONE").exists()
    status = json.loads((interrupted / "status.json").read_text())
    assert status["step"] == 3

    run_train.main(_argv(str(interrupted), stop_after=0))
    run_train.main(_argv(str(straight), stop_after=0))

    left = _losses(interrupted)
    right = _losses(straight)
    assert [r["step"] for r in left] == [1, 2, 3, 4, 5, 6]
    assert [r["step"] for r in right] == [1, 2, 3, 4, 5, 6]
    for a, b in zip(left, right):
        _close(a["loss"], b["loss"])
        assert a["examples"] == b["examples"]
        assert a["supervised_tokens"] == b["supervised_tokens"]
    assert (interrupted / "DONE").exists()
    # Exactly total_steps updates. The authors' loop runs one extra step.
    assert json.loads((interrupted / "DONE").read_text())["step"] == 6
    assert any(r["mode"] == "greedy" for r in map(json.loads, (interrupted / "eval_log.jsonl").read_text().splitlines()))
    assert any(r["mode"] == "teacher_forced" for r in map(json.loads, (interrupted / "eval_log.jsonl").read_text().splitlines()))
