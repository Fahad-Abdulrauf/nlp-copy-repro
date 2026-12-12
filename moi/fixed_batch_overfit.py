#!/usr/bin/env python3
"""Debug whether the Mamba copy-training path can memorize one packed batch.

This is a diagnostic, not a paper result. It samples one batch using the
repository's CopyDataset and reuses that exact batch for every optimizer step.
"""
import argparse
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW

REPO = Path(__file__).resolve().parents[1]
SYNTHETIC = REPO / "synthetic_exps"
sys.path.insert(0, str(SYNTHETIC))

import copy_metrics as C
from data_utils import get_tokenizer, get_train_dataset
from model_utils import get_model
from test_utils import get_score
from train_utils import ce_loss

STOP = False


def on_signal(_signum, _frame):
    global STOP
    STOP = True


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--state_dim", type=int, default=32)
    p.add_argument("--layers", type=int, default=24)
    p.add_argument("--hidden_size", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--context_len", type=int, default=620)
    p.add_argument("--min_train_len", type=int, default=1)
    p.add_argument("--max_train_len", type=int, default=300)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--checkpoint_every", type=int, default=50)
    return p.parse_args()


def write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def save_checkpoint(path, model, optimizer, batch, step, args):
    tmp = str(path) + ".tmp"
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "batch": {k: v.cpu() if torch.is_tensor(v) else v for k, v in batch.items()},
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "args": vars(args),
    }, tmp)
    os.replace(tmp, path)


def fixed_batch_metrics(args, tokenizer, model, batch, device):
    x = batch["input_ids"].to(device)
    model.eval()
    with torch.no_grad():
        out = model(x)
        logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, tuple) else out)
        pred = torch.argmax(logits, dim=-1)
        scores = [get_score(args, tokenizer, x, pred, i) for i in range(x.size(0))]
    model.train()
    return float(np.mean([s[0] for s in scores])), float(np.mean([s[1] for s in scores]))


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this diagnostic")
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = outdir / "checkpoint.pt"
    config_path = outdir / "config.json"
    log_path = outdir / "train_log.jsonl"
    device = torch.device("cuda")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_args = argparse.Namespace(
        vocab_size=26, n_gram=0, length_answer=0, train_task="copy",
        context_len=args.context_len, min_train_len=args.min_train_len,
        max_train_len=args.max_train_len, train_batch_size=args.batch_size,
        model="mamba", state_dim=args.state_dim, layers=args.layers,
        hidden_size=args.hidden_size, dropout=0.65, eval_task="copy",
    )
    tokenizer, to_token, _ = get_tokenizer(data_args)
    model = get_model(data_args, tokenizer).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    step = 0
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt["args"] != vars(args):
            raise SystemExit("Saved checkpoint arguments differ; use a new output directory")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        batch = ckpt["batch"]
        step = int(ckpt["step"])
        torch.set_rng_state(ckpt["torch_rng"])
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        random.setstate(ckpt["python_rng"])
        print(f"resumed step {step}", flush=True)
    else:
        batch = get_train_dataset(data_args, tokenizer)[0]
        config = {
            "purpose": "fixed-batch overfit diagnostic; not a paper result",
            "args": vars(args),
            "task_args": vars(data_args),
            "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "individual_examples_in_fixed_batch": C.count_complete_examples(
                batch["input_ids"], batch["mask"], to_token["."]
            ),
            "torch": torch.__version__,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        write_json(config_path, config)
        with open(log_path, "w") as f:
            pass
        print(f"fixed batch has {config['individual_examples_in_fixed_batch']} complete examples", flush=True)

    args.eval_task = "copy"
    args.n_gram = 0
    signal.signal(signal.SIGUSR1, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    start = time.time()
    model.train()

    while step < args.steps and not STOP:
        step += 1
        for group in optimizer.param_groups:
            if step <= args.warmup_steps:
                scale = step / max(1, args.warmup_steps)
            else:
                scale = max(0.0, (args.steps - step) / max(1, args.steps - args.warmup_steps))
            group["lr"] = args.lr * scale

        optimizer.zero_grad(set_to_none=True)
        x = batch["input_ids"][:, :-1].to(device)
        y = batch["input_ids"][:, 1:].to(device)
        mask = batch["mask"][:, 1:].to(device)
        out = model(x)
        logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, tuple) else out)
        loss = ce_loss(y, logits, mask, to_token)
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            exact, char = fixed_batch_metrics(args, tokenizer, model, batch, device)
            row = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "fixed_batch_first_example_exact": exact,
                "fixed_batch_first_example_char": char,
                "elapsed_s": time.time() - start,
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"step {step}/{args.steps} loss {row['loss']:.5f} "
                f"fixed_exact {exact:.3f} fixed_char {char:.3f}",
                flush=True,
            )

        if step % args.checkpoint_every == 0 or STOP or step == args.steps:
            save_checkpoint(ckpt_path, model, optimizer, batch, step, args)

    status = {
        "step": step,
        "steps_requested": args.steps,
        "checkpointed_on_signal": STOP,
        "finished": step >= args.steps,
        "elapsed_s": time.time() - start,
    }
    write_json(outdir / "status.json", status)
    if step >= args.steps:
        (outdir / "DONE").write_text("\n")
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
