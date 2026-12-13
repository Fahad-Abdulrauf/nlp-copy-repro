"""Resumable Transformer copy training (Nathan's runner).

Mirrors run_train.py (Mamba/LSTM) but supports T_rope, T_nope, T_alibi,
T_hard_alibi and the prefix_ngram / suffix_ngram tasks.

Launch from the repo root:

    python3 synthetic_exps/run_train_transformer.py \\
        --model T_rope --seed 1 \\
        --output_dir /path/to/run --device cuda

For the LR sweep and prefix-vs-suffix control, use:

    bash synthetic_exps/hpc/submit_transformer.sh
"""
import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import copy_metrics as C
from data_utils import get_eval_dataset, get_tokenizer, get_train_dataset
from model_utils import get_model
from test_utils import get_score
from train_utils import ce_loss


STOP = {"flag": False, "code": 0}


def _on_signal(signum, _frame):
    STOP["flag"] = True
    STOP["code"] = 0 if signum == signal.SIGUSR1 else 143
    print(f"signal {signum}: checkpointing at the next step boundary", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Resumable Transformer synthetic copy training")
    p.add_argument("--model", choices=["T_rope", "T_nope", "T_alibi", "T_hard_alibi"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--tag", default="transformer", help="label stored in config.json")
    p.add_argument("--hidden_size", type=int, default=1024)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--num_masked_heads", type=int, default=8, help="T_hard_alibi only")
    p.add_argument("--vocab_size", type=int, default=26)
    p.add_argument("--n_gram", type=int, default=0, help="n-gram length for prefix/suffix tasks; 0 for copy")
    p.add_argument("--length_answer", type=int, default=0)
    p.add_argument("--train_task", choices=["copy", "prefix_ngram", "suffix_ngram"], default="copy")
    p.add_argument("--eval_task", choices=["copy", "prefix_ngram", "suffix_ngram", "duplicate_ngram"], default="copy")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--steps", type=int, default=2000, help="optimizer steps per epoch. Total = epochs * steps.")
    p.add_argument("--train_batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--eval_num_batches", type=int, default=10)
    p.add_argument("--min_train_len", type=int, default=1)
    p.add_argument("--max_train_len", type=int, default=300)
    p.add_argument("--context_len", type=int, default=620)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--target_char_acc", type=float, default=0.99)
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    if not C.context_fits_copy(args.context_len, args.max_train_len):
        need = C.copy_string_length(args.max_train_len)
        p.error(
            f"context_len {args.context_len} cannot hold a length-{args.max_train_len} "
            f"copy string ({need} tokens). Increase --context_len to at least {need}."
        )
    if args.train_task != "copy" and args.n_gram < 1:
        p.error("--n_gram must be >= 1 for prefix_ngram / suffix_ngram tasks")
    if args.train_task != "copy":
        # data_utils needs min_length > n_gram + length_answer, and sample_str
        # needs at least two candidate n-grams (max_limit >= 2), i.e.
        # min_train_len >= n_gram + length_answer + 3.
        need = args.n_gram + args.length_answer + 3
        if args.min_train_len < need:
            p.error(
                f"--min_train_len {args.min_train_len} too small for {args.train_task} "
                f"with n_gram {args.n_gram}; use at least {need}."
            )
    return args


COMPAT_KEYS = (
    "model", "seed", "layers", "hidden_size", "heads", "vocab_size",
    "lr", "weight_decay", "warmup_steps", "grad_clip", "epochs", "steps",
    "train_batch_size", "min_train_len", "max_train_len", "context_len",
    "train_task", "n_gram",
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fresh_eval_rng(seed: int):
    return {
        "np": np.random.RandomState(seed + 10007).get_state(),
        "py": random.Random(seed + 10007).getstate(),
    }


class _RngShield:
    def __init__(self, eval_rng, device):
        self.eval_rng = eval_rng
        self.device = device

    def __enter__(self):
        self.np_state = np.random.get_state()
        self.py_state = random.getstate()
        self.torch_state = torch.get_rng_state()
        self.cuda_state = (
            torch.cuda.get_rng_state_all()
            if self.device.startswith("cuda") and torch.cuda.is_available()
            else None
        )
        np.random.set_state(self.eval_rng["np"])
        random.setstate(self.eval_rng["py"])
        return self

    def __exit__(self, exc_type, exc, tb):
        self.eval_rng["np"] = np.random.get_state()
        self.eval_rng["py"] = random.getstate()
        np.random.set_state(self.np_state)
        random.setstate(self.py_state)
        torch.set_rng_state(self.torch_state)
        if self.cuda_state is not None:
            torch.cuda.set_rng_state_all(self.cuda_state)
        return False


def rng_blob():
    blob = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        blob["cuda"] = torch.cuda.get_rng_state_all()
    return blob


def restore_rng(blob):
    torch.set_rng_state(blob["torch"])
    np.random.set_state(blob["numpy"])
    random.setstate(blob["python"])
    if blob.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(blob["cuda"])


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def linear_schedule(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step)
            / float(max(1, num_training_steps - num_warmup_steps)),
        )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def append_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint(path, payload):
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def check_compat(saved_args, args):
    bad = []
    for key in COMPAT_KEYS:
        old = saved_args.get(key)
        new = getattr(args, key)
        if old != new:
            bad.append(f"{key}: checkpoint has {old!r}, this launch has {new!r}")
    if bad:
        raise SystemExit("refusing to resume; hyperparameters differ\n  " + "\n  ".join(bad))


def amp_ctx(device):
    if device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext
    return nullcontext()


def forward_logits(model, x):
    out = model(x)
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, torch.Tensor):
        return out
    return out[0]


def _empty_book():
    return {
        "reached_99": False,
        "examples_to_99": None,
        "step_to_99": None,
        "char_at_99": None,
        "best_char": None,
        "last_eval": None,
    }


@torch.no_grad()
def eval_teacher_forced(args, model, tokenizer, length):
    model.eval()
    str_batches, char_batches = [], []
    for _ in range(args.eval_num_batches):
        ds = get_eval_dataset(args, tokenizer, tokenizer.TO_TOKEN, length, length)
        batch = next(iter(ds))
        x = batch["input_ids"].to(args.device)
        with amp_ctx(args.device):
            logits = forward_logits(model, x)
        pred = torch.argmax(logits, dim=-1)
        strs, chars = [], []
        for i in range(x.size(0)):
            s, c = get_score(args, tokenizer, x, pred, i)
            strs.append(s)
            chars.append(c)
        str_batches.append(float(np.mean(strs)))
        char_batches.append(float(np.mean(chars)))
    arr = np.array(str_batches)
    char_arr = np.array(char_batches)
    return {
        "mode": "teacher_forced",
        "length": int(length),
        "n_examples": args.eval_num_batches * args.eval_batch_size,
        "exact_mean": float(arr.mean()),
        "exact_std_batches": float(arr.std()),
        "char_mean": float(char_arr.mean()),
        "char_std_batches": float(char_arr.std()),
    }


def _mark_threshold(book, char_mean, step, examples, target):
    if book.get("reached_99"):
        return
    if char_mean >= target:
        book["reached_99"] = True
        book["examples_to_99"] = int(examples)
        book["step_to_99"] = int(step)
        book["char_at_99"] = float(char_mean)


def run(args):
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("cuda not available. Pass --device cpu for a smoke run.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    os.makedirs(args.output_dir, exist_ok=True)
    done_path = os.path.join(args.output_dir, "DONE")
    ckpt_path = os.path.join(args.output_dir, "checkpoint.pt")

    if args.overwrite:
        for name in ("DONE", "FAILED", "checkpoint.pt", "config.json", "status.json",
                     "train_log.jsonl", "eval_log.jsonl"):
            try:
                os.remove(os.path.join(args.output_dir, name))
            except FileNotFoundError:
                pass

    if os.path.exists(done_path) and not args.overwrite:
        print(f"already finished: {done_path}", flush=True)
        return

    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    total_steps = args.epochs * args.steps
    tokenizer, to_token, _ = get_tokenizer(args)
    tokenizer.TO_TOKEN = to_token

    ckpt = None
    if os.path.exists(ckpt_path) and not args.overwrite:
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location="cpu")
        check_compat(ckpt["args"], args)

    set_seed(args.seed)
    model = get_model(args, tokenizer).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = linear_schedule(optimizer, args.warmup_steps, total_steps)

    book = _empty_book()
    step = 0
    examples = 0
    supervised_tokens = 0
    wall_s = 0.0
    eval_rng = fresh_eval_rng(args.seed)
    eos_id = to_token["."]

    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(args.device)
        scheduler.load_state_dict(ckpt["scheduler"])
        restore_rng(ckpt["rng"])
        eval_rng = ckpt["eval_rng"]
        step = int(ckpt["step"])
        examples = int(ckpt["examples"])
        supervised_tokens = int(ckpt["supervised_tokens"])
        wall_s = float(ckpt.get("wall_s", 0.0))
        book = ckpt["book"]
        print(f"resumed at step {step}/{total_steps}, examples {examples}", flush=True)

    n_params = count_parameters(model)
    if ckpt is None:
        config = {
            "args": vars(args),
            "total_steps": total_steps,
            "n_params": n_params,
            "git_commit": git_commit(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "torch": torch.__version__,
        }
        write_json(os.path.join(args.output_dir, "config.json"), config)
        print(f"params {n_params}  total_steps {total_steps}  batch {args.train_batch_size}", flush=True)

    train_ds = get_train_dataset(args, tokenizer)
    length = args.max_train_len
    t_origin = time.time() - wall_s
    train_log = os.path.join(args.output_dir, "train_log.jsonl")
    eval_log = os.path.join(args.output_dir, "eval_log.jsonl")
    status_path = os.path.join(args.output_dir, "status.json")

    def dump_status(extra=None):
        payload = {
            "step": step,
            "total_steps": total_steps,
            "examples": examples,
            "wall_s": time.time() - t_origin,
            **book,
        }
        if extra:
            payload.update(extra)
        write_json(status_path, payload)

    def persist():
        payload = {
            "step": step,
            "examples": examples,
            "supervised_tokens": supervised_tokens,
            "wall_s": time.time() - t_origin,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": rng_blob(),
            "eval_rng": eval_rng,
            "book": book,
            "args": {k: getattr(args, k) for k in COMPAT_KEYS},
        }
        save_checkpoint(ckpt_path, payload)
        dump_status()
        print(f"checkpoint step {step} examples {examples}", flush=True)

    def run_eval(final=False):
        want = final or (args.eval_every and step % args.eval_every == 0)
        if not want:
            return
        eval_lengths = [length]
        if final and length >= 50:
            eval_lengths = sorted({min(50, length), max(length // 2, 1), length})
        with _RngShield(eval_rng, args.device):
            for L in eval_lengths:
                metrics = eval_teacher_forced(args, model, tokenizer, L)
                metrics.update({"step": step, "examples": examples,
                                "wall_s": time.time() - t_origin})
                append_jsonl(eval_log, metrics)
                print(
                    f"eval tf step {step} len {L} char {metrics['char_mean']:.4f} "
                    f"exact {metrics['exact_mean']:.4f}",
                    flush=True,
                )
                if L == length:
                    book["last_eval"] = metrics
                    prev = book["best_char"]
                    book["best_char"] = (
                        metrics["char_mean"] if prev is None
                        else max(prev, metrics["char_mean"])
                    )
                    _mark_threshold(book, metrics["char_mean"], step, examples,
                                    args.target_char_acc)
        model.train()
        persist()

    model.train()
    while step < total_steps:
        if STOP["flag"]:
            persist()
            print(f"exiting after signal with code {STOP['code']}", flush=True)
            sys.exit(STOP["code"])

        step += 1
        optimizer.zero_grad(set_to_none=True)

        batch = train_ds[0]
        n_ex = C.count_complete_examples(batch["input_ids"], batch["mask"], eos_id)
        x = batch["input_ids"][:, :-1].to(args.device)
        y = batch["input_ids"][:, 1:].to(args.device)
        mask = batch["mask"][:, 1:].to(args.device)
        micro_tok = C.count_supervised_tokens(mask)
        if micro_tok == 0:
            raise RuntimeError("batch has no supervised tokens; check context_len and n_gram")

        with amp_ctx(args.device):
            logits = forward_logits(model, x)
            loss = ce_loss(y, logits, mask, to_token)
        if not torch.isfinite(loss):
            write_json(
                os.path.join(args.output_dir, "FAILED"),
                {"step": step, "reason": "non-finite loss"},
            )
            persist()
            raise SystemExit(f"non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()

        examples += n_ex
        supervised_tokens += micro_tok
        record = {
            "step": step,
            "loss": float(loss.detach().item()),
            "lr": float(scheduler.get_last_lr()[0]),
            "examples": examples,
            "wall_s": time.time() - t_origin,
        }
        append_jsonl(train_log, record)
        if step == 1 or step % 50 == 0:
            last = ""
            if book.get("last_eval"):
                last = f" char {book['last_eval']['char_mean']:.3f}"
            print(
                f"step {step}/{total_steps} loss {record['loss']:.4f} "
                f"lr {record['lr']:.3e} examples {examples}{last}",
                flush=True,
            )
        run_eval(final=(step == total_steps))

    summary = {
        "step": step,
        "examples": examples,
        "supervised_tokens": supervised_tokens,
        "wall_s": time.time() - t_origin,
        "n_params": n_params,
        **book,
    }
    write_json(done_path, summary)
    dump_status({"finished": True})
    print(
        f"DONE examples {examples} reached_99 {book['reached_99']} "
        f"best_char {book['best_char']}",
        flush=True,
    )


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        crash = os.path.join(args.output_dir, "crash.log")
        try:
            with open(crash, "a") as f:
                traceback.print_exc(file=f)
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
