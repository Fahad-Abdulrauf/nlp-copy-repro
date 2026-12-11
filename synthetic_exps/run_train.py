"""Resumable Mamba / LSTM copy training.

Leaves ``main.py`` untouched. The loss, the packed batches, and the teacher-forced
score are the authors' (``ce_loss``, ``CopyDataset``, ``get_score``). This runner adds
what a state-size sweep needs: a seed, a checkpoint that includes the optimizer and
the RNG, greedy decoding, and a count of training strings.

Launch from the repo root:

    python3 synthetic_exps/run_train.py --model mamba --state_dim 32 --seed 1 \\
        --output_dir /path/to/run --device cuda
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
    # USR1 is the Slurm warning (checkpoint and exit 0). TERM should still look
    # like a kill so --requeue can restart a preempted job.
    STOP["code"] = 0 if signum == signal.SIGUSR1 else 143
    print(f"signal {signum}: checkpointing at the next step boundary", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Resumable synthetic copy training")
    p.add_argument("--model", choices=["mamba", "lstm"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--tag", default="paper_long", help="recorded in config.json; the path is --output_dir")
    p.add_argument("--state_dim", type=int, default=32)
    p.add_argument("--layers", type=int, default=None, help="default 24 for Mamba, 4 for LSTM")
    p.add_argument("--hidden_size", type=int, default=1024)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--num_masked_heads", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.65, help="LSTM only. Authors hardcode 0.65.")
    p.add_argument("--vocab_size", type=int, default=26)
    p.add_argument("--n_gram", type=int, default=0)
    p.add_argument("--length_answer", type=int, default=0)
    p.add_argument("--train_task", choices=["copy"], default="copy")
    p.add_argument("--eval_task", choices=["copy"], default="copy")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=300)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=None, help="default 15 for Mamba, 300 for LSTM")
    p.add_argument("--steps", type=int, default=2000, help="optimizer steps per epoch. Total = epochs * steps.")
    p.add_argument("--train_batch_size", type=int, default=64)
    p.add_argument("--grad_accum", type=int, default=1, help="microbatches per optimizer step. 2 with batch 32 matches batch 64.")
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--eval_num_batches", type=int, default=10)
    p.add_argument("--min_train_len", type=int, default=1)
    p.add_argument("--max_train_len", type=int, default=300)
    p.add_argument("--context_len", type=int, default=620)
    p.add_argument("--eval_context_len", type=int, default=None, help="stored only. Eval uses --context_len, as the authors' code does.")
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--ar_every", type=int, default=2000)
    p.add_argument("--target_char_acc", type=float, default=0.99)
    p.add_argument("--device", default="cuda")
    p.add_argument("--mamba_cg", action="store_true", help="CUDA graphs inside Mamba generate. Off by default; the fallback is a plain generate() call.")
    p.add_argument("--stop_after", type=int, default=0, help="checkpoint and exit before DONE, for tests")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    if args.layers is None:
        args.layers = 4 if args.model == "lstm" else 24
    if args.epochs is None:
        args.epochs = 300 if args.model == "lstm" else 15
    if args.eval_context_len is None:
        args.eval_context_len = args.context_len
    if args.min_train_len < 1 or args.max_train_len < args.min_train_len:
        p.error("require 1 <= min_train_len <= max_train_len")
    if args.steps < 1 or args.epochs < 1:
        p.error("epochs and steps must be positive")
    if args.grad_accum < 1:
        p.error("grad_accum must be positive")
    if not C.context_fits_copy(args.context_len, args.max_train_len):
        need = C.copy_string_length(args.max_train_len)
        p.error(
            f"context_len {args.context_len} cannot hold a length-{args.max_train_len} "
            f"copy string ({need} tokens). The authors' check only requires context > {2 * args.max_train_len}."
        )
    return args


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fresh_eval_rng(seed: int):
    """Eval data stream, independent of the training RNG."""
    return {
        "np": np.random.RandomState(seed + 10007).get_state(),
        "py": random.Random(seed + 10007).getstate(),
    }


class _RngShield:
    """Run ``fn`` without advancing the training numpy / torch RNG. Advances the eval RNG."""

    def __init__(self, eval_rng, device):
        self.eval_rng = eval_rng
        self.device = device

    def __enter__(self):
        self.np_state = np.random.get_state()
        self.py_state = random.getstate()
        self.torch_state = torch.get_rng_state()
        self.cuda_state = torch.cuda.get_rng_state_all() if self.device.startswith("cuda") and torch.cuda.is_available() else None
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
    """Same lambda as ``transformers.get_linear_schedule_with_warmup``.

    With the authors' order (optimizer.step, then scheduler.step), the first
    update still uses the base learning rate. The warmup applies from the
    second update. ``train()`` does the same.
    """

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def optimizer_to(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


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


COMPAT_KEYS = (
    "model", "seed", "state_dim", "layers", "hidden_size", "dropout", "vocab_size",
    "lr", "weight_decay", "warmup_steps", "grad_clip", "epochs", "steps",
    "train_batch_size", "grad_accum", "min_train_len", "max_train_len", "context_len", "train_task",
)


def check_compat(saved_args, args):
    bad = []
    for key in COMPAT_KEYS:
        old = saved_args.get(key, 1 if key == "grad_accum" else None)
        new = getattr(args, key)
        if old != new:
            bad.append(f"{key}: checkpoint has {old}, this launch has {new}")
    if bad:
        raise SystemExit("refusing to resume; hyperparameters differ\n  " + "\n  ".join(bad))


def save_checkpoint(path, payload):
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def forward_logits(model, args, x, state):
    if args.model == "lstm":
        return model(x, state)
    out = model(x)
    if hasattr(out, "logits"):
        return out.logits, None
    if isinstance(out, torch.Tensor):
        return out, None
    return out[0], None


def _batch_means(scores):
    arr = np.asarray(scores, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


@torch.no_grad()
def eval_teacher_forced(args, model, tokenizer, length):
    """One forward on the full string. Same alignment as ``test_utils.get_score``."""
    model.eval()
    str_batches, char_batches = [], []
    n = 0
    for _ in range(args.eval_num_batches):
        ds = get_eval_dataset(args, tokenizer, tokenizer.TO_TOKEN, length, length)
        batch = next(iter(ds))
        x = batch["input_ids"].to(args.device)
        if args.model == "lstm":
            state = model.init_hidden(x.size(0), args.device)
        else:
            state = None
        logits, _ = forward_logits(model, args, x, state)
        pred = torch.argmax(logits, dim=-1)
        strs, chars = [], []
        for i in range(x.size(0)):
            s, c = get_score(args, tokenizer, x, pred, i)
            strs.append(s)
            chars.append(c)
        str_batches.append(float(np.mean(strs)))
        char_batches.append(float(np.mean(chars)))
        n += x.size(0)
    str_mean, str_std = _batch_means(str_batches)
    char_mean, char_std = _batch_means(char_batches)
    return {
        "mode": "teacher_forced",
        "length": int(length),
        "n_examples": int(n),
        "exact_mean": str_mean,
        "exact_std_batches": str_std,
        "char_mean": char_mean,
        "char_std_batches": char_std,
    }


def _lstm_greedy(model, prompt_ids, n_new):
    state = model.init_hidden(prompt_ids.size(0), prompt_ids.device)
    logits, state = model(prompt_ids, state)
    tok = torch.argmax(logits[:, -1], dim=-1)
    out = [tok]
    for _ in range(n_new - 1):
        logits, state = model(tok.unsqueeze(1), state)
        tok = torch.argmax(logits[:, -1], dim=-1)
        out.append(tok)
    return torch.stack(out, dim=1)


def _mamba_greedy(model, prompt_ids, n_new, use_cg):
    prompt_len = prompt_ids.size(1)
    kwargs = {
        "input_ids": prompt_ids,
        "max_length": prompt_len + n_new,
        "top_k": 1,
        "cg": use_cg,
    }
    try:
        out = model.generate(**kwargs)
    except TypeError:
        kwargs.pop("cg", None)
        out = model.generate(**kwargs)
    except Exception:
        if not use_cg:
            raise
        kwargs["cg"] = False
        out = model.generate(**kwargs)
    seq = out.sequences if hasattr(out, "sequences") else out
    if seq.size(1) >= prompt_len + n_new:
        return seq[:, prompt_len : prompt_len + n_new]
    if seq.size(1) == n_new:
        return seq
    raise RuntimeError(f"Mamba generate returned shape {tuple(seq.shape)} for prompt {prompt_len} + {n_new}")


def _refill_greedy(model, args, prompt_ids, n_new):
    cur = prompt_ids
    cols = []
    for _ in range(n_new):
        logits, _ = forward_logits(model, args, cur, None)
        tok = torch.argmax(logits[:, -1], dim=-1)
        cols.append(tok)
        cur = torch.cat([cur, tok.unsqueeze(1)], dim=1)
    return torch.stack(cols, dim=1)


@torch.no_grad()
def eval_autoregressive(args, model, tokenizer, length):
    """Greedy generation from ``$source|``. The model does not see the answer."""
    model.eval()
    str_batches, char_batches = [], []
    n = 0
    for _ in range(args.eval_num_batches):
        ds = get_eval_dataset(args, tokenizer, tokenizer.TO_TOKEN, length, length)
        batch = next(iter(ds))
        prompts, answers = [], []
        for text in batch["input"]:
            prompt, answer = C.split_copy_example(text)
            prompts.append(prompt)
            answers.append(answer)
        # Fixed length => every prompt has the same number of tokens.
        prompt_ids = torch.stack([tokenizer(p) for p in prompts], dim=0).to(args.device)
        n_new = len(answers[0])
        if args.model == "lstm":
            gen = _lstm_greedy(model, prompt_ids, n_new)
        else:
            try:
                gen = _mamba_greedy(model, prompt_ids, n_new, args.mamba_cg)
            except Exception as exc:
                print(f"Mamba generate failed ({exc}); falling back to full-prefix greedy", flush=True)
                gen = _refill_greedy(model, args, prompt_ids, n_new)
        strs, chars = [], []
        for i, answer in enumerate(answers):
            pred = tokenizer.decode(gen[i])
            strs.append(C.exact_match(answer, pred))
            chars.append(C.char_accuracy(answer, pred))
        str_batches.append(float(np.mean(strs)))
        char_batches.append(float(np.mean(chars)))
        n += len(answers)
    str_mean, str_std = _batch_means(str_batches)
    char_mean, char_std = _batch_means(char_batches)
    return {
        "mode": "greedy",
        "length": int(length),
        "n_examples": int(n),
        "exact_mean": str_mean,
        "exact_std_batches": str_std,
        "char_mean": char_mean,
        "char_std_batches": char_std,
    }


def _mark_threshold(book, mode, char_mean, step, examples, target):
    key = f"reached_99_{mode}"
    if book.get(key):
        return
    if char_mean >= target:
        book[key] = True
        book[f"examples_to_99_{mode}"] = int(examples)
        book[f"step_to_99_{mode}"] = int(step)
        book[f"char_at_99_{mode}"] = float(char_mean)


def _empty_book():
    return {
        "reached_99_tf": False,
        "examples_to_99_tf": None,
        "step_to_99_tf": None,
        "char_at_99_tf": None,
        "reached_99_ar": False,
        "examples_to_99_ar": None,
        "step_to_99_ar": None,
        "char_at_99_ar": None,
        "best_char_tf": None,
        "best_char_ar": None,
        "last_tf": None,
        "last_ar": None,
    }


def run(args):
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("cuda is not available. Pass --device cpu for a smoke run.")

    os.makedirs(args.output_dir, exist_ok=True)
    done_path = os.path.join(args.output_dir, "DONE")
    ckpt_path = os.path.join(args.output_dir, "checkpoint.pt")
    if args.overwrite:
        for name in ("DONE", "FAILED", "checkpoint.pt", "config.json", "status.json", "train_log.jsonl", "eval_log.jsonl"):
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
    eos_id = to_token["."]

    ckpt = None
    if os.path.exists(ckpt_path) and not args.overwrite:
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location="cpu")
        check_compat(ckpt["args"], args)

    # Seed only the fresh initialization. A resume restores the checkpoint RNG after this.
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
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        optimizer_to(optimizer, args.device)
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
    config = {
        "args": vars(args),
        "total_steps": total_steps,
        "n_params": n_params,
        "vocab_tokens": len(tokenizer),
        "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "torch": torch.__version__,
    }
    if ckpt is None:
        write_json(os.path.join(args.output_dir, "config.json"), config)
        # Preview a batch without consuming the training RNG.
        preview_rng = fresh_eval_rng(args.seed + 17)
        with _RngShield(preview_rng, args.device):
            sample = get_train_dataset(args, tokenizer)[0]
        print("-" * 60, flush=True)
        print(f"EXAMPLE {sample['input'][0][:180]}", flush=True)
        print(
            f"params {n_params}  vocab {len(tokenizer)}  total_steps {total_steps}  "
            f"batch {args.train_batch_size} x{args.grad_accum}",
            flush=True,
        )
        print("-" * 60, flush=True)
    else:
        # Keep the original config (it has the first job id) and append restarts.
        append_jsonl(
            os.path.join(args.output_dir, "restarts.jsonl"),
            {"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "step": step, "time": time.time()},
        )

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
            "supervised_tokens": supervised_tokens,
            "wall_s": time.time() - t_origin,
            "n_params": n_params,
            "target_char_acc": args.target_char_acc,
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
        nonlocal book
        want_tf = final or (args.eval_every and step % args.eval_every == 0)
        want_ar = final or (args.ar_every and step % args.ar_every == 0)
        if not want_tf and not want_ar:
            return False
        # On the final step also score a couple of shorter lengths. The 99%
        # book stays on max_train_len, which is the length Figure 1a / 9a report.
        tf_lengths = [length]
        if final and length >= 50:
            tf_lengths = sorted({min(50, length), max(length // 2, 1), length})
        with _RngShield(eval_rng, args.device):
            if want_tf:
                for L in tf_lengths:
                    metrics = eval_teacher_forced(args, model, tokenizer, L)
                    metrics.update({"step": step, "examples": examples, "wall_s": time.time() - t_origin})
                    append_jsonl(eval_log, metrics)
                    print(
                        f"eval tf step {step} len {L} char {metrics['char_mean']:.4f} "
                        f"exact {metrics['exact_mean']:.4f}",
                        flush=True,
                    )
                    if L == length:
                        book["last_tf"] = metrics
                        prev = book["best_char_tf"]
                        book["best_char_tf"] = metrics["char_mean"] if prev is None else max(prev, metrics["char_mean"])
                        _mark_threshold(book, "tf", metrics["char_mean"], step, examples, args.target_char_acc)
            if want_ar:
                metrics = eval_autoregressive(args, model, tokenizer, length)
                metrics.update({"step": step, "examples": examples, "wall_s": time.time() - t_origin})
                append_jsonl(eval_log, metrics)
                book["last_ar"] = metrics
                prev = book["best_char_ar"]
                book["best_char_ar"] = metrics["char_mean"] if prev is None else max(prev, metrics["char_mean"])
                _mark_threshold(book, "ar", metrics["char_mean"], step, examples, args.target_char_acc)
                print(
                    f"eval ar step {step} len {length} char {metrics['char_mean']:.4f} "
                    f"exact {metrics['exact_mean']:.4f}",
                    flush=True,
                )
        model.train()
        persist()
        return True

    model.train()
    while step < total_steps:
        if STOP["flag"]:
            persist()
            print(f"exiting after signal with code {STOP['code']}", flush=True)
            sys.exit(STOP["code"])
        if args.stop_after and step >= args.stop_after:
            persist()
            print(f"stop_after {args.stop_after} at step {step}", flush=True)
            return

        step += 1
        # One optimizer step. grad_accum microbatches are averaged, then clipped once,
        # so batch 32 with grad_accum 2 matches a batch-64 update.
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_ex = 0
        n_tok = 0
        for _micro in range(args.grad_accum):
            batch = train_ds[0]
            n_ex += C.count_complete_examples(batch["input_ids"], batch["mask"], eos_id)
            x = batch["input_ids"][:, :-1].to(args.device)
            y = batch["input_ids"][:, 1:].to(args.device)
            mask = batch["mask"][:, 1:].to(args.device)
            micro_tok = C.count_supervised_tokens(mask)
            if micro_tok == 0:
                raise RuntimeError("batch has no supervised tokens; increase context_len")
            n_tok += micro_tok

            if args.model == "lstm":
                state = model.init_hidden(args.train_batch_size, args.device)
            else:
                state = None
            logits, _ = forward_logits(model, args, x, state)
            loss = ce_loss(y, logits, mask, to_token)
            if not torch.isfinite(loss):
                write_json(
                    os.path.join(args.output_dir, "FAILED"),
                    {"step": step, "reason": "non-finite loss", "loss": float(loss.detach().cpu()) if loss.numel() else None},
                )
                persist()
                raise SystemExit(f"non-finite loss at step {step}")
            (loss / args.grad_accum).backward()
            loss_sum += float(loss.detach().item())

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()

        examples += n_ex
        supervised_tokens += n_tok
        record = {
            "step": step,
            "loss": loss_sum / args.grad_accum,
            "lr": float(scheduler.get_last_lr()[0]),
            "examples": examples,
            "supervised_tokens": supervised_tokens,
            "grad_norm": float(grad_norm),
            "wall_s": time.time() - t_origin,
        }
        append_jsonl(train_log, record)
        if step == 1 or step % 50 == 0:
            last = ""
            if book.get("last_tf"):
                last = f" char_tf {book['last_tf']['char_mean']:.3f}"
            if book.get("last_ar"):
                last += f" char_ar {book['last_ar']['char_mean']:.3f}"
            print(
                f"step {step}/{total_steps} loss {record['loss']:.4f} lr {record['lr']:.3e} "
                f"examples {examples}{last}",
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
    print(f"DONE examples {examples} reached_99_ar {book['reached_99_ar']} reached_99_tf {book['reached_99_tf']}", flush=True)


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
