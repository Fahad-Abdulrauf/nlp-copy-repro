"""Seeded Mamba/LSTM runner for synthetic copy and n-gram retrieval tasks.

All new reproduction work lives in this folder. Existing tokenization, model
construction, and task serialization are imported from ``synthetic_exps``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW

REPO = Path(__file__).resolve().parents[1]
SYNTHETIC = REPO / "synthetic_exps"
sys.path.insert(0, str(SYNTHETIC))

import copy_metrics as metrics  # noqa: E402
from data_utils import (  # noqa: E402
    NumberTokenizer, generate_str_unique_ngram, get_tokenizer, rand_num, sample_str,
)
from model_utils import get_model  # noqa: E402
from train_utils import ce_loss  # noqa: E402

STOP_REQUESTED = False


def request_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["copy", "prefix_ngram", "suffix_ngram"], required=True)
    p.add_argument("--model", choices=["mamba", "lstm"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--state_dim", type=int, default=32)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--hidden_size", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.65)
    p.add_argument("--vocab_size", type=int, default=26)
    p.add_argument("--n_gram", type=int, default=3)
    p.add_argument("--length_answer", type=int, default=0)
    p.add_argument("--min_train_len", type=int, default=1)
    p.add_argument("--max_train_len", type=int, required=True)
    p.add_argument("--context_len", type=int, required=True)
    p.add_argument("--eval_lengths", default="", help="comma-separated; defaults to max_train_len")
    p.add_argument("--eval_context_len", type=int, default=0,
                   help="optional maximum prompt length; 0 leaves evaluation prompts unbounded")
    p.add_argument("--steps_per_epoch", type=int, default=1000,
                   help="updates per repository dataset pass (CopyDataset length defaults to 1000)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=64, help="packed contexts per microbatch")
    p.add_argument("--grad_accum", type=int, default=1, help="microbatches per optimizer update")
    p.add_argument("--eval_examples", type=int, default=640)
    p.add_argument("--stop_on_perfect", action="store_true",
                   help="stop after an epoch with 100%% exact match at max_train_len; epochs is the cap")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                   help="resume from output_dir/checkpoint.pt when present")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=300)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--checkpoint_every", type=int, default=200,
                   help="checkpoint every this many optimizer updates")
    a = p.parse_args(argv)
    if a.layers is None:
        a.layers = 4 if a.model == "lstm" else 24
    if a.task != "copy" and a.n_gram < 1:
        p.error("prefix/suffix lookup requires --n_gram > 0")
    if not (1 <= a.min_train_len <= a.max_train_len):
        p.error("require 1 <= min_train_len <= max_train_len")
    if a.steps_per_epoch < 1 or a.epochs < 1 or a.batch_size < 1 or a.grad_accum < 1 or a.eval_examples < 1:
        p.error("epochs, steps, batch size, and eval examples must be positive")
    if a.checkpoint_every < 1:
        p.error("checkpoint_every must be positive")
    if a.task == "copy" and not metrics.context_fits_copy(a.context_len, a.max_train_len):
        p.error(f"context_len must fit a complete copy string ({metrics.copy_string_length(a.max_train_len)} tokens)")
    a.eval_lengths = [int(s) for s in a.eval_lengths.split(",") if s.strip()] or [a.max_train_len]
    if a.stop_on_perfect and a.max_train_len not in a.eval_lengths:
        a.eval_lengths.append(a.max_train_len)
    if min(a.eval_lengths) < 1:
        p.error("evaluation lengths must be positive")
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def save_checkpoint(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def split_example(text, task, n_gram):
    """Return generation prompt and answer, preserving the released serialization."""
    body = text[1:-1] if text.startswith("$") and text.endswith(".") else text
    if task == "copy":
        source, answer = body.split("|", 1)
        return "$" + source + "|", answer
    if task == "prefix_ngram":
        key, rest = body.split("|", 1)
        source, answer = rest.split("|", 1)
        return "$" + key + "|" + source + "|", answer
    source, query = body.split("|", 1)
    return "$" + source + "|" + query[:n_gram], query[n_gram:]


def sample_task_string(length, a):
    """Use a genuinely unique retrieval key; the released sampler can select duplicates."""
    if a.task == "copy":
        return sample_str(length, 0, a.length_answer, "copy", a.vocab_size)
    source, all_ngrams = generate_str_unique_ngram(length, a.n_gram, a.length_answer, a.vocab_size)
    unique = [ng for ng in all_ngrams if all_ngrams.count(ng) == 1]
    if not unique:
        raise ValueError(f"generator returned no unique {a.n_gram}-gram at length {length}")
    key = random.choice(unique)
    pos = source.index(key)
    answer = source[pos + a.n_gram:]
    if a.length_answer > 0:
        answer = answer[:a.length_answer]
    if a.task == "prefix_ngram":
        return f"${key}|{source}|{answer}."
    return f"${source}|{key}{answer}."


def build_batch(a, tokenizer):
    """Pack freshly sampled examples; return counts from the exact serialized data."""
    ids_batch, masks, texts = [], [], []
    counts = {"generated": 0, "complete": 0, "excluded": 0, "truncated_tokens": 0,
              "valid_input_tokens": 0, "context_tokens": a.batch_size * a.context_len,
              "reserved_tokens": 0, "target_tokens": 0}
    for _ in range(a.batch_size):
        used, text, mask = 0, "", []
        while used < a.context_len:
            n = int(np.random.randint(a.min_train_len, a.max_train_len + 1))
            ex = sample_task_string(n, a)
            counts["generated"] += 1
            ex_ids = tokenizer(ex)
            # Match the released packing behavior: a non-fitting suffix is serialized,
            # masked, and excluded from the supervised example count.
            if used + len(ex_ids) > a.context_len:
                remaining = a.context_len - used
                text += ex[:remaining]
                mask.extend([0] * remaining)
                counts["excluded"] += 1
                counts["truncated_tokens"] += len(ex_ids) - remaining
                counts["reserved_tokens"] += remaining
                used = a.context_len
                break
            _, answer = split_example(ex, a.task, a.n_gram)
            # The task-specific target starts after the answer prompt; include EOS.
            prompt, _ = split_example(ex, a.task, a.n_gram)
            target_len = len(ex) - len(prompt)  # answer chars plus EOS
            text += ex
            mask.extend([0] * (len(ex) - target_len) + [1] * target_len)
            used += len(ex)
            counts["complete"] += 1
            counts["valid_input_tokens"] += len(ex)
            counts["target_tokens"] += target_len
        counts["reserved_tokens"] += a.context_len - used
        if used < a.context_len:
            text += "*" * (a.context_len - used)
            mask.extend([0] * (a.context_len - used))
        ids_batch.append(tokenizer(text))
        masks.append(torch.tensor(mask, dtype=torch.float32))
        texts.append(text)
    counts["packed_contexts"] = a.batch_size
    counts["average_examples_per_context"] = counts["complete"] / a.batch_size
    counts["average_tokens_per_context"] = counts["valid_input_tokens"] / a.batch_size
    return {"input_ids": torch.stack(ids_batch), "mask": torch.stack(masks), "text": texts}, counts


def forward(model, a, ids):
    if a.model == "lstm":
        state = model.init_hidden(ids.size(0), ids.device)
        return model(ids, state)[0]
    out = model(ids)
    if hasattr(out, "logits"):
        return out.logits
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def predict_batch(model, a, tokenizer, prompts, answer_lengths):
    ids = torch.stack([tokenizer(prompt) for prompt in prompts]).to(a.device)
    if a.eval_context_len and ids.size(1) > a.eval_context_len:
        raise ValueError(f"evaluation prompt has {ids.size(1)} tokens, exceeding eval_context_len={a.eval_context_len}")
    n_new = max(answer_lengths)
    if a.model == "lstm":
        state = model.init_hidden(ids.size(0), ids.device)
        logits, state = model(ids, state)
        generated = []
        token = logits[:, -1].argmax(-1)
        generated.append(token)
        for _ in range(n_new - 1):
            logits, state = model(token[:, None], state)
            token = logits[:, -1].argmax(-1)
            generated.append(token)
        out = torch.stack(generated, dim=1)[0]
    elif a.model == "mamba" and hasattr(model, "generate"):
        try:
            generated = model.generate(input_ids=ids, max_length=ids.size(1) + n_new,
                                       top_k=1, cg=False)
        except TypeError:
            generated = model.generate(input_ids=ids, max_length=ids.size(1) + n_new, top_k=1)
        if hasattr(generated, "sequences"):
            generated = generated.sequences
        if generated.size(1) >= ids.size(1) + n_new:
            out = generated[:, ids.size(1):ids.size(1) + n_new]
        elif generated.size(1) == n_new:
            out = generated
        else:
            raise RuntimeError(f"Mamba generate returned {tuple(generated.shape)} for {ids.size(1)} prompt + {n_new} tokens")
    else:
        out_ids = ids
        generated = []
        for _ in range(n_new):
            logits = forward(model, a, out_ids)
            token = logits[:, -1].argmax(-1)
            generated.append(token)
            out_ids = torch.cat((out_ids, token[:, None]), dim=1)
        out = torch.stack(generated, dim=1)
    return [tokenizer.decode(out[i, :answer_len]) for i, answer_len in enumerate(answer_lengths)]


def evaluate(model, a, tokenizer, length, epoch, cumulative_examples):
    exact_batches, char_batches = [], []
    batch_size = 64
    n_batches = (a.eval_examples + batch_size - 1) // batch_size
    model.eval()
    for batch_index, start in enumerate(range(0, a.eval_examples, batch_size), start=1):
        count = min(batch_size, a.eval_examples - start)
        prompts, answers = [], []
        for _ in range(count):
            text = sample_task_string(length, a)
            prompt, answer = split_example(text, a.task, a.n_gram)
            prompts.append(prompt)
            answers.append(answer)
        predictions = predict_batch(model, a, tokenizer, prompts, [len(answer) for answer in answers])
        exact = [metrics.exact_match(answer, pred) for answer, pred in zip(answers, predictions)]
        char = [metrics.char_accuracy(answer, pred) for answer, pred in zip(answers, predictions)]
        exact_batches.append(float(np.mean(exact)))
        char_batches.append(float(np.mean(char)))
        print(
            f"eval epoch {epoch} len {length} batch {batch_index}/{n_batches} "
            f"exact {exact_batches[-1]:.4f} char {char_batches[-1]:.4f}",
            flush=True,
        )
    model.train()
    return {"task": a.task, "model": a.model, "seed": a.seed, "epoch": epoch,
            "training_examples_seen": cumulative_examples, "length": length,
            "n_examples": a.eval_examples,
            "exact_match": float(np.mean(exact_batches)),
            "exact_match_std_batches": float(np.std(exact_batches)),
            "char_accuracy": float(np.mean(char_batches)),
            "char_accuracy_std_batches": float(np.std(char_batches))}


def run(a):
    global STOP_REQUESTED
    STOP_REQUESTED = False
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    set_seed(a.seed)
    out = Path(a.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    a_dict = vars(a).copy()
    tokenizer, to_token, _ = get_tokenizer(a)
    model = get_model(a, tokenizer).to(a.device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    write_json(out / "config.json", {"args": a_dict, "seed": a.seed,
                                      "parameter_count": n_params,
                                      "data_is_online": True,
                                      "unique_examples": "not tracked; examples are newly sampled on access"})
    optimizer = AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total_steps = a.epochs * a.steps_per_epoch

    def lr_lambda(step):
        if step < a.warmup_steps:
            return step / max(a.warmup_steps, 1)
        return max(0., (total_steps - step) / max(total_steps - a.warmup_steps, 1))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    epoch_rows, eval_rows = [], []
    cumulative = {k: 0 for k in ["generated", "complete", "excluded", "truncated_tokens",
                                 "valid_input_tokens", "context_tokens", "reserved_tokens", "target_tokens"]}
    global_step = 0
    epoch_first = 1
    update_first = 1
    epoch_before = cumulative.copy()
    loss_sum = 0.0
    epoch_elapsed_before = 0.0
    elapsed_before = 0.0
    stopped_perfect = False
    checkpoint_path = out / "checkpoint.pt"
    train_log_path = out / "train_steps.jsonl"
    if a.resume and checkpoint_path.exists():
        try:
            checkpoint = torch.load(checkpoint_path, map_location=a.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=a.device)
        for key in ["task", "model", "seed", "state_dim", "layers", "hidden_size", "n_gram",
                    "length_answer", "max_train_len", "context_len", "epochs", "steps_per_epoch",
                    "batch_size", "grad_accum", "lr"]:
            if checkpoint["args"].get(key) != a_dict.get(key):
                raise ValueError(f"cannot resume: {key} differs from checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        epoch_rows = checkpoint["epoch_rows"]
        eval_rows = checkpoint["eval_rows"]
        cumulative = checkpoint["cumulative"]
        global_step = checkpoint["global_step"]
        epoch_first = checkpoint["epoch"]
        update_first = checkpoint["update_in_epoch"] + 1
        epoch_before = checkpoint["epoch_before"]
        loss_sum = checkpoint["loss_sum"]
        epoch_elapsed_before = checkpoint.get("epoch_elapsed", 0.0)
        elapsed_before = checkpoint.get("elapsed_seconds", 0.0)
        stopped_perfect = checkpoint.get("stopped_perfect", False)
        if checkpoint.get("epoch_complete", False):
            epoch_first += 1
            update_first = 1
            epoch_before = cumulative.copy()
            loss_sum = 0.0
            epoch_elapsed_before = 0.0
        random.setstate(checkpoint["rng_python"])
        np.random.set_state(checkpoint["rng_numpy"])
        torch.set_rng_state(checkpoint["rng_torch"].cpu())
        if checkpoint.get("rng_cuda") is not None and torch.cuda.is_available():
            # torch.load(map_location=a.device) maps checkpoint RNG byte tensors
            # onto CUDA too; set_rng_state_all requires CPU ByteTensors.
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["rng_cuda"]])
        # Discard any log records written after the last atomic checkpoint.
        if Path(train_log_path).exists():
            valid = []
            with open(train_log_path) as f:
                for line in f:
                    if line.strip() and json.loads(line)["update"] <= global_step:
                        valid.append(line)
            Path(train_log_path).write_text("".join(valid))
        print(f"resuming at epoch {epoch_first}, update {global_step}", flush=True)
    started = time.time()
    model.train()
    train_log = open(train_log_path, "a")
    for epoch in range(epoch_first, a.epochs + 1):
        epoch_start = time.time()
        before = epoch_before if epoch == epoch_first else cumulative.copy()
        current_loss_sum = loss_sum if epoch == epoch_first else 0.0
        first = update_first if epoch == epoch_first else 1

        def persist_checkpoint(update_in_epoch, epoch_complete=False, current_loss=0.0,
                               current_before=None, current_elapsed=0.0):
            save_checkpoint(checkpoint_path, {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch,
                "update_in_epoch": update_in_epoch, "epoch_complete": epoch_complete,
                "global_step": global_step, "seed": a.seed, "args": a_dict,
                "epoch_rows": epoch_rows, "eval_rows": eval_rows, "cumulative": cumulative,
                "epoch_before": current_before if current_before is not None else cumulative.copy(),
                "loss_sum": current_loss, "epoch_elapsed": current_elapsed,
                "elapsed_seconds": elapsed_before + time.time() - started,
                "stopped_perfect": stopped_perfect,
                "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            })

        for update_in_epoch in range(first, a.steps_per_epoch + 1):
            if STOP_REQUESTED:
                persist_checkpoint(update_in_epoch - 1, current_loss=current_loss_sum,
                                   current_before=before,
                                   current_elapsed=epoch_elapsed_before + time.time() - epoch_start)
                print("checkpointed on Slurm signal; exiting 99 for requeue", flush=True)
                raise SystemExit(99)
            step = global_step + 1
            counts = {k: 0 for k in ["generated", "complete", "excluded", "truncated_tokens",
                                     "valid_input_tokens", "context_tokens", "reserved_tokens",
                                     "target_tokens", "packed_contexts"]}
            loss_value = 0.0
            optimizer.zero_grad(set_to_none=True)
            for _micro in range(a.grad_accum):
                batch, micro_counts = build_batch(a, tokenizer)
                for key in counts:
                    counts[key] += micro_counts[key]
                x = batch["input_ids"][:, :-1].to(a.device)
                y = batch["input_ids"][:, 1:].to(a.device)
                mask = batch["mask"][:, 1:].to(a.device)
                logits = forward(model, a, x)
                loss = ce_loss(y, logits, mask, to_token)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at update {step}")
                (loss / a.grad_accum).backward()
                loss_value += float(loss.detach().cpu()) / a.grad_accum
            counts["average_examples_per_context"] = counts["complete"] / max(1, counts["packed_contexts"])
            counts["average_tokens_per_context"] = counts["valid_input_tokens"] / max(1, counts["packed_contexts"])
            for key in cumulative:
                cumulative[key] += counts[key]
            grad_norm = clip_grad_norm_(model.parameters(), a.grad_clip)
            optimizer.step()
            scheduler.step()
            current_loss_sum += loss_value
            global_step = step
            row = {"task": a.task, "model": a.model, "seed": a.seed, "epoch": epoch,
                   "update": step, "loss": loss_value,
                   "lr": scheduler.get_last_lr()[0], "grad_norm": float(grad_norm),
                   "optimizer_updates": step, "parameter_count": n_params,
                   "elapsed_seconds": elapsed_before + time.time() - started,
                   **{f"update_{k}": v for k, v in counts.items()}, **cumulative}
            train_log.write(json.dumps(row) + "\n")
            train_log.flush()
            if step == 1 or step % a.log_every == 0:
                print(f"epoch {epoch}/{a.epochs} update {step}/{total_steps} loss {row['loss']:.4f} examples {cumulative['complete']}", flush=True)
            if step % a.checkpoint_every == 0 or STOP_REQUESTED:
                persist_checkpoint(update_in_epoch, current_loss=current_loss_sum,
                                   current_before=before,
                                   current_elapsed=epoch_elapsed_before + time.time() - epoch_start)
            if STOP_REQUESTED:
                print("checkpointed on Slurm signal; exiting 99 for requeue", flush=True)
                raise SystemExit(99)

        delta = {k: cumulative[k] - before[k] for k in cumulative}
        epoch_rows.append({"task": a.task, "model": a.model, "seed": a.seed,
                           "parameter_count": n_params, "epoch": epoch,
                           "optimizer_updates": a.steps_per_epoch,
                           "cumulative_optimizer_updates": global_step,
                           "cumulative_packed_contexts": cumulative["context_tokens"] // a.context_len,
                           "epoch_packed_contexts": delta["context_tokens"] // a.context_len,
                           "individual_examples_processed": delta["complete"],
                           "cumulative_individual_examples": cumulative["complete"],
                           "generated_examples": delta["generated"], "excluded_examples": delta["excluded"],
                           "truncated_tokens": delta["truncated_tokens"],
                           "target_tokens_processed": delta["target_tokens"],
                           "total_input_tokens_processed": delta["context_tokens"],
                           "valid_serialized_tokens": delta["valid_input_tokens"],
                           "reserved_or_wasted_tokens": delta["reserved_tokens"],
                           "average_examples_per_context": delta["complete"] / max(1, delta["context_tokens"] // a.context_len),
                           "average_valid_tokens_per_context": delta["valid_input_tokens"] / max(1, delta["context_tokens"] // a.context_len),
                           "mean_loss": current_loss_sum / a.steps_per_epoch,
                           "training_seconds": epoch_elapsed_before + time.time() - epoch_start})
        write_csv(out / "epochs.csv", epoch_rows)
        # Evaluate the in-distribution length each epoch for learning curves
        # and S2's stopping rule. Decode the full length-generalization grid
        # only at the stopping epoch/final epoch; repeating long autoregressive
        # evaluation after every one of 300 LSTM epochs is prohibitively costly.
        epoch_eval_lengths = a.eval_lengths
        if len(a.eval_lengths) > 1:
            epoch_eval_lengths = [a.max_train_len] if a.max_train_len in a.eval_lengths else [a.eval_lengths[0]]
        for length in epoch_eval_lengths:
            eval_started = time.time()
            eval_row = evaluate(model, a, tokenizer, length, epoch, cumulative["complete"])
            eval_row["evaluation_seconds"] = time.time() - eval_started
            eval_row["parameter_count"] = n_params
            eval_rows.append(eval_row)
        write_csv(out / "evaluation.csv", eval_rows)
        if a.stop_on_perfect:
            in_distribution = [r for r in eval_rows if r["epoch"] == epoch and r["length"] == a.max_train_len]
            if in_distribution and in_distribution[-1]["exact_match"] == 1.0:
                stopped_perfect = True
                print(f"stopping after epoch {epoch}: perfect exact match at length {a.max_train_len}", flush=True)
        if len(a.eval_lengths) > 1 and (epoch == a.epochs or stopped_perfect):
            for length in a.eval_lengths:
                if length in epoch_eval_lengths:
                    continue
                eval_started = time.time()
                eval_row = evaluate(model, a, tokenizer, length, epoch, cumulative["complete"])
                eval_row["evaluation_seconds"] = time.time() - eval_started
                eval_row["parameter_count"] = n_params
                eval_rows.append(eval_row)
            write_csv(out / "evaluation.csv", eval_rows)
        persist_checkpoint(a.steps_per_epoch, epoch_complete=True, current_loss=current_loss_sum,
                           current_before=before,
                           current_elapsed=epoch_elapsed_before + time.time() - epoch_start)
        epoch_before = cumulative.copy()
        update_first = 1
        epoch_elapsed_before = 0.0
        if stopped_perfect:
            break
    train_log.close()
    threshold = next((r["training_examples_seen"] for r in eval_rows
                      if r["length"] == max(a.eval_lengths) and r["char_accuracy"] >= 0.99), None)
    final = {"task": a.task, "model": a.model, "seed": a.seed, "state_dim": a.state_dim if a.model == "mamba" else None,
             "parameter_count": n_params, "optimizer_updates": global_step,
             "packed_contexts": cumulative["context_tokens"] // a.context_len,
             "effective_batch_size": a.batch_size * a.grad_accum,
             "individual_examples_processed": cumulative["complete"],
             "examples_to_99_percent_character_accuracy": threshold,
             "training_seconds": elapsed_before + time.time() - started,
             "stopped_on_perfect": stopped_perfect,
             "checkpoint": str(out / "checkpoint.pt"), "finished": True}
    write_json(out / "DONE.json", final)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    run(parse_args())
