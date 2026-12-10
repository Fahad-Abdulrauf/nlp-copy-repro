"""Pretrained evals with char-level metrics and prompt variants.
Results go to results/fahad/<exp>/<run>/; rerunning the same command resumes.

  python3 pretrained_exps/run_eval.py --model state-spaces/mamba-370m --task phone_book --lengths 20 40 80
  python3 pretrained_exps/run_eval.py --model dummy/noisy --task phone_book --lengths 10 20   # CPU check
"""

import argparse
import csv
import datetime
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.dirname(HERE)

import eval_metrics  # noqa: E402
import eval_models  # noqa: E402
import eval_tasks  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help=f"HF id, one of: {', '.join(eval_models.KNOWN_MODELS)}")
    p.add_argument("--task", required=True, choices=["phone_book", "c4_copy", "squad"])
    p.add_argument("--variant", default="standard",
                   help="phone_book: " + ", ".join(eval_tasks.PHONE_BOOK_VARIANTS)
                   + " | c4_copy: " + ", ".join(eval_tasks.C4_VARIANTS) + " | squad: standard")
    p.add_argument("--lengths", type=int, nargs="+",
                   help="phone_book: entries in the book; c4_copy: tokens to copy; squad: "
                        "length buckets from the bundled json (default: all)")
    p.add_argument("--eval_batch_size", type=int, default=32, help="authors' default 32")
    p.add_argument("--eval_num_batches", type=int, default=3, help="authors' default 3 (mean/std over batches)")
    p.add_argument("--squad_num_examples", type=int, default=30, help="authors' default 30 per bucket")
    p.add_argument("--seed", type=int, default=0, help="base seed; same seed = same prompts for every model")
    p.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16", "bf16"],
                   help="auto = authors' setup: Mamba-family fp16, Pythia fp32")
    p.add_argument("--strip_eos", action="store_true",
                   help="cut predictions at <|endoftext|> (authors only do this for squad)")
    p.add_argument("--c4_pool_size", type=int, default=20000)
    p.add_argument("--c4_local_file", default=None, help="jsonl(.gz) with a 'text' field, instead of downloading")
    p.add_argument("--results_root", default=os.path.join(REPO, "results", "fahad"))
    p.add_argument("--exp", default=None, help="experiment folder name (default: task)")
    p.add_argument("--run", default=None, help="run folder name (default: <model>__<variant>)")
    p.add_argument("--save_prompts", action="store_true", help="also store full prompts (large)")
    p.add_argument("--overwrite", action="store_true", help="delete earlier results of this run first")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    if args.task == "phone_book" and args.variant not in eval_tasks.PHONE_BOOK_VARIANTS:
        p.error(f"unknown phone_book variant {args.variant}")
    if args.task == "c4_copy" and args.variant not in eval_tasks.C4_VARIANTS:
        p.error(f"unknown c4_copy variant {args.variant}")
    if args.task == "squad" and args.variant != "standard":
        p.error("squad only has the standard prompt")
    if args.task != "squad" and not args.lengths:
        p.error("--lengths is required for phone_book and c4_copy")
    if args.model not in eval_models.KNOWN_MODELS:
        print(f"WARNING: {args.model} is not in the tested model list; trying anyway", flush=True)
    return args




def env_info():
    info = {"python": platform.python_version(), "host": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    for mod in ["torch", "transformers", "mamba_ssm", "causal_conv1d", "flash_attn", "datasets", "names"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except Exception:
        pass
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        info["git_commit"] = None
    return info


def load_done(path):
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # half-written last line after a kill
                    continue
                done[(str(r["length"]), r["batch"], r["idx"])] = r
    return done


def iter_examples(args, tokenizer):
    if args.task == "squad":
        for k, i, ex in eval_tasks.squad_examples(args.squad_num_examples, args.lengths):
            yield k, 0, i, ex
        return
    pool = None
    if args.task == "c4_copy":
        key = (args.c4_pool_size, args.c4_local_file)
        if key not in _c4_pools:
            _c4_pools[key] = eval_tasks.C4Pool(*key)
        pool = _c4_pools[key]
    for L in args.lengths:
        for b in range(args.eval_num_batches):
            for i in range(args.eval_batch_size):
                if args.task == "phone_book":
                    ex = eval_tasks.phone_book_example(args.seed, L, b, i, args.variant)
                else:
                    ex = eval_tasks.c4_copy_example(args.seed, L, b, i, args.variant, pool, tokenizer)
                yield L, b, i, ex


def score(args, pred, label):
    if args.task == "squad":
        from qa_evaluation_utils import exact_match_score, f1_score, metric_max_over_ground_truths

        return {
            "em": float(metric_max_over_ground_truths(exact_match_score, pred, label)),
            "f1": float(metric_max_over_ground_truths(f1_score, pred, label)),
            "char_sim": max(eval_metrics.char_sim(pred, g) for g in label),
        }
    return eval_metrics.all_metrics(pred, label, args.task)


def max_new_tokens(args, n_prompt):
    if args.task == "phone_book":
        return 50  # authors: max_length = prompt + 50
    if args.task == "c4_copy":
        return int(1.5 * n_prompt) + 50 - n_prompt  # authors: max_length = 1.5*prompt + 50
    return 200  # squad


def postprocess(args, text):
    if args.strip_eos and "<|endoftext|>" in text:
        text = text.split("<|endoftext|>")[0]
    if args.task == "phone_book":
        return eval_tasks.postprocess_phone_book(text)
    if args.task == "c4_copy":
        return eval_tasks.postprocess_c4(text)
    return eval_tasks.postprocess_squad(text)


def summarize(records, task):
    # authors' mean/std over batch means, plus mean/sem over all examples
    by_len = {}
    for r in records:
        by_len.setdefault(str(r["length"]), []).append(r)
    out = {}
    for L, rs in by_len.items():
        metrics = list(rs[0]["metrics"].keys())
        entry = {"n": len(rs), "over_context_frac": sum(r["over_context"] for r in rs) / len(rs),
                 "mean_prompt_tokens": sum(r["n_prompt_tokens"] for r in rs) / len(rs)}
        for m in metrics:
            vals = [r["metrics"][m] for r in rs]
            batches = {}
            for r in rs:
                batches.setdefault(r["batch"], []).append(r["metrics"][m])
            bmeans = [sum(v) / len(v) for v in batches.values()]
            bm = sum(bmeans) / len(bmeans)
            bstd = math.sqrt(sum((x - bm) ** 2 for x in bmeans) / len(bmeans))  # np.std (ddof=0)
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
            entry[m] = {"mean_over_batches": bm, "std_over_batches": bstd, "num_batches": len(bmeans),
                        "mean": mean, "sem": sd / math.sqrt(len(vals))}
        out[L] = entry

    def sort_key(k):
        try:
            return (0, float(k))
        except ValueError:
            return (1, k)

    return {k: out[k] for k in sorted(out, key=sort_key)}


def write_summary(run_dir, args, records):
    summ = summarize(records, args.task)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump({"model": args.model, "task": args.task, "variant": args.variant, "per_length": summ}, f, indent=2)
    with open(os.path.join(run_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "task", "variant", "length", "metric", "mean_over_batches", "std_over_batches",
                    "mean", "sem", "n", "over_context_frac", "mean_prompt_tokens"])
        for L, e in summ.items():
            for m, v in e.items():
                if isinstance(v, dict):
                    w.writerow([args.model, args.task, args.variant, L, m, v["mean_over_batches"],
                                v["std_over_batches"], v["mean"], v["sem"], e["n"], e["over_context_frac"],
                                e["mean_prompt_tokens"]])
    return summ


_models = {}  # loaded models, reused when run_many.py runs several configs in one process
_c4_pools = {}


def get_model(model_id, dtype):
    if (model_id, dtype) not in _models:
        if _models:  # one model on the GPU at a time
            _models.clear()
            import gc

            gc.collect()
            if not model_id.startswith("dummy/"):
                import torch

                torch.cuda.empty_cache()
        t0 = time.time()
        _models[(model_id, dtype)] = eval_models.load(model_id, dtype)
        print(f"loaded {model_id} dtype={_models[(model_id, dtype)][2]} in {time.time() - t0:.0f}s", flush=True)
    return _models[(model_id, dtype)]


def main(argv=None):
    args = parse_args(argv)
    exp = args.exp or args.task
    run = args.run or f"{eval_models.short_name(args.model)}__{args.variant}"
    run_dir = os.path.join(args.results_root, exp, run)
    os.makedirs(run_dir, exist_ok=True)
    ex_path = os.path.join(run_dir, "examples.jsonl")
    marker = os.path.join(run_dir, "COMPLETE")
    if args.overwrite:
        for f in (ex_path, marker):
            if os.path.exists(f):
                os.remove(f)
    if os.path.exists(marker):
        print(f"skip, already complete: {run_dir}", flush=True)
        return
    done = load_done(ex_path)
    if os.path.exists(ex_path):  # rewrite without any half-written line from a killed job
        with open(ex_path, "w") as f:
            for r in done.values():
                f.write(json.dumps(r) + "\n")
    print(f"run dir: {run_dir} ({len(done)} examples already done)", flush=True)

    t0 = time.time()
    gen, tok, dtype = get_model(args.model, args.dtype)

    cfg = {"args": vars(args), "resolved_dtype": dtype, "exp": exp, "run": run,
           "started": datetime.datetime.now().isoformat(timespec="seconds"), "env": env_info()}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    records = list(done.values())
    cur_len = None
    with open(ex_path, "a") as fout:
        for L, b, i, ex in iter_examples(args, tok):
            if cur_len is not None and L != cur_len:
                print_len(args, cur_len, records)
            cur_len = L
            if (str(L), b, i) in done:
                continue
            ids = tok.encode(ex["prompt"])
            t1 = time.time()
            new_ids = gen.generate(ids, max_new_tokens(args, len(ids)), stop=ex["stop"],
                                   suppress_eos_first=(args.task == "squad"))
            raw = tok.decode(new_ids)
            pred = postprocess(args, raw)
            rec = {"length": L, "batch": b, "idx": i, "label": ex["label"], "pred": pred,
                   "metrics": score(args, pred, ex["label"]), "n_prompt_tokens": len(ids),
                   "n_new_tokens": len(new_ids), "over_context": len(ids) > eval_models.TRAIN_CONTEXT,
                   "time_s": round(time.time() - t1, 3), **ex["meta"]}
            if args.save_prompts:
                rec["prompt"] = ex["prompt"]
                rec["raw_output"] = raw
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            records.append(rec)
            if not args.quiet:
                m = rec["metrics"]
                key = "em" if args.task == "squad" else "exact_match"
                print(f"len {L} b{b} #{i}: {key}={m[key]:.0f} char_sim={m['char_sim']:.3f} "
                      f"tokens={len(ids)} t={rec['time_s']}s", flush=True)
    if cur_len is not None:
        print_len(args, cur_len, records)

    write_summary(run_dir, args, records)
    open(marker, "w").close()
    print(f"DONE in {time.time() - t0:.0f}s -> {run_dir}", flush=True)


def print_len(args, L, records):
    rs = [r for r in records if str(r["length"]) == str(L)]
    if not rs:
        return
    e = summarize(rs, args.task)[str(L)]
    parts = [f"{m}={v['mean_over_batches']:.3f}±{v['std_over_batches']:.3f}" for m, v in e.items() if isinstance(v, dict)]
    print(f"== {args.task}/{args.variant} {args.model} len {L} (n={e['n']}, "
          f"over_ctx={e['over_context_frac']:.2f}): " + " ".join(parts), flush=True)


if __name__ == "__main__":
    main()
