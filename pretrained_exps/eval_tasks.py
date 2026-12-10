"""Prompt builders for the pretrained evals.

These follow the authors' data_utils.py / test_utils.py (same prompt strings, same answer
post-processing) with three changes:
  1. Every example is seeded from (base_seed, task, length, batch, idx), so all models and
     all prompt variants see exactly the same phone books / C4 windows (paired comparison).
  2. The C4 pool is the first 20k docs of one allenai/c4 train shard (or a local file),
     loaded once, instead of the deprecated "c4" script id with train[:10%] reloaded
     every batch.
  3. Phone-book prompt variants for extension D. The "standard" variant is byte-identical
     to the authors' prompt (2 few-shot entries, "Name: number").

An example is a dict: prompt, label, stop (string the answer is cut at), meta (extra fields
saved to examples.jsonl).
"""

import gzip
import hashlib
import json
import os
import random

# --------------------------------------------------------------------------------------
# seeding


def example_seed(base_seed, task, length, batch, idx):
    key = f"{base_seed}|{task}|{length}|{batch}|{idx}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


# --------------------------------------------------------------------------------------
# phone book

# name -> (separator style, number format, number of few-shot entries, header, query first)
PHONE_BOOK_VARIANTS = {
    # authors' prompt, unchanged
    "standard": dict(sep="colon", numfmt="plain", n_shot=2, header=False, query_first=False),
    # paper text says 1-shot, code uses 2: run both
    "one_shot": dict(sep="colon", numfmt="plain", n_shot=1, header=False, query_first=False),
    "zero_shot": dict(sep="colon", numfmt="plain", n_shot=0, header=False, query_first=False),
    "sep_dash": dict(sep="dash", numfmt="plain", n_shot=2, header=False, query_first=False),
    "sep_is": dict(sep="is", numfmt="plain", n_shot=2, header=False, query_first=False),
    "dashed_number": dict(sep="colon", numfmt="dashed", n_shot=2, header=False, query_first=False),
    "instruction": dict(sep="colon", numfmt="plain", n_shot=2, header=True, query_first=False),
    # tell the model who will be asked about before it reads the book
    "query_first": dict(sep="colon", numfmt="plain", n_shot=2, header=False, query_first=True),
}

PHONE_BOOK_HEADER = (
    "Below is a phone book. Each line gives a person's name and their phone number.\n\n"
)


def _rand_phone(rng):
    # same distribution as the authors: first digit 6-9, then 9 digits 0-9
    return str(rng.randint(6, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(9))


def _fmt_number(num, numfmt):
    if numfmt == "dashed":
        return f"{num[:3]}-{num[3:6]}-{num[6:]}"
    return num


def _entry(name, num, sep):
    if sep == "colon":
        return f"{name}: {num}"
    if sep == "dash":
        return f"{name} - {num}"
    if sep == "is":
        return f"{name}'s phone number is {num}"
    raise ValueError(sep)


def _query(name, sep):
    if sep == "colon":
        return f"{name}:"
    if sep == "dash":
        return f"{name} -"
    if sep == "is":
        return f"{name}'s phone number is"
    raise ValueError(sep)


def sample_phone_book(seed, n_entries):
    """Sample the book itself (names, numbers, which entries are shots/query).
    Variant-independent, so every variant renders the same book."""
    import names  # `names` draws from the global `random` module

    if n_entries < 3:
        raise ValueError("phone book needs at least 3 entries")
    random.seed(seed)
    rng = random.Random(seed)
    people = [names.get_full_name() for _ in range(n_entries)]
    numbers = [_rand_phone(rng) for _ in range(n_entries)]
    idx_fs = rng.sample(range(n_entries), 3)  # like the authors: [shot, shot, query]
    return people, numbers, idx_fs


def render_phone_book(people, numbers, idx_fs, variant):
    v = PHONE_BOOK_VARIANTS[variant]
    lines = [_entry(p, _fmt_number(n, v["numfmt"]), v["sep"]) for p, n in zip(people, numbers)]
    q = idx_fs[2]
    shots = [lines[i] for i in idx_fs[: v["n_shot"]]]

    prompt = ""
    if v["header"]:
        prompt += PHONE_BOOK_HEADER
    if v["query_first"]:
        prompt += f"I will ask for the phone number of {people[q]}.\n\n"
    prompt += "\n".join(lines) + "\n\n"
    if shots:
        prompt += "\n".join(shots) + "\n\n"
    prompt += _query(people[q], v["sep"])
    label = _fmt_number(numbers[q], v["numfmt"])
    return prompt, label, people[q]


def phone_book_example(base_seed, length, batch, idx, variant):
    seed = example_seed(base_seed, "phone_book", length, batch, idx)
    people, numbers, idx_fs = sample_phone_book(seed, length)
    prompt, label, qname = render_phone_book(people, numbers, idx_fs, variant)
    return {
        "prompt": prompt,
        "label": label,
        "stop": "\n",
        "meta": {"seed": seed, "query_name": qname},
    }


def postprocess_phone_book(text):
    return str(text.split("\n")[0].strip())


# --------------------------------------------------------------------------------------
# C4 copy

C4_VARIANTS = ["standard", "random", "shuffled_words"]
# standard       : authors' text_order=standard
# random         : authors' text_order=random (shuffles *tokens*, then decodes)
# shuffled_words : shuffles whitespace-separated words of the decoded window (new)

C4_DEFAULT_REPO = "allenai/c4"
C4_DEFAULT_SHARD = "en/c4-train.00000-of-01024.json.gz"


class C4Pool:
    """A fixed pool of C4 documents, loaded once."""

    def __init__(self, pool_size=20000, local_file=None, repo=C4_DEFAULT_REPO,
                 shard=C4_DEFAULT_SHARD):
        if not local_file:
            # one ~300 MB shard, cached in $HF_HOME (download.sbatch fetches it ahead of time)
            from huggingface_hub import hf_hub_download

            local_file = hf_hub_download(repo, shard, repo_type="dataset")
        opener = gzip.open if local_file.endswith(".gz") else open
        texts = []
        with opener(local_file, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                texts.append(json.loads(line)["text"])
                if len(texts) >= pool_size:
                    break
        if len(texts) < 10:
            raise ValueError(f"C4 pool too small ({len(texts)} docs)")
        self.texts = texts


def c4_copy_example(base_seed, length, batch, idx, variant, pool, tokenizer):
    seed = example_seed(base_seed, "c4_copy", length, batch, idx)
    rng = random.Random(seed)
    # authors: concatenate 10 random docs, take a random window of `length` tokens
    doc_ids = rng.sample(range(len(pool.texts)), 10)
    text = "".join(pool.texts[i] for i in doc_ids)
    ids = tokenizer.encode(text)
    while len(ids) <= length:  # rare: very short docs; keep appending
        text += pool.texts[rng.randrange(len(pool.texts))]
        ids = tokenizer.encode(text)
    start = rng.randrange(0, len(ids) - length)
    window = ids[start:start + length]
    if variant == "random":
        window = rng.sample(window, len(window))
    elif variant not in ("standard", "shuffled_words"):
        raise ValueError(variant)
    t = tokenizer.decode(window).replace("\n", " ").strip()
    if variant == "shuffled_words":
        words = t.split(" ")
        rng.shuffle(words)
        t = " ".join(words)

    first_word = t.split(" ")[0]
    label = " ".join(t.split(" ")[1:])
    prompt = f"{t}\n\n{t}\n\n{first_word}"
    return {
        "prompt": prompt,
        "label": label,
        "stop": "\n\n",
        "meta": {"seed": seed},
    }


def postprocess_c4(text):
    text = text.split("\n\n")[0]
    return text.replace("\n", " ").strip()


# --------------------------------------------------------------------------------------
# SQuAD (authors' bundled, length-bucketed file). Only the authors' prompt.

SQUAD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "dir_counter_lengths", "squad", "dictionary_squad.json")


def squad_examples(num_examples=30, lengths=None):
    """Yields (length_key, idx, example) in the authors' order: per length bucket, the first
    `num_examples` contexts with >= 2 questions; question 1 is the in-context shot."""
    with open(SQUAD_FILE) as f:
        problems = json.load(f)
    keys = list(problems.keys())
    if lengths:
        wanted = {str(x) for x in lengths}
        keys = [k for k in keys if k in wanted]
    for k in keys:
        n = 0
        for context, qa in problems[k].items():
            if len(qa) < 2:
                continue
            q1, a1 = qa[0][0], qa[0][1]
            q, gts = qa[1][0], qa[1][1]
            prompt = (context + "\n\n" + "Question: " + q1 + "\n" + "Answer: " + a1[0]
                      + "\n\n" + "Question: " + q + "\n" + "Answer: ")
            yield k, n, {
                "prompt": prompt,
                "label": gts,  # list of acceptable answers
                "stop": "\n\n",
                "meta": {"question": q},
            }
            n += 1
            if n >= num_examples:
                break


def postprocess_squad(text):
    text = str(text.split("\n\n")[0].strip())
    if "<|endoftext|>" in text:
        text = text.split("<|endoftext|>")[0]
    return text
