"""CPU-only checks of the eval pipeline (no GPU, no downloads). Run:
    python3 -m pytest pretrained_exps/tests -q
"""
import gzip
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import eval_metrics as M  # noqa: E402
import eval_tasks as T  # noqa: E402
import run_eval  # noqa: E402


def test_metrics():
    assert M.exact_match("123", "123") == 1.0
    assert M.char_acc("1243", "1234") == 0.5
    assert M.char_acc("12", "1234") == 0.5
    assert abs(M.char_sim("1234", "124") - 0.75) < 1e-9
    assert M.prefix_frac("1299", "1234") == 0.5
    assert M.digit_acc("612-345-6789", "6123456789") == 1.0
    assert M.char_sim("", "") == 1.0


def test_standard_phone_book_matches_authors_format():
    people = ["A B", "C D", "E F", "G H"]
    nums = ["6000000000", "7000000000", "8000000000", "9000000000"]
    prompt, label, q = T.render_phone_book(people, nums, [1, 3, 0], "standard")
    assert prompt == ("A B: 6000000000\nC D: 7000000000\nE F: 8000000000\nG H: 9000000000"
                      "\n\nC D: 7000000000\nG H: 9000000000\n\nA B:")
    assert label == "6000000000" and q == "A B"


def test_variants_share_the_same_book():
    exs = {v: T.phone_book_example(0, 30, 1, 2, v) for v in T.PHONE_BOOK_VARIANTS}
    assert len({e["meta"]["query_name"] for e in exs.values()}) == 1
    assert len({M.digits(e["label"]) for e in exs.values()}) == 1
    assert exs["standard"]["prompt"] != exs["sep_dash"]["prompt"]
    # deterministic
    assert T.phone_book_example(0, 30, 1, 2, "standard") == exs["standard"]
    assert T.phone_book_example(1, 30, 1, 2, "standard") != exs["standard"]


def _fake_c4(path):
    rng = random.Random(0)
    words = "the cat sat on a mat with blue hats and red bats near big old trees".split()
    with gzip.open(path, "wt") as f:
        for _ in range(50):
            f.write(json.dumps({"text": " ".join(rng.choice(words) for _ in range(80)) + ".\n"}) + "\n")


def _run(tmp_path, *argv):
    run_eval.main(["--results_root", str(tmp_path), "--quiet", *argv])


def _summary(tmp_path, exp, run):
    with open(tmp_path / exp / run / "summary.json") as f:
        return json.load(f)["per_length"]


def test_end_to_end_dummy(tmp_path):
    c4 = tmp_path / "c4.jsonl.gz"
    _fake_c4(c4)
    small = ["--eval_batch_size", "3", "--eval_num_batches", "2"]
    for v in T.PHONE_BOOK_VARIANTS:
        _run(tmp_path, "--model", "dummy/oracle", "--task", "phone_book", "--variant", v, "--lengths", "5", "12", *small)
        s = _summary(tmp_path, "phone_book", f"oracle__{v}")
        assert s["12"]["exact_match"]["mean"] == 1.0, v
    for v in T.C4_VARIANTS:
        _run(tmp_path, "--model", "dummy/oracle", "--task", "c4_copy", "--variant", v, "--lengths", "40", "100",
             "--c4_local_file", str(c4), *small)
        s = _summary(tmp_path, "c4_copy", f"oracle__{v}")
        assert s["100"]["exact_match"]["mean"] == 1.0, v
    _run(tmp_path, "--model", "dummy/noisy", "--task", "c4_copy", "--lengths", "200", "--c4_local_file", str(c4), *small)
    s = _summary(tmp_path, "c4_copy", "noisy__standard")["200"]
    assert s["exact_match"]["mean"] < 0.5 < s["char_sim"]["mean"]
    _run(tmp_path, "--model", "dummy/oracle", "--task", "squad", "--squad_num_examples", "3")
    assert len(_summary(tmp_path, "squad", "oracle__standard")) > 1


def test_resume(tmp_path):
    args = ["--model", "dummy/oracle", "--task", "phone_book", "--lengths", "5", "--eval_batch_size", "2",
            "--eval_num_batches", "2"]
    _run(tmp_path, *args)
    path = tmp_path / "phone_book" / "oracle__standard" / "examples.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:2]) + "\n" + lines[2][:10])  # simulate a kill mid-write
    (path.parent / "COMPLETE").unlink()
    _run(tmp_path, *args)
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{\"length")]
    assert len({(r["batch"], r["idx"]) for r in recs}) == 4
    assert _summary(tmp_path, "phone_book", "oracle__standard")["5"]["n"] == 4
    _run(tmp_path, *args)  # finished run is skipped
    assert len(path.read_text().splitlines()) == 4
