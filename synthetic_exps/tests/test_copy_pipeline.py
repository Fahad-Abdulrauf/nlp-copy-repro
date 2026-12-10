"""CPU checks for the synthetic copy pipeline. No GPU and no mamba-ssm.

    python3 -m pytest synthetic_exps/tests/test_copy_pipeline.py -q
"""
import os
import string
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import copy_metrics as C  # noqa: E402
from data_utils import (  # noqa: E402
    CopyDataset,
    NumberTokenizer,
    get_tokenizer,
    rand_num,
    sample_str,
)
from test_utils import get_score  # noqa: E402


class Args:
    vocab_size = 26
    eval_task = "copy"
    n_gram = 0


def _tok():
    tokenizer, to_token, to_char = get_tokenizer(Args)
    return tokenizer, to_token, to_char


def test_tokenizer_is_letters_plus_four_specials():
    tokenizer, to_token, to_char = _tok()
    assert len(tokenizer) == 30
    assert to_token["a"] == 0 and to_token["z"] == 25
    assert [to_token[c] for c in "$|.*"] == [26, 27, 28, 29]
    assert to_char[to_token["*"]] == "*"
    text = "$abc|abc."
    ids = tokenizer(text)
    assert tokenizer.decode(ids) == text
    assert isinstance(tokenizer, NumberTokenizer)


def test_random_strings_use_only_the_requested_alphabet():
    np.random.seed(0)
    s = rand_num(200, 3)
    assert len(s) == 200
    assert set(s) <= set("abc")
    np.random.seed(1)
    other = rand_num(40, 26)
    assert set(other) <= set(string.ascii_lowercase)
    assert len(other) == 40


def test_copy_string_format_and_split():
    np.random.seed(2)
    text = sample_str(5, n_gram=0, length_answer=0, task="copy", vocab_size=26)
    assert text[0] == "$" and text.endswith(".")
    src, answer = text[1:].split("|")
    answer = answer[:-1]
    assert src == answer and len(src) == 5
    prompt, ans = C.split_copy_example(text)
    assert prompt == "$" + src + "|" and ans == answer


def test_training_mask_supervises_answer_and_eos_only():
    """Fixed-length pack: two full strings and a zero-masked tail."""
    tokenizer, to_token, _ = _tok()
    n = 4
    context = 25  # 2 * 11 + 3 leftover
    import data_utils

    real = data_utils.sample_str

    def fixed(len1, n_gram, length_answer, task, vocab_size=26):
        assert task == "copy" and len1 == n
        src = "a" * len1
        return f"${src}|{src}."

    data_utils.sample_str = fixed
    try:
        ds = CopyDataset(
            tokenizer,
            vocab_size=26,
            n_gram=0,
            length_answer=0,
            train_task="copy",
            sequence_length=context,
            min_length=n,
            max_length=n,
            batch_size=1,
        )
        batch = ds[0]
    finally:
        data_utils.sample_str = real

    ids = batch["input_ids"][0]
    mask = batch["mask"][0]
    text = batch["input"][0]
    assert len(text) == context
    assert tokenizer.decode(ids) == text

    example = "$aaaa|aaaa."
    assert text.startswith(example + example)
    # $ a a a a |  are the six unsupervised tokens; answer (4) + '.' are supervised.
    assert mask[:11].tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert mask[11:22].tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert mask[22:].tolist() == [0, 0, 0]
    assert C.count_complete_examples(ids.unsqueeze(0), mask.unsqueeze(0), to_token["."]) == 2

    # Shift used by the training loop: position t predicts token t+1.
    y = ids[1:]
    y_mask = mask[1:]
    supervised = tokenizer.decode(y[y_mask == 1])
    assert supervised == "aaaa.aaaa."
    assert C.count_supervised_tokens(y_mask.unsqueeze(0)) == 10
    # The source characters are not in the loss.
    assert "aaaa|" not in supervised


def test_eval_padding_and_answer_mask():
    from data_utils import EvalCopyDataset
    import data_utils

    tokenizer, to_token, _ = _tok()
    n = 3
    context = 20
    real = data_utils.sample_str

    def fixed(len1, n_gram, length_answer, task, vocab_size=26):
        src = "b" * len1
        return f"${src}|{src}."

    data_utils.sample_str = fixed
    try:
        ds = EvalCopyDataset(
            tokenizer,
            to_token,
            vocab_size=26,
            n_gram=0,
            length_answer=0,
            eval_task="copy",
            sequence_length=context,
            min_length=n,
            max_length=n,
            batch_size=2,
        )
        batch = ds[0]
    finally:
        data_utils.sample_str = real

    ids = batch["input_ids"]
    mask = batch["mask"]
    assert ids.shape == (2, context)
    text = "$bbb|bbb."
    assert tokenizer.decode(ids[0][: len(text)]) == text
    assert torch.all(ids[0][len(text) :] == to_token["*"])
    assert mask[0][: len(text)].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1]
    assert torch.all(mask[0][len(text) :] == 0)


def test_get_score_expects_causal_shift():
    """Logit t predicts token t+1, so the answer slice starts at the separator."""
    tokenizer, to_token, _ = _tok()
    text = "$ab|ab."
    context = 12
    ids = tokenizer(text)
    ids = torch.nn.functional.pad(ids, (0, context - len(ids)), value=to_token["*"])
    x = ids.unsqueeze(0)

    pred = torch.empty_like(x)
    pred[0, :-1] = x[0, 1:]
    pred[0, -1] = to_token["*"]
    str_acc, char_acc = get_score(Args, tokenizer, x, pred, 0)
    assert str_acc == 1 and char_acc == 1.0

    # Flip the logit that predicts the second answer character.
    bad = pred.clone()
    sep = text.index("|")
    bad[0, sep + 1] = to_token["z"]
    str_acc, char_acc = get_score(Args, tokenizer, x, bad, 0)
    assert str_acc == 0 and char_acc == 0.5


def test_char_accuracy_formula_when_lengths_differ():
    # zip stops at the shorter string; the denominator is the longer one.
    assert C.char_accuracy("abcd", "abXd") == 0.75
    assert C.char_accuracy("abcd", "abc") == 0.75
    assert C.char_accuracy("abc", "abcd") == 0.75
    assert C.exact_match("abcd", "abcd") == 1.0
    assert C.exact_match("abcd", "abc") == 0.0
    assert C.char_accuracy("", "") == 1.0


def test_author_eval_range_drops_the_endpoint():
    # test_utils.evaluation: lengths = np.arange(min_eval_len, max_eval_len)
    assert list(np.arange(20, 20)) == []
    assert list(np.arange(10, 20))[-1] == 19
    assert C.eval_lengths_inclusive(20, 20) == [20]
    assert C.eval_lengths_inclusive(10, 20)[-1] == 20


def test_context_check_is_short_by_three_special_tokens():
    max_len = 300
    # 601 passes the authors' check and still cannot hold `$` + 300 + `|` + 300 + `.`.
    assert C.author_context_check_passes(601, max_len)
    assert not C.context_fits_copy(601, max_len)
    assert C.copy_string_length(max_len) == 603
    assert C.context_fits_copy(620, max_len)
    assert C.context_fits_copy(420, 30)


def test_lstm_weight_assignment_does_not_install_the_small_tensor():
    """``LSTM.init_weights`` rebinds a temporary list. The real parameter keeps its shape."""
    from model_utils import _lstm_class

    hidden = 32
    model = _lstm_class()(hidden, vocab_size=30, num_layers=1, dropout_rate=0.0)
    weight = model.lstm.weight_ih_l0
    assert isinstance(weight, torch.nn.Parameter)
    # PyTorch stores the four gates stacked: (4H, H). The authors build an (H, H) tensor.
    assert tuple(weight.shape) == (4 * hidden, hidden)
