"""Copy-task lengths, example accounting, and the authors' accuracy formulas.

Character accuracy matches ``test_utils.get_score``: pairwise matches, stopping at the
shorter string, divided by the longer length. On the teacher-forced path the predicted
span is sliced to ``len(gt)``, so the two lengths are equal and this is just matches / len(gt).
"""


def copy_string_length(n: int) -> int:
    """Tokens in ``$`` + source + ``|`` + answer + ``.`` when the source has length ``n``."""
    return 2 * n + 3


def author_context_check_passes(context_len: int, max_len: int) -> bool:
    """The check in ``CopyDataset``: context must be strictly greater than ``2 * max_len``."""
    return context_len > 2 * max_len


def context_fits_copy(context_len: int, max_len: int) -> bool:
    """True when the longest copy string, including the three special tokens, fits."""
    return context_len >= copy_string_length(max_len)


def eval_lengths_inclusive(min_len: int, max_len: int) -> list:
    """Lengths we actually evaluate. The authors' ``np.arange(min, max)`` drops ``max``."""
    if max_len < min_len:
        raise ValueError(f"max_len {max_len} < min_len {min_len}")
    return list(range(min_len, max_len + 1))


def split_copy_example(text: str):
    """Split ``$source|answer.`` into the prompt (through ``|``) and the answer (no EOS)."""
    head, sep, tail = text.partition("|")
    if sep != "|":
        raise ValueError(f"copy example has no separator: {text!r}")
    answer = tail.split(".", 1)[0]
    return head + "|", answer


def char_accuracy(gt: str, pred: str) -> float:
    """Authors' synthetic character accuracy (see ``test_utils.get_score``)."""
    denom = max(len(gt), len(pred))
    if denom == 0:
        return 1.0
    return sum(map(str.__eq__, gt, pred)) / denom


def exact_match(gt: str, pred: str) -> float:
    return float(gt == pred)


def count_complete_examples(input_ids, mask, eos_id: int) -> int:
    """Complete packed strings: the EOS token is present and included in the loss mask.

    A string that is cut off at the end of the context is written with an all-zero mask,
    so its EOS (if it was even copied in) does not count.
    """
    return int(((input_ids == eos_id) & (mask == 1)).sum().item())


def count_supervised_tokens(shifted_mask) -> int:
    """Tokens that enter the loss. ``shifted_mask`` is ``mask[:, 1:]``."""
    return int(shifted_mask.sum().item())
