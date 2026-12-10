"""String metrics for the pretrained evals (extension C: char accuracy next to exact match).

All metrics take the post-processed prediction and the ground-truth string, the same
strings the authors' code compares with `gt == pred`.

- exact_match : 1.0 iff pred == gt (the authors' metric, no normalization).
- char_acc    : position-wise char accuracy over len(gt). Missing chars count as wrong.
- char_sim    : 1 - Levenshtein(pred, gt) / max(len(pred), len(gt)). Robust to a
                single dropped/inserted char, which char_acc punishes from that point on.
- prefix_frac : length of the longest correct prefix / len(gt). "How far did it copy
                before the first mistake."
- digit_acc   : char_acc on the digits only (phone book). Ignores formatting (dashes, spaces).
"""

try:  # fast C implementation if available
    from rapidfuzz.distance import Levenshtein as _rf_lev

    def levenshtein(a: str, b: str) -> int:
        return _rf_lev.distance(a, b)

except ImportError:  # pure-python fallback, O(len(a) * len(b))

    def levenshtein(a: str, b: str) -> int:
        if len(a) < len(b):
            a, b = b, a
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def exact_match(pred: str, gt: str) -> float:
    return float(pred == gt)


def char_acc(pred: str, gt: str) -> float:
    if not gt:
        return float(pred == gt)
    return sum(p == g for p, g in zip(pred, gt)) / len(gt)


def char_sim(pred: str, gt: str) -> float:
    denom = max(len(pred), len(gt))
    if denom == 0:
        return 1.0
    return 1.0 - levenshtein(pred, gt) / denom


def prefix_frac(pred: str, gt: str) -> float:
    if not gt:
        return float(pred == gt)
    n = 0
    for p, g in zip(pred, gt):
        if p != g:
            break
        n += 1
    return n / len(gt)


def digits(s: str) -> str:
    return "".join(c for c in s if c.isdigit())


def digit_acc(pred: str, gt: str) -> float:
    return char_acc(digits(pred), digits(gt))


def all_metrics(pred: str, gt: str, task: str) -> dict:
    out = {
        "exact_match": exact_match(pred, gt),
        "char_acc": char_acc(pred, gt),
        "char_sim": char_sim(pred, gt),
        "prefix_frac": prefix_frac(pred, gt),
    }
    if task == "phone_book":
        out["digit_acc"] = digit_acc(pred, gt)
    return out
