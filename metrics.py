"""
Answer-quality metrics, following the official QASPER evaluation:
token-level F1 between predicted and reference answer (max over annotators),
plus Exact Match.
"""
import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p and not g:
        return 1.0
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def _canon(pred: str) -> str:
    """Map verbose yes/no/unanswerable replies to the canonical form."""
    n = normalize_answer(pred)
    if n.startswith("unanswerable") or n.startswith("not mentioned") or \
            "does not contain the answer" in n:
        return "Unanswerable"
    if n in ("yes",) or n.startswith("yes "):
        return "Yes"
    if n in ("no",) or n.startswith("no "):
        return "No"
    return pred


def best_f1(pred: str, golds: list[str]) -> float:
    pred = _canon(pred)
    return max((token_f1(pred, g) for g in golds), default=0.0)


def best_em(pred: str, golds: list[str]) -> float:
    pred = _canon(pred)
    return float(any(normalize_answer(pred) == normalize_answer(g) for g in golds))
