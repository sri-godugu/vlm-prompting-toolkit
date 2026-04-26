"""
Evaluation metrics for VLM benchmarking.

Implements: BLEU-N, METEOR (approx), ROUGE-L, VQA accuracy, exact match.
All implementations are dependency-light (no NLTK required for basic use).
"""
from __future__ import annotations
import re
import math
from collections import Counter
from typing import List, Optional


# ── Text normalisation ────────────────────────────────────────────────────

_ARTICLES  = {'a', 'an', 'the'}
_PUNCT     = re.compile(r'[^\w\s]')
_CONTRACTIONS = {
    "aren't": "are not", "can't": "cannot", "couldn't": "could not",
    "didn't": "did not", "doesn't": "does not", "don't": "do not",
    "hadn't": "had not", "hasn't": "has not", "haven't": "have not",
    "isn't": "is not", "it's": "it is", "shouldn't": "should not",
    "that's": "that is", "there's": "there is", "they're": "they are",
    "wasn't": "was not", "weren't": "were not", "what's": "what is",
    "won't": "will not", "wouldn't": "would not", "you're": "you are",
}


def normalize_answer(text: str) -> str:
    """VQA-style normalisation: lowercase, expand contractions, strip articles & punct."""
    text = text.lower().strip()
    for contraction, expansion in _CONTRACTIONS.items():
        text = text.replace(contraction, expansion)
    text = _PUNCT.sub('', text)
    tokens = [w for w in text.split() if w not in _ARTICLES]
    return ' '.join(tokens).strip()


# ── VQA accuracy ─────────────────────────────────────────────────────────

def vqa_accuracy(pred: str, gt_answers: List[str]) -> float:
    """
    VQA v2 evaluation: min(# of annotators who said pred / 3, 1).
    Expects gt_answers as a list of individual annotator answers.
    """
    pred_norm = normalize_answer(pred)
    matches   = sum(1 for a in gt_answers if normalize_answer(a) == pred_norm)
    return min(matches / 3.0, 1.0)


def exact_match(pred: str, gt_answers: List[str]) -> bool:
    pred_norm = normalize_answer(pred)
    return any(normalize_answer(a) == pred_norm for a in gt_answers)


# ── BLEU ─────────────────────────────────────────────────────────────────

def _ngrams(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))


def bleu_score(hypothesis: str, references: List[str], n: int = 4) -> float:
    """Corpus-level BLEU-N score (single sentence, multiple references)."""
    hyp_tokens = hypothesis.lower().split()
    ref_tokens = [r.lower().split() for r in references]

    if not hyp_tokens:
        return 0.0

    # Clipped n-gram precision for each order 1..n
    log_score = 0.0
    for k in range(1, n + 1):
        hyp_ng = _ngrams(hyp_tokens, k)
        clipped_count = total_count = 0
        for ng, cnt in hyp_ng.items():
            total_count += cnt
            max_ref_cnt  = max(_ngrams(rt, k)[ng] for rt in ref_tokens)
            clipped_count += min(cnt, max_ref_cnt)
        if total_count == 0 or clipped_count == 0:
            return 0.0
        log_score += math.log(clipped_count / total_count)

    # Brevity penalty
    hyp_len = len(hyp_tokens)
    best_ref_len = min(len(rt) for rt in ref_tokens,
                        key=lambda l: (abs(l - hyp_len), l))
    bp = 1.0 if hyp_len >= best_ref_len else math.exp(1 - best_ref_len / hyp_len)

    return round(bp * math.exp(log_score / n), 4)


# ── METEOR (approx) ───────────────────────────────────────────────────────

def meteor_score(hypothesis: str, references: List[str]) -> float:
    """
    Approximate METEOR: harmonic mean of unigram precision and recall
    with a fragmentation penalty.
    """
    hyp_tokens = set(hypothesis.lower().split())
    best = 0.0
    for ref in references:
        ref_tokens = set(ref.lower().split())
        if not hyp_tokens or not ref_tokens:
            continue
        tp = len(hyp_tokens & ref_tokens)
        if tp == 0:
            continue
        prec = tp / len(hyp_tokens)
        rec  = tp / len(ref_tokens)
        fmean = (10 * prec * rec) / max(rec + 9 * prec, 1e-9)
        # Simple fragmentation penalty (approximation)
        frag  = 0.5 * (tp / max(len(hyp_tokens), 1)) ** 3
        score = fmean * (1 - frag)
        best  = max(best, score)
    return round(best, 4)


# ── ROUGE-L ───────────────────────────────────────────────────────────────

def _lcs_length(x: List, y: List) -> int:
    m, n = len(x), len(y)
    dp   = [[0] * (n + 1) for _ in range(2)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i-1] == y[j-1]:
                dp[i%2][j] = dp[(i-1)%2][j-1] + 1
            else:
                dp[i%2][j] = max(dp[(i-1)%2][j], dp[i%2][j-1])
    return dp[m%2][n]


def rouge_l(hypothesis: str, reference: str) -> float:
    """Sentence-level ROUGE-L F1."""
    hyp = hypothesis.lower().split()
    ref = reference.lower().split()
    if not hyp or not ref:
        return 0.0
    lcs   = _lcs_length(hyp, ref)
    prec  = lcs / len(hyp)
    rec   = lcs / len(ref)
    if prec + rec == 0:
        return 0.0
    return round(2 * prec * rec / (prec + rec), 4)


# ── Aggregate utilities ───────────────────────────────────────────────────

def aggregate_scores(score_dicts: List[dict]) -> dict:
    """Compute mean of each metric across a list of per-sample score dicts."""
    if not score_dicts:
        return {}
    keys = score_dicts[0].keys()
    return {
        k: round(sum(d.get(k, 0) for d in score_dicts) / len(score_dicts), 4)
        for k in keys
    }
