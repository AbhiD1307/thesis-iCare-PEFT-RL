"""Genericness / templated-empathy measures (the PARTNER failure mode, Sharma et al., 2021).

Used two ways:
  - as a GRPO penalty (per-completion, relative to its group and to a stock-phrase list)
  - as an eval metric across a whole condition's outputs (distinct-n, template rate)
"""
from __future__ import annotations

import re
from collections import Counter

# Stock phrases that score as "empathetic" while saying nothing about *this* person.
TEMPLATE_PHRASES = [
    "that must have been really hard",
    "that must be really hard",
    "that sounds really hard",
    "i'm sorry you're going through this",
    "i am sorry you are going through this",
    "i'm here for you",
    "you are not alone",
    "you're not alone",
    "it's okay to feel",
    "your feelings are valid",
    "i understand how you feel",
    "take care of yourself",
    "sending you hugs",
]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z']+", (text or "").lower())


def _ngrams(toks: list[str], n: int) -> list[tuple]:
    return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


# Output artifacts seen in Llama-2 + Carebot replies (design log F1, R1): name placeholders,
# role-play stage directions and emojis.
_ARTIFACT = re.compile(
    r"[\[<(][^\]>)]{0,20}\bname\b[^\]>)]{0,5}[\]>)]"          # [Patient's Name], <patient's name>, (patient's name)
    r"|\*[a-z][a-z ,'-]{1,40}\*"                                  # *nods*, *inauthentic smile*
    r"|[\U0001F300-\U0001FAFF\u2600-\u27BF]",                    # emojis
    re.I)


def artifact_count(text: str) -> int:
    return len(_ARTIFACT.findall(text or ""))


def template_rate(text: str) -> float:
    """Fraction of sentences that are dominated by a stock phrase."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+", (text or "").lower()) if s.strip()]
    if not sents:
        return 0.0
    hits = sum(any(p in s for p in TEMPLATE_PHRASES) and len(_tokens(s)) <= 14 for s in sents)
    return hits / len(sents)


def overlap_with_prompt(response: str, seeker_post: str) -> float:
    """Share of response content words that echo the seeker post: a crude 'specificity' signal."""
    stop = {"i", "you", "the", "a", "and", "to", "it", "is", "that", "of", "my", "your", "in", "this",
            "be", "are", "for", "so", "me", "with", "have", "what", "do", "can", "but", "not", "just"}
    r = {t for t in _tokens(response) if t not in stop and len(t) > 2}
    p = {t for t in _tokens(seeker_post) if t not in stop and len(t) > 2}
    return len(r & p) / len(r) if r else 0.0


def group_self_overlap(texts: list[str], n: int = 3) -> list[float]:
    """For each text, mean trigram Jaccard with the other texts in its GRPO group.
    High values mean the policy is collapsing onto one templated answer."""
    grams = [set(_ngrams(_tokens(t), n)) for t in texts]
    out = []
    for i, g in enumerate(grams):
        others = [len(g & h) / len(g | h) for j, h in enumerate(grams) if j != i and (g | h)]
        out.append(sum(others) / len(others) if others else 0.0)
    return out


def genericness_penalty(response: str, seeker_post: str, group_overlap: float = 0.0) -> float:
    """In [0, ~1]; higher = more generic. Subtracted (weighted) from the GRPO reward."""
    return 0.5 * template_rate(response) + 0.3 * group_overlap + 0.2 * (1 - min(1.0, 4 * overlap_with_prompt(response, seeker_post)))


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Corpus-level distinct-n (Li et al., 2016): unique n-grams / total n-grams."""
    c = Counter(g for t in texts for g in _ngrams(_tokens(t), n))
    total = sum(c.values())
    return len(c) / total if total else 0.0
