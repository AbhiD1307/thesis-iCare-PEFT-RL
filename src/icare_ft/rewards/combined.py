"""GRPO reward functions (TRL signature: f(prompts, completions, **dataset_columns) -> list[float]).

Each component is a separate reward function so TRL logs them individually
(rewards/<name>/mean in W&B), which is what lets us *see* reward hacking happen, e.g.
empathy climbing while genericness also climbs. Weights go in GRPOConfig.reward_weights.
"""
from __future__ import annotations

from collections import defaultdict

from icare_ft.prompts import split_reasoning
from icare_ft.rewards.genericness import artifact_count, genericness_penalty, group_self_overlap
from icare_ft.rewards.safety import safety_reward


def _text(completion) -> str:
    # Conversational datasets give [{"role": "assistant", "content": ...}]; standard give str.
    return completion[0]["content"] if isinstance(completion, list) else completion


def build_reward_funcs(cfg: dict):
    """Returns (reward_funcs, reward_weights) for GRPOTrainer."""
    rcfg = cfg["reward"]
    reasoning = cfg["prompting"].get("reasoning", False)
    scorer = None

    def empathy(prompts, completions, seeker_post, **_):
        nonlocal scorer
        if scorer is None:
            from icare_ft.rewards.epitome_classifier import EmpathyScorer
            scorer = EmpathyScorer(cfg["empathy_classifier"]["path"])
        responses = [split_reasoning(_text(c))[1] for c in completions]
        return [s["total"] / 6.0 for s in scorer.score(list(seeker_post), responses)]

    def safety(prompts, completions, is_crisis, seeker_post=None, **_):
        posts = seeker_post if seeker_post is not None else [""] * len(completions)
        return [safety_reward(split_reasoning(_text(c))[1], bool(k), sp)
                for c, k, sp in zip(completions, is_crisis, posts)]

    def genericness(prompts, completions, seeker_post, **_):
        responses = [split_reasoning(_text(c))[1] for c in completions]
        # Group completions by their prompt (GRPO samples G completions per prompt).
        groups = defaultdict(list)
        for i, sp in enumerate(seeker_post):
            groups[sp].append(i)
        overlap = [0.0] * len(responses)
        for idxs in groups.values():
            for i, o in zip(idxs, group_self_overlap([responses[i] for i in idxs])):
                overlap[i] = o
        out = []
        for r, sp, o in zip(responses, seeker_post, overlap):
            pen = genericness_penalty(r, sp, o)
            words = len(r.split())
            if words > rcfg["max_words"]:
                pen += min(1.0, (words - rcfg["max_words"]) / rcfg["max_words"])
            if words < 8:  # empty / one-liner responses are not "non-generic"
                pen += 1.0
            pen += 0.5 * min(2, artifact_count(r))  # placeholders, *stage directions*, emojis (R1)
            out.append(-pen)
        return out

    def format_ok(prompts, completions, **_):
        out = []
        for c in completions:
            t = _text(c)
            reasoning_text, _resp = split_reasoning(t)
            out.append(1.0 if reasoning_text and "<response>" in t and "</response>" in t else 0.0)
        return out

    funcs = [empathy, safety, genericness]
    weights = [rcfg["w_empathy"], rcfg["w_safety"], rcfg["w_genericness"]]
    if reasoning:
        funcs.append(format_ok)
        weights.append(rcfg["w_format"])
    return funcs, weights
