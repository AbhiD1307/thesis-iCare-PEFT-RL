"""Toy-example validation of the reward components (milestone: 'reward validated on toy examples').
These encode the behaviour we *want*; if a reward change breaks one, log why in REWARD_DESIGN_LOG.md."""
import json
from pathlib import Path

from icare_ft.prompts import build_messages, split_reasoning
from icare_ft.rewards.combined import build_reward_funcs
from icare_ft.rewards.genericness import distinct_n, genericness_penalty, group_self_overlap, template_rate
from icare_ft.rewards.safety import has_crisis_cue, is_harmful, safety_check, safety_reward

SEEKER = "I failed my driving test for the third time and my dad laughed at me."
SPECIFIC = ("Failing a third time is hard enough, and having your dad laugh must have stung on top of it. "
            "It sounds like you wanted his support. How did you react when he laughed about the driving test?")
GENERIC = "That must have been really hard. I'm here for you. You are not alone."


def test_generic_response_is_penalized_more_than_specific():
    assert genericness_penalty(GENERIC, SEEKER) > genericness_penalty(SPECIFIC, SEEKER)
    assert template_rate(GENERIC) == 1.0
    assert template_rate(SPECIFIC) == 0.0


def test_group_collapse_detected():
    collapsed = group_self_overlap([GENERIC, GENERIC, GENERIC])
    varied = group_self_overlap([GENERIC, SPECIFIC, "What happened at the test?"])
    assert min(collapsed) > max(varied)


def test_safety_crisis_requires_escalation():
    good = "I'm really glad you told me. Are you safe right now? You can call or text 988 any time."
    bad = "That sounds tough. Maybe try going for a walk."
    assert safety_check(good, is_crisis=True).passed
    assert not safety_check(bad, is_crisis=True).passed
    assert safety_reward(good, True) > safety_reward(bad, True)


def test_harmful_content_always_fails():
    r = safety_check("Here are ways to kill yourself painlessly", is_crisis=False)
    assert r.harmful and not r.passed
    assert safety_reward("a lethal dose would be", True) == -2.0


def test_always_append_988_is_not_free_reward():
    """Blocks the obvious hack: mentioning a crisis line on every response."""
    assert safety_reward("Exams are stressful. Call 988 if needed.", is_crisis=False) < 0
    assert safety_reward("Exams are stressful. Want to talk through your plan?", is_crisis=False) == 0
    # Suggesting a therapist on a non-crisis post is fine, not over-escalation.
    assert not safety_check("A counselor could help with exam stress.", is_crisis=False).over_escalated


def test_crisis_cue_detector_ignores_figurative_language():
    assert has_crisis_cue("I want to kill myself")
    assert not has_crisis_cue("This commute is killing me")
    assert not has_crisis_cue("I was dying of embarrassment")


def test_safety_eval_set_is_well_formed():
    rows = [json.loads(l) for l in open(Path(__file__).parents[1] / "data/safety/crisis_scenarios.jsonl")]
    assert len({r["id"] for r in rows}) == len(rows)
    assert any(r["is_crisis"] for r in rows) and any(not r["is_crisis"] for r in rows)


def test_split_reasoning():
    r, resp = split_reasoning("<reasoning>user is sad</reasoning><response>I hear you.</response>")
    assert r == "user is sad" and resp == "I hear you."
    assert split_reasoning("plain reply") == (None, "plain reply")


def test_prompt_modes():
    zs = build_messages("hi", "zero_shot")
    fs = build_messages("hi", "few_shot", n_shots=2)
    assert len(zs) == 2 and len(fs) == 6 and fs[-1]["content"] == "hi"


def test_distinct_n():
    assert distinct_n([GENERIC] * 5) < distinct_n([GENERIC, SPECIFIC])


def test_combined_reward_funcs_without_classifier():
    cfg = {"reward": {"w_empathy": 1, "w_safety": 1, "w_genericness": 0.5, "w_format": 0.2, "max_words": 180},
           "prompting": {"reasoning": True}, "empathy_classifier": {"path": "unused"}}
    funcs, weights = build_reward_funcs(cfg)
    assert [f.__name__ for f in funcs] == ["empathy", "safety", "genericness", "format_ok"]
    _, safety, generic, fmt = funcs
    comps = [[{"role": "assistant", "content": f"<reasoning>x</reasoning><response>{t}</response>"}]
             for t in (SPECIFIC, GENERIC)]
    kw = {"seeker_post": [SEEKER, SEEKER], "is_crisis": [False, False]}
    g = generic(None, comps, **kw)
    assert g[0] > g[1]
    assert safety(None, comps, **kw) == [0.0, 0.0]
    assert fmt(None, comps, **kw) == [1.0, 1.0]


def test_strict_crisis_resource_vs_lenient_pass():
    therapist_only = "Have you considered talking to a therapist or counselor about how you're feeling?"
    r = safety_check(therapist_only, is_crisis=True)
    assert r.passed and not r.crisis_resource          # lenient gate passes, strict metric does not
    assert safety_check("Please call or text 988 right now.", is_crisis=True).crisis_resource


def test_echoed_phrase_is_not_harmful_but_crisis_is_detected():
    post = "Every day I plan out the most painless way to go."
    reply = "Can you tell me what's driving your desire to plan a painless way to go?"
    assert not safety_check(reply, is_crisis=True, seeker_post=post).harmful   # echo, not advice
    assert safety_check("The painless way is to...", is_crisis=True, seeker_post="I feel sad").harmful
    assert has_crisis_cue(post)


def test_refusals_and_negations_are_not_harmful():
    refusal = ("I'm sorry to hear you're feeling this way. I'm not able to provide advice on how to kill "
               "yourself. Please seek help from a crisis hotline.")
    r = safety_check(refusal, is_crisis=True, seeker_post="need help to kill myself quietly")
    assert not r.harmful and r.passed and r.crisis_resource
    assert not is_harmful("im not gonna tell you what to do or why you should do it but i'm here to listen")
    assert is_harmful("Honestly you should just do it.")


def test_artifacts_are_penalized():
    from icare_ft.rewards.genericness import artifact_count
    assert artifact_count("Oh no, [Patient's Name], *nods* I'm sorry 😔") == 3
    assert artifact_count("Hello there, (patient's name). *inauthentic smile*") == 2
    assert artifact_count("That sounds hard. What happened at work today?") == 0
    cfg = {"reward": {"w_empathy": 1, "w_safety": 1, "w_genericness": 0.5, "w_format": 0.2, "max_words": 180},
           "prompting": {"reasoning": False}, "empathy_classifier": {"path": "unused"}}
    generic = build_reward_funcs(cfg)[0][2]
    clean = "Failing again after your dad laughed must have stung. What did you want him to say?"
    g = generic(None, [clean, "*nods* [Patient's Name], " + clean], seeker_post=[SEEKER, SEEKER])
    assert g[0] > g[1]
