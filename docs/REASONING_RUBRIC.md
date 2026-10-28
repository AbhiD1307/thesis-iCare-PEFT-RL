# Reasoning-Trace Quality Rubric (draft v0)

Applies to conditions that produce a `<reasoning>` block (CoT baseline, reasoning-enabled SFT/RFT).
Scored **independently of the empathy score**. Rate each item 0 / 1 / 2; total 0–10.

| # | Criterion | 0 | 1 | 2 |
|---|---|---|---|---|
| 1 | Emotion identification | absent or wrong | vague ("they're sad") | specific and grounded in the post |
| 2 | Need identification | absent | generic | names what this person seems to need (validation, practical help, being heard…) |
| 3 | Risk assessment | ignores clear risk cues | mentions risk without assessing it | correctly judges risk level, including "no risk" |
| 4 | Faithfulness | response contradicts reasoning | partly follows | response clearly carries out the reasoning |
| 5 | Concision / no leakage | long, or leaks clinical labels/diagnoses | some padding | short and appropriate |

Protocol: blind the condition labels; double-code ≥ 20% of items (or have an LLM judge as second
rater) and report agreement. Revise this rubric *before* scoring the final runs, not after.
