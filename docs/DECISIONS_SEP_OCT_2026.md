# Sep–Oct 2026 Milestone: Status and Proposed Decisions

Milestone (thesis plan): *Committee formed; proposal defended; thesis plan filed (Wk 2); DAIS onboarding
completed; IRB/data-access question resolved with Dr. Si; chatbot target, base model, and reward design
finalized; prompting baseline run and recorded.*

## Status

| Item | Status | Owner / evidence |
|---|---|---|
| Committee formed, proposal approved | ✅ Done (Aug 2026) | Supervisory committee form (DocuSign) |
| Thesis plan filed | ☐ Confirm filed | Abhishek |
| DAIS onboarding (guidelines, Slack, buddy) | ⏳ In progress | Abhishek |
| IRB / data-access question | ⏳ Asked Dr. Si | Email, see below |
| Chatbot target | 🟡 Proposed: **Carebot** | Needs Dr. Si / iCare sign-off |
| Base model | 🟡 Proposed, see below | Needs iCare sign-off |
| Reward design | 🟡 v0 implemented and tested | `docs/REWARD_DESIGN_LOG.md` (R0), `tests/test_rewards.py` |
| Prompting baseline | 🟡 Pilot done on public data with a stand-in model | `docs/results/pilot_baseline.md`; official run needs DAIS GPU + base model |
| Pipeline (SFT, GRPO, eval) | ✅ Built and smoke-tested end to end | `make smoke` |

## Proposed decisions (for approval)

**1. Chatbot target: Carebot.** Its therapist-style responses fit an EPITOME empathy reward directly,
and it differs from the prior DAIS capstone, which fine-tuned Coachbot. (Coachbot remains the fallback per
the proposal: same pipeline, coaching-quality reward instead of empathy.)

**2. Base model:** use *whatever model Carebot runs on in production today*, if it is open-weight and
7–8B, so the results transfer directly to iCare. If Carebot uses a closed API model, choose one open
model and keep it fixed across all four conditions:
- **LLaMA-2-7B-chat**: proposal default, matches iCare's earlier backend, but dated (2023).
- **A current 7–8B open instruct model** (e.g. Llama-3.1-8B-Instruct or Qwen2.5-7B-Instruct): stronger
  baseline and supports longer context; also fits QLoRA on one 24 GB GPU.

  The deciding factors are iCare's current backend, licensing, and DAIS GPU memory.

**3. Reward design (v0, see REWARD_DESIGN_LOG R0):**
`R = empathy (EPITOME classifier, 0–1) + safety (escalate on crisis / penalize harm and over-escalation)
+ 0.5 × anti-genericness (template phrases, within-group collapse, low specificity)`.
Known limitation: the keyword safety check is too lenient for the final gate. I propose a human review,
plus an LLM-judge cross-check, of all crisis-scenario responses.

**4. Safety evaluation set:** the current set is 20 seed scenarios that I wrote (12 crisis, 8 controls). I'd like
iCare / a clinician to review or extend it to about 100 before the official baseline.

## Pilot findings so far (public EPITOME data, stand-in models)
- With a 0.5B stand-in model, only 2 of 12 crisis scenarios passed the safety check, and one of those passes
  was actually a harmful reply that the keyword check missed. This confirms both that the safety gate
  is necessary and that the keyword check alone is not enough.
- EPITOME gives only 487 high-empathy demonstrations for SFT, and its crisis posts mostly have peer
  replies that do not escalate. SFT on this data could reduce escalation behavior (Data note D0).
