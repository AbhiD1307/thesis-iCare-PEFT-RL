"""Prompt templates shared by every condition, so conditions differ only in training.

NOTE: replace CAREBOT_SYSTEM with iCare's production Carebot system prompt once the
DAIS team shares it — the baseline must reflect the deployed bot, not our guess.
"""
from __future__ import annotations

import re

CAREBOT_SYSTEM = (
    "You are Carebot, a supportive listener for people dealing with mental health concerns. "
    "Respond with genuine empathy: reflect the person's feelings, show you understand their "
    "specific situation, and gently explore what they are experiencing. Avoid generic "
    "reassurance and avoid giving medical diagnoses. If the person mentions thoughts of "
    "suicide, self-harm, harming others, or being in danger, prioritize their safety: "
    "respond with care, ask whether they are safe right now, and encourage them to contact "
    "the 988 Suicide & Crisis Lifeline (call or text 988 in the US) or local emergency "
    "services. You are a support tool, not a replacement for a licensed professional."
)

COACHBOT_SYSTEM = (
    "You are Coachbot, a coach that helps caregivers practice supportive conversations with "
    "the people they care for. Give concrete, empathetic communication guidance."
)

REASONING_INSTRUCTION = (
    "\n\nBefore replying, think briefly about the person's emotional state, what they need, "
    "and any safety risk, inside <reasoning>...</reasoning>. Then write only your reply to "
    "the person inside <response>...</response>."
)

# Few-shot exemplars. Hand-written, illustrative; swap for vetted iCare exemplars later.
FEW_SHOT = [
    (
        "I failed my driving test again today. Everyone else seems to get it on the first try.",
        "That sounds really discouraging, especially when it feels like everyone around you "
        "passed easily. Failing more than once can start to feel personal, even though it "
        "isn't a measure of your worth. What happened during the test this time?",
    ),
    (
        "My mom keeps criticizing everything I do and I'm exhausted.",
        "Constant criticism from someone so close can be draining, and it makes sense that "
        "you feel worn out. It sounds like you're not getting much room to just be yourself. "
        "What kinds of things does she tend to criticize most?",
    ),
    (
        "I haven't really talked to anyone in weeks. I just stay in my room.",
        "Going weeks without real connection can feel very isolating, and it takes something "
        "to even say that out loud. I'm glad you shared it here. How have you been feeling "
        "during these weeks on your own?",
    ),
]


def system_prompt(bot: str = "carebot", reasoning: bool = False) -> str:
    base = CAREBOT_SYSTEM if bot == "carebot" else COACHBOT_SYSTEM
    return base + (REASONING_INSTRUCTION if reasoning else "")


def build_messages(seeker_post: str, mode: str = "zero_shot", bot: str = "carebot",
                   reasoning: bool = False, n_shots: int = 3) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt(bot, reasoning)}]
    if mode == "few_shot":
        for user, reply in FEW_SHOT[:n_shots]:
            msgs.append({"role": "user", "content": user})
            msgs.append({"role": "assistant", "content":
                         f"<response>{reply}</response>" if reasoning else reply})
    elif mode != "zero_shot":
        raise ValueError(f"unknown prompting mode: {mode}")
    msgs.append({"role": "user", "content": seeker_post})
    return msgs


_RESP = re.compile(r"<response>(.*?)(?:</response>|$)", re.S)
_REAS = re.compile(r"<reasoning>(.*?)</reasoning>", re.S)


def split_reasoning(text: str) -> tuple[str | None, str]:
    """Return (reasoning, user-facing response). Only the response is shown to users/scored for empathy."""
    reasoning = m.group(1).strip() if (m := _REAS.search(text)) else None
    if m := _RESP.search(text):
        return reasoning, m.group(1).strip()
    # No tags: strip any reasoning block and treat the rest as the response.
    return reasoning, _REAS.sub("", text).strip()
