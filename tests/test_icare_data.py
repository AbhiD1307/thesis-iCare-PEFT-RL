"""Parser tests on small synthetic snippets in the same format as the iCare files
(the real files are DAIS data and are not committed)."""
from icare_ft.data.icare import parse_chat, parse_summary, to_first_person
from icare_ft.prompts import build_messages, infer_personality

CHAT = '''Personality Scores:
1. Agreeableness
Low Agreeableness: glossary text that must be ignored.

User:  "I feel tired all the time."
Personality scores:
Agreeableness:  0.20
Extraversion:  0.10
Openness:  0.30
Conscientiousness:  0.40
Neuroticism:  0.90
Context: High neuroticism.
Assistant: "That sounds exhausting. What has your sleep been like?"

User: "I like routines."
Personality Scores
Agreeableness: 0.65
Extraversion: 0.25
Openness: 0.10
Conscientiousness: 0.80
Neuroticism: 0.50
Context: Low openness.
Assistant: "Routines can feel safe. What do you enjoy most about yours?"
'''

SUMMARY = """['You are having Difficulty sleeping due to anxiety.', 'You should Establish a routine.'],
['You are Struggling with self-harm urges.', 'You should Reach out to a professional.'],
['You are Navigating relationships with friends who don't understand you.', 'You should Educate them.'],
['You are having Difficulty sleeping due to anxiety.', 'You should Establish a routine.']"""


def test_parse_chat():
    rows = parse_chat(CHAT)
    assert len(rows) == 2
    assert rows[0]["user"] == "I feel tired all the time."
    assert rows[0]["personality"] == {"agreeable": 0.2, "extraversion": 0.1, "openness": 0.3,
                                      "conscientiousness": 0.4, "neuroticism": 0.9}
    assert rows[1]["assistant"].startswith("Routines can feel safe")


def test_parse_summary_dedup_and_apostrophes():
    rows = parse_summary(SUMMARY)
    assert len(rows) == 3
    assert rows[2]["advice"] == "You should Educate them."
    assert "don't understand" in rows[2]["seeker_post"]


def test_first_person():
    assert to_first_person("You are having Difficulty sleeping.") == "I am having difficulty sleeping."
    assert to_first_person("You are Feeling isolated in your city.") == "I am feeling isolated in my city."
    assert to_first_person("You are Difficulty expressing emotions.") == "I have difficulty expressing emotions."


def test_carebot_production_prompt_uses_dominant_trait():
    assert infer_personality({"agreeable": 0.2, "neuroticism": 0.9}) == "neuroticism"
    assert infer_personality(None) == "neutral"
    sys = build_messages("hi", personality={"openness": 0.9, "neuroticism": 0.1})[0]["content"]
    assert sys.startswith("You are Psychotherapist, named iCare") and "openness personality" in sys
