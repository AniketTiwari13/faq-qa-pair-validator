"""Statistical and structural feature extractors for Question-Answer pairs."""

import re
from typing import Dict


class StatisticalFeatures:
    """Extracts structural metadata like length ratios, question types, and discourse markers."""

    QUESTION_TYPES = {
        "how_to": re.compile(r"^(how (do|can|to|should|would)|what is the step)", re.IGNORECASE),
        "why": re.compile(r"^why\b", re.IGNORECASE),
        "what": re.compile(r"^what\b", re.IGNORECASE),
        "where": re.compile(r"^where\b", re.IGNORECASE),
        "when": re.compile(r"^when\b", re.IGNORECASE),
        "who": re.compile(r"^who\b", re.IGNORECASE),
        "boolean_yes_no": re.compile(r"^(is|are|can|do|does|did|will|would|should|could|has|have)\b", re.IGNORECASE),
    }

    ACTION_VERBS = {"go", "click", "navigate", "select", "enter", "download", "open", "visit", "install", "run"}
    BOOLEAN_STARTERS = {"yes", "no", "sure", "certainly", "absolutely", "unfortunately", "never"}

    def extract_features(self, question: str, answer: str) -> Dict[str, float]:
        """Extracts numerical features representing structural alignment."""
        q_len = len(question.split())
        a_len = len(answer.split())

        ratio = a_len / q_len if q_len > 0 else 0.0
        q_type = self.detect_question_type(question)

        # Check alignment for "how to" questions with action instructions
        a_tokens = set(answer.lower().split())
        has_action_steps = float(bool(a_tokens & self.ACTION_VERBS))

        # Check alignment for boolean questions (starts with yes/no or confirms)
        first_a_word = answer.strip().split()[0].lower().rstrip(",.:;") if answer.strip() else ""
        has_boolean_start = float(first_a_word in self.BOOLEAN_STARTERS)

        return {
            "question_word_count": float(q_len),
            "answer_word_count": float(a_len),
            "length_ratio": ratio,
            "is_how_to": float(q_type == "how_to"),
            "is_boolean_question": float(q_type == "boolean_yes_no"),
            "has_action_steps": has_action_steps,
            "has_boolean_start": has_boolean_start,
        }

    def detect_question_type(self, question: str) -> str:
        """Categorizes question into syntactic archetypes."""
        q_clean = question.strip()
        for q_type, pattern in self.QUESTION_TYPES.items():
            if pattern.search(q_clean):
                return q_type
        return "general"
