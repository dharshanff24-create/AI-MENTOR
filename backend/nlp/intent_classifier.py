"""Intent recognition and classification using Scikit-learn TF-IDF + Logistic Regression."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocessor import NLPPreprocessor


@dataclass
class IntentResult:
    """Output of the intent classifier."""

    intent: str
    confidence: float


# Curated training utterances covering conversational, follow-up, and doubt intents.
_INTENT_TRAINING_DATA: list[tuple[str, str]] = [
    # greeting
    ("hello", "greeting"),
    ("hi there", "greeting"),
    ("hey assistant", "greeting"),
    ("good morning", "greeting"),
    ("good afternoon", "greeting"),
    ("good evening", "greeting"),
    ("greetings", "greeting"),
    ("hi how are you", "greeting"),
    ("hello chatbot", "greeting"),
    # farewell
    ("bye", "farewell"),
    ("goodbye", "farewell"),
    ("see you later", "farewell"),
    ("good night", "farewell"),
    ("talk to you later", "farewell"),
    ("take care bye", "farewell"),
    # thanks
    ("thank you", "thanks"),
    ("thanks a lot", "thanks"),
    ("that was helpful thanks", "thanks"),
    ("appreciate your help", "thanks"),
    ("much appreciated", "thanks"),
    # help
    ("what can you do", "help"),
    ("how can you help me", "help"),
    ("what topics do you know", "help"),
    ("help me use this assistant", "help"),
    ("show available topics", "help"),
    # followup_repeat
    ("can you explain that again", "followup_repeat"),
    ("explain again please", "followup_repeat"),
    ("i did not understand explain simply", "followup_repeat"),
    ("simplify that explanation", "followup_repeat"),
    ("repeat that in simpler words", "followup_repeat"),
    ("could you clarify that again", "followup_repeat"),
    # followup_example
    ("give me an example", "followup_example"),
    ("show an example for that", "followup_example"),
    ("can you share a code example", "followup_example"),
    ("example please", "followup_example"),
    ("illustrate that with an example", "followup_example"),
    # followup_more
    ("tell me more about it", "followup_more"),
    ("elaborate further on that", "followup_more"),
    ("give me more details on this", "followup_more"),
    ("why is that important", "followup_more"),
    ("what are its types or uses", "followup_more"),
    # ask_doubt
    ("what is python", "ask_doubt"),
    ("explain python data types", "ask_doubt"),
    ("what is machine learning", "ask_doubt"),
    ("what is supervised learning", "ask_doubt"),
    ("what is deep learning", "ask_doubt"),
    ("what is a neural network", "ask_doubt"),
    ("what is nlp", "ask_doubt"),
    ("what is tokenization", "ask_doubt"),
    ("what is data science", "ask_doubt"),
    ("what is eda", "ask_doubt"),
    ("is this internship free", "ask_doubt"),
    ("how does cosine similarity work", "ask_doubt"),
    ("difference between list and tuple", "ask_doubt"),
    ("explain overfitting and underfitting", "ask_doubt"),
    ("what is tf idf vectorization", "ask_doubt"),
    ("what is quantum computing", "ask_doubt"),
    ("how to submit internship tasks", "ask_doubt"),
    ("what is backpropagation", "ask_doubt"),
]


class IntentClassifier:
    """Hybrid ML + pattern-guarded intent classifier."""

    def __init__(self, preprocessor: NLPPreprocessor) -> None:
        self.preprocessor = preprocessor
        self.pipeline: Pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                ("clf", LogisticRegression(max_iter=1000, C=2.5, random_state=42)),
            ]
        )
        texts = [self._prep_for_intent(text) for text, _ in _INTENT_TRAINING_DATA]
        labels = [label for _, label in _INTENT_TRAINING_DATA]
        self.pipeline.fit(texts, labels)

    def _prep_for_intent(self, text: str) -> str:
        """Bridge multilingual phrases while preserving conversational markers like 'again', 'hello'."""
        bridged = self.preprocessor.bridge_multilingual_terms(text)
        cleaned = re.sub(r"[^a-z0-9\s]", " ", bridged.lower())
        return re.sub(r"\s+", " ", cleaned).strip()

    def classify(self, text: str, has_context: bool = False) -> IntentResult:
        """Predict user intent with confidence."""
        prepped = self._prep_for_intent(text)
        tokens = prepped.split()

        # High-precision guards for short conversational utterances & multilingual cues.
        greeting_words = {"hello", "hi", "hey", "greetings", "vanakkam", "namaste", "namaskar"}
        farewell_words = {"bye", "goodbye", "cya", "farewell"}
        thanks_words = {"thanks", "thank", "thx", "nandri", "dhanyawad", "shukriya"}

        if tokens and len(tokens) <= 4:
            if any(w in greeting_words for w in tokens) or prepped in {
                "good morning", "good afternoon", "good evening"
            }:
                return IntentResult(intent="greeting", confidence=0.98)
            if any(w in farewell_words for w in tokens) or prepped in {"see you", "good night"}:
                return IntentResult(intent="farewell", confidence=0.97)
            if any(w in thanks_words for w in tokens):
                return IntentResult(intent="thanks", confidence=0.97)

        if any(
            phrase in prepped
            for phrase in (
                "what can you do",
                "how can you help",
                "available topics",
                "what topics",
                "help menu",
            )
        ):
            return IntentResult(intent="help", confidence=0.95)

        if has_context:
            if any(
                phrase in prepped
                for phrase in (
                    "explain that again",
                    "explain again",
                    "repeat that",
                    "simpler",
                    "simple words",
                    "confused explain again",
                    "didnt understand",
                    "did not understand",
                    "clarify again",
                    "tell again",
                    "say that again",
                )
            ):
                return IntentResult(intent="followup_repeat", confidence=0.95)

            if any(
                phrase in prepped
                for phrase in (
                    "give me an example",
                    "give example",
                    "show example",
                    "code example",
                    "example please",
                    "with an example",
                    "another example",
                )
            ) or prepped == "example":
                return IntentResult(intent="followup_example", confidence=0.95)

            if any(
                phrase in prepped
                for phrase in (
                    "tell me more",
                    "more details",
                    "elaborate",
                    "explain further",
                    "why is it important",
                    "why is that important",
                    "explain more",
                )
            ):
                return IntentResult(intent="followup_more", confidence=0.93)

        # Predict with trained Scikit-learn Logistic Regression model.
        if not prepped:
            return IntentResult(intent="ask_doubt", confidence=0.5)

        probs = self.pipeline.predict_proba([prepped])[0]
        classes = self.pipeline.classes_
        best_idx = int(probs.argmax())
        predicted_intent = str(classes[best_idx])
        confidence = float(round(probs[best_idx], 4))

        # Avoid triggering follow-up intents when there is no prior conversation turn.
        if predicted_intent.startswith("followup_") and not has_context:
            predicted_intent = "ask_doubt"
            confidence = 0.72

        return IntentResult(intent=predicted_intent, confidence=confidence)
