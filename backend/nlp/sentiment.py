"""Multi-language Sentiment Analysis using NLTK VADER + curated EN/TA/HI lexicons."""

from __future__ import annotations

import re
from dataclasses import dataclass

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer


@dataclass
class SentimentResult:
    """Represents detected sentiment label and score."""

    label: str  # 'positive', 'negative', 'neutral'
    score: float
    cues: list[str]


_POSITIVE_WORDS = {
    "good", "great", "awesome", "amazing", "excellent", "helpful", "thanks", "thank",
    "love", "clear", "understood", "nice", "perfect", "cool", "fantastic", "wonderful",
    "super", "happy", "glad", "brilliant", "best", "easy", "interesting",
    # Tamil / Tanglish
    "நன்றி", "சூப்பர்", "நல்லது", "அருமை", "புரிந்தது", "மகிழ்ச்சி", "nandri", "super",
    # Hindi / Hinglish
    "धन्यवाद", "शुक्रिया", "अच्छा", "बढ़िया", "समझ", "शानदार", "dhanyawad", "shukriya", "accha",
}

_NEGATIVE_WORDS = {
    "confused", "frustrated", "stuck", "hard", "difficult", "lost", "bad", "terrible",
    "worst", "hate", "annoying", "impossible", "useless", "wrong", "fail", "failing",
    "worried", "stress", "stressed", "struggling", "overwhelmed", "unclear", "clueless",
    # Tamil / Tanglish
    "புரியவில்லை", "கஷ்டம்", "சிக்கல்", "குழப்பம்", "தெரியவில்லை", "puriyala", "kashtam",
    # Hindi / Hinglish
    "मुश्किल", "कठिन", "परेशान", "बुरा", "गलत", "समझ नहीं आया", "samajh nahi aaya", "mushkil",
}

_NEGATIONS = {"not", "no", "never", "dont", "don't", "didnt", "didn't", "cant", "can't"}


class SentimentAnalyzer:
    """Identifies positive, negative, and neutral sentiment across English, Tamil, and Hindi."""

    def __init__(self) -> None:
        self._vader = self._load_vader()

    @staticmethod
    def _load_vader() -> SentimentIntensityAnalyzer | None:
        try:
            return SentimentIntensityAnalyzer()
        except (LookupError, PermissionError, OSError):
            return None

    def analyze(self, text: str) -> SentimentResult:
        """Analyze sentiment while avoiding false negatives on neutral technical questions."""
        if not text or not text.strip():
            return SentimentResult(label="neutral", score=0.0, cues=[])

        lowered = text.lower()
        tokens = re.findall(r"[\w\u0900-\u097F\u0B80-\u0BFF']+", lowered)
        matched_cues: list[str] = []
        lexicon_score = 0.0

        # Check multi-word phrases first (e.g., "समझ नहीं आया", "samajh nahi aaya").
        for phrase in ("समझ नहीं आया", "samajh nahi aaya", "did not understand", "didn't understand"):
            if phrase in lowered:
                lexicon_score -= 0.7
                matched_cues.append(phrase)

        for idx, tok in enumerate(tokens):
            prev_negated = idx > 0 and tokens[idx - 1] in _NEGATIONS
            if tok in _POSITIVE_WORDS:
                if prev_negated:
                    lexicon_score -= 0.5
                    matched_cues.append(f"not {tok}")
                else:
                    lexicon_score += 0.5
                    matched_cues.append(tok)
            elif tok in _NEGATIVE_WORDS:
                if prev_negated:
                    lexicon_score += 0.25
                else:
                    lexicon_score -= 0.55
                    matched_cues.append(tok)

        vader_compound = 0.0
        if self._vader is not None and tokens:
            # Neutralize common technical terms ('problem', 'error', 'loss', 'dropout') when alone.
            neutralized = re.sub(
                r"\b(problem|error|loss|gradient|bias|variance|confusion|dropout|attack|noise|outlier)\b",
                "concept",
                lowered,
            )
            vader_compound = float(self._vader.polarity_scores(neutralized)["compound"])

        # Combine lexicon score and VADER compound score cleanly.
        if matched_cues:
            final_score = max(-1.0, min(1.0, 0.7 * lexicon_score + 0.3 * vader_compound))
        else:
            final_score = vader_compound

        if final_score >= 0.25:
            label = "positive"
        elif final_score <= -0.25:
            label = "negative"
        else:
            label = "neutral"

        return SentimentResult(
            label=label,
            score=round(final_score, 4),
            cues=matched_cues[:5],
        )
