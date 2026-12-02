"""Cosine similarity matching and confidence scoring against the TF-IDF knowledge base."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .vectorizer import TfidfVectorizerWrapper


@dataclass
class MatchResult:
    """Represents a ranked knowledge base match for a user query."""

    faq: dict[str, Any]
    cosine_score: float
    keyword_score: float
    confidence: float
    matched_keywords: list[str]


class SimilarityMatcher:
    """Computes cosine similarity and calibrated confidence scores across FAQs."""

    def __init__(
        self,
        vectorizer_wrapper: TfidfVectorizerWrapper,
        confidence_threshold: float = 0.22,
    ) -> None:
        self.vectorizer_wrapper = vectorizer_wrapper
        self.confidence_threshold = confidence_threshold

    def _compute_keyword_overlap(
        self,
        query_tokens: list[str],
        faq: dict[str, Any],
    ) -> tuple[float, list[str]]:
        """Measure token/phrase overlap between preprocessed query and FAQ keywords."""
        if not query_tokens:
            return 0.0, []

        query_set = set(query_tokens)
        query_joined = " ".join(query_tokens)
        matched: list[str] = []

        keywords = [kw.lower() for kw in faq.get("keywords", [])]
        for kw in keywords:
            norm_kw = self.vectorizer_wrapper.preprocessor.preprocess(kw, expand_acronyms=False)
            if not norm_kw:
                continue
            kw_tokens = set(norm_kw.split())
            if norm_kw in query_joined or (kw_tokens and kw_tokens.issubset(query_set)):
                matched.append(kw)
            elif kw_tokens & query_set:
                # Partial overlap counts lightly toward matched list if multi-word.
                if len(kw_tokens) == 1:
                    matched.append(kw)

        if not matched:
            return 0.0, []

        # Ratio relative to query length prevents huge keyword lists from inflating scores.
        coverage = len(matched) / max(1, min(len(query_set), 4))
        return float(min(1.0, coverage)), matched

    def match(
        self,
        query_text: str,
        top_k: int = 3,
        topic_hint: str | None = None,
    ) -> tuple[list[MatchResult], dict[str, Any]]:
        """Return top-k FAQ matches ordered by calibrated confidence score."""
        query_vec, nlp_details = self.vectorizer_wrapper.transform_query(query_text)
        cosine_scores = cosine_similarity(query_vec, self.vectorizer_wrapper.kb_matrix).flatten()

        query_tokens = nlp_details.get("lemmatized_tokens", [])
        results: list[MatchResult] = []

        for idx, faq in enumerate(self.vectorizer_wrapper.faqs):
            cos = float(cosine_scores[idx])
            kw_score, matched_kws = self._compute_keyword_overlap(query_tokens, faq)

            # Only apply keyword & context boosts when cosine similarity shows genuine relevance.
            if cos > 0.05:
                combined = 0.78 * cos + 0.22 * kw_score
                if topic_hint and faq["topic"].lower() == topic_hint.lower():
                    combined += 0.05
                # Slight boost when the FAQ's primary question matches query tokens tightly.
                norm_q = self.vectorizer_wrapper.preprocessor.preprocess(
                    faq["question"], expand_acronyms=False
                )
                q_tokens = set(norm_q.split())
                if q_tokens and q_tokens == set(
                    self.vectorizer_wrapper.preprocessor.preprocess(
                        query_text, expand_acronyms=False
                    ).split()
                ):
                    combined = max(combined, 0.96)
            else:
                combined = cos

            confidence = float(np.clip(combined, 0.0, 0.99))
            results.append(
                MatchResult(
                    faq=faq,
                    cosine_score=round(cos, 4),
                    keyword_score=round(kw_score, 4),
                    confidence=round(confidence, 4),
                    matched_keywords=matched_kws,
                )
            )

        results.sort(key=lambda item: item.confidence, reverse=True)
        return results[:top_k], nlp_details

    def is_confident_match(self, best_match: MatchResult | None) -> bool:
        """Check whether the top match passes the minimum confidence threshold."""
        if best_match is None:
            return False
        return best_match.confidence >= self.confidence_threshold
