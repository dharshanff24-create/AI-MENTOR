"""TF-IDF Vectorization module powered by Scikit-learn."""

from __future__ import annotations

from typing import Any

from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessor import NLPPreprocessor


class TfidfVectorizerWrapper:
    """Fits a TF-IDF vectorizer over the FAQ knowledge base and transforms queries."""

    def __init__(self, preprocessor: NLPPreprocessor) -> None:
        self.preprocessor = preprocessor
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            norm="l2",
        )
        self._faqs: list[dict[str, Any]] = []
        self._kb_matrix: spmatrix | None = None
        self._preprocessed_docs: list[str] = []

    def _build_faq_document(self, faq: dict[str, Any]) -> str:
        """Assemble weighted FAQ fields into a single searchable text document."""
        question = faq.get("question", "")
        alternates = " ".join(faq.get("alternate_questions", []))
        keywords = " ".join(faq.get("keywords", []))
        topic = faq.get("topic", "")
        # Repeat primary question & keywords slightly so core concepts carry higher TF weight.
        raw_doc = f"{question} {question} {alternates} {keywords} {keywords} {topic}"
        return self.preprocessor.preprocess(raw_doc, expand_acronyms=True)

    def fit(self, faqs: list[dict[str, Any]]) -> None:
        """Fit TF-IDF vocabulary and document matrix on FAQ entries."""
        if not faqs:
            raise ValueError("Cannot fit TfidfVectorizerWrapper on empty FAQ list.")
        self._faqs = list(faqs)
        self._preprocessed_docs = [self._build_faq_document(faq) for faq in self._faqs]
        self._kb_matrix = self.vectorizer.fit_transform(self._preprocessed_docs)

    def transform_query(self, query_text: str) -> tuple[spmatrix, dict[str, Any]]:
        """Preprocess and vectorize an incoming user query."""
        if self._kb_matrix is None:
            raise RuntimeError("Vectorizer has not been fitted yet.")
        details = self.preprocessor.preprocess_with_details(query_text, expand_acronyms=True)
        normalized = details["normalized_text"]
        query_vector = self.vectorizer.transform([normalized])
        return query_vector, details

    @property
    def kb_matrix(self) -> spmatrix:
        if self._kb_matrix is None:
            raise RuntimeError("Vectorizer has not been fitted yet.")
        return self._kb_matrix

    @property
    def faqs(self) -> list[dict[str, Any]]:
        return self._faqs

    @property
    def vocabulary_size(self) -> int:
        return len(getattr(self.vectorizer, "vocabulary_", {}))
