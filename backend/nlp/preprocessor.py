"""NLP preprocessing: language detection, tokenization, stopword removal, lemmatization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer, word_tokenize

# Ensure project-local nltk_data (if present) is searched first.
_LOCAL_NLTK_DIR = Path(__file__).resolve().parent.parent / "nltk_data"
if _LOCAL_NLTK_DIR.exists() and str(_LOCAL_NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(_LOCAL_NLTK_DIR))

_FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "for", "from", "had", "has",
    "have", "having", "he", "her", "here", "hers", "him", "his", "how", "i",
    "if", "in", "into", "is", "it", "its", "just", "me", "more", "most", "my",
    "of", "on", "or", "our", "out", "over", "she", "should", "so", "some",
    "such", "tell", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "to", "too", "under", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your", "please", "explain", "define",
    "describe", "mean", "meaning", "difference", "between", "about", "give",
    "help", "confused", "frustrated", "understand", "stuck", "worried",
}

_TAMIL_STOPWORDS = {
    "என்ன", "எப்படி", "ஏன்", "எங்கே", "இது", "அது", "ஒரு", "மற்றும்", "பற்றி",
    "சொல்லுங்கள்", "விளக்குங்கள்", "என்றால்", "உள்ளது", "இல்லை", "நான்", "நீங்கள்",
    "enna", "epdi", "ithu", "athu", "oru", "sollunga", "paththi",
}

_HINDI_STOPWORDS = {
    "क्या", "कैसे", "क्यों", "कहाँ", "यह", "वह", "एक", "और", "के", "की", "का",
    "को", "में", "से", "पर", "है", "हैं", "था", "बताओ", "समझाओ", "बारे",
    "kya", "kaise", "kyun", "hai", "hain", "ke", "ki", "ka", "batao", "samjhao",
}

# Maps common Tamil/Hindi/transliterated academic terms to English concepts for KB matching.
MULTILINGUAL_TERM_MAP: dict[str, str] = {
    # Tamil script
    "வணக்கம்": "hello",
    "நன்றி": "thanks",
    "பைத்தான்": "python",
    "இயந்திர கற்றல்": "machine learning",
    "ஆழ்ந்த கற்றல்": "deep learning",
    "தரவு அறிவியல்": "data science",
    "இயற்கை மொழி செயலாக்கம்": "natural language processing nlp",
    "செயற்கை நுண்ணறிவு": "artificial intelligence ai",
    "நரம்பியல் வலையமைப்பு": "neural network",
    "நரம்பியல்": "neural",
    "இன்டர்ன்ஷிப்": "internship",
    "பயிற்சி": "internship",
    "இலவசமா": "free",
    "இலவசம்": "free",
    "கட்டணம்": "fee cost",
    "தரவு வகைகள்": "data types",
    "மேற்பார்வை கற்றல்": "supervised learning",
    "டோக்கனைசேஷன்": "tokenization",
    "மீண்டும்": "again",
    "மறுபடியும்": "again",
    "எளிமையாக": "simple",
    "உதாரணம்": "example",
    "விளக்கம்": "explain",
    "புரியவில்லை": "confused explain again",
    "சந்தேகம்": "doubt",
    "வணிகம்": "business",
    "சான்றிதழ்": "certificate",
    # Tanglish
    "vanakkam": "hello",
    "nandri": "thanks",
    "ilavasama": "free",
    "marupadiyum": "again",
    "udharana": "example",
    "puriyala": "confused explain again",
    # Hindi script
    "नमस्ते": "hello",
    "नमस्कार": "hello",
    "धन्यवाद": "thanks",
    "शुक्रिया": "thanks",
    "पायथन": "python",
    "मशीन लर्निंग": "machine learning",
    "डीप लर्निंग": "deep learning",
    "डेटा साइंस": "data science",
    "नेचुरल लैंग्वेज प्रोसेसिंग": "natural language processing nlp",
    "आर्टिफिशियल इंटेलिजेंस": "artificial intelligence ai",
    "कृत्रिम बुद्धिमत्ता": "artificial intelligence ai",
    "न्यूरल नेटवर्क": "neural network",
    "इंटर्नशिप": "internship",
    "मुफ्त": "free",
    "निःशुल्क": "free",
    "फ्री": "free",
    "शुल्क": "fee cost",
    "डेटा टाइप्स": "data types",
    "सुपरवाइज्ड लर्निंग": "supervised learning",
    "टोकनाइजेशन": "tokenization",
    "फिर से": "again",
    "दोबारा": "again",
    "सरल": "simple",
    "उदाहरण": "example",
    "सर्टिफिकेट": "certificate",
    "प्रमाणपत्र": "certificate",
    "समझ नहीं आया": "confused explain again",
    # Hinglish
    "namaste": "hello",
    "dhanyawad": "thanks",
    "shukriya": "thanks",
    "muft": "free",
    "dobara": "again",
    "udaharan": "example",
    "samajh nahi aaya": "confused explain again",
}

ACRONYM_EXPANSIONS: dict[str, str] = {
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "ai": "artificial intelligence",
    "ds": "data science",
    "eda": "exploratory data analysis",
    "ann": "artificial neural network",
    "cnn": "convolutional neural network",
    "rnn": "recurrent neural network",
    "lstm": "long short term memory",
    "svm": "support vector machine",
    "pca": "principal component analysis",
    "rag": "retrieval augmented generation",
    "llm": "large language model",
    "oop": "object oriented programming",
    "ner": "named entity recognition",
    "pos": "part of speech",
    "xai": "explainable ai",
    "bow": "bag of words",
    "mse": "mean squared error",
    "sgd": "stochastic gradient descent",
}

_CUSTOM_LEMMA_OVERRIDES: dict[str, str] = {
    "types": "type",
    "lists": "list",
    "tuples": "tuple",
    "dictionaries": "dictionary",
    "dicts": "dict",
    "sets": "set",
    "functions": "function",
    "decorators": "decorator",
    "generators": "generator",
    "exceptions": "exception",
    "environments": "environment",
    "networks": "network",
    "neurons": "neuron",
    "layers": "layer",
    "weights": "weight",
    "biases": "bias",
    "activations": "activation",
    "optimizers": "optimizer",
    "gradients": "gradient",
    "tokens": "token",
    "stopwords": "stopword",
    "embeddings": "embedding",
    "algorithms": "algorithm",
    "outliers": "outlier",
    "features": "feature",
    "clusters": "cluster",
    "trees": "tree",
    "forests": "forest",
    "metrics": "metric",
    "projects": "project",
    "tasks": "task",
    "certificates": "certificate",
    "interviews": "interview",
    "hallucinations": "hallucination",
    "transformers": "transformer",
    "llms": "llm",
    "cnns": "cnn",
    "rnns": "rnn",
    "lstms": "lstm",
    "learning": "learning",
    "processing": "processing",
    "programming": "programming",
    "clustering": "clustering",
    "classification": "classification",
    "regression": "regression",
    "tokenization": "tokenization",
    "lemmatization": "lemmatization",
    "stemming": "stemming",
    "vectorization": "vectorization",
    "backpropagation": "backpropagation",
    "overfitting": "overfitting",
    "underfitting": "underfitting",
}


class NLPPreprocessor:
    """Performs language detection, cleaning, tokenization, stopword removal, and lemmatization."""

    def __init__(self) -> None:
        self._treebank = TreebankWordTokenizer()
        self._stopwords = self._load_stopwords()
        self._lemmatizer, self._wordnet_available = self._load_lemmatizer()

    @staticmethod
    def _load_stopwords() -> set[str]:
        try:
            words = set(stopwords.words("english"))
            # Keep interrogative/instructional words minimal while removing noise;
            # keep 'not' and 'no' out of general removal or handle carefully.
            words.update({
                "please", "tell", "give", "explain", "define", "describe",
                "help", "confused", "frustrated", "understand", "stuck", "worried",
            })
            return words
        except (LookupError, PermissionError, OSError):
            return set(_FALLBACK_STOPWORDS)

    @staticmethod
    def _load_lemmatizer() -> tuple[WordNetLemmatizer | None, bool]:
        try:
            lemmatizer = WordNetLemmatizer()
            lemmatizer.lemmatize("networks")
            return lemmatizer, True
        except (LookupError, PermissionError, OSError):
            return None, False

    @property
    def capabilities(self) -> dict[str, bool]:
        """Report active NLTK capabilities."""
        punkt_ok = True
        try:
            word_tokenize("Test sentence.")
        except (LookupError, PermissionError, OSError):
            punkt_ok = False
        return {
            "nltk_punkt": punkt_ok,
            "nltk_wordnet": self._wordnet_available,
            "nltk_stopwords": len(self._stopwords) > len(_FALLBACK_STOPWORDS),
        }

    @staticmethod
    def detect_language(text: str, preferred_language: str | None = None) -> str:
        """Detect English ('en'), Tamil ('ta'), or Hindi ('hi') from script or transliteration."""
        if not text or not text.strip():
            return preferred_language if preferred_language in {"en", "ta", "hi"} else "en"

        # Script-based detection has highest confidence.
        if re.search(r"[\u0B80-\u0BFF]", text):
            return "ta"
        if re.search(r"[\u0900-\u097F]", text):
            return "hi"

        lowered = text.lower()
        ta_markers = ("vanakkam", "nandri", "ilavasama", "marupadiyum", "puriyala", "sollunga", "enna")
        hi_markers = ("namaste", "dhanyawad", "shukriya", "kya hai", "samjhao", "batao", "muft", "dobara")

        if any(re.search(rf"\b{re.escape(m)}\b", lowered) for m in ta_markers):
            return "ta"
        if any(re.search(rf"\b{re.escape(m)}\b", lowered) for m in hi_markers):
            return "hi"

        if preferred_language in {"en", "ta", "hi"}:
            return preferred_language
        return "en"

    @staticmethod
    def bridge_multilingual_terms(text: str) -> str:
        """Translate Tamil/Hindi keywords and phrases into canonical English equivalents for retrieval."""
        normalized = text
        lowered = text.lower()
        # Sort longer phrases first so multi-word terms match before single words.
        for src in sorted(MULTILINGUAL_TERM_MAP.keys(), key=len, reverse=True):
            if src in normalized or src in lowered:
                replacement = f" {MULTILINGUAL_TERM_MAP[src]} "
                normalized = re.sub(re.escape(src), replacement, normalized, flags=re.IGNORECASE)
        return normalized

    def tokenize(self, text: str) -> list[str]:
        """Tokenize cleaned text using NLTK word_tokenize with Treebank fallback."""
        try:
            return word_tokenize(text)
        except (LookupError, PermissionError, OSError):
            return self._treebank.tokenize(text)

    def lemmatize_token(self, token: str) -> str:
        """Lemmatize a single lowercase token safely."""
        if token in _CUSTOM_LEMMA_OVERRIDES:
            return _CUSTOM_LEMMA_OVERRIDES[token]
        if self._lemmatizer and self._wordnet_available:
            lemma = self._lemmatizer.lemmatize(token, pos="n")
            if lemma == token and len(token) > 4:
                lemma = self._lemmatizer.lemmatize(token, pos="v")
            return lemma
        # Lightweight morphological fallback if wordnet corpus is unavailable.
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            return token[:-1]
        return token

    def preprocess_with_details(self, text: str, expand_acronyms: bool = True) -> dict[str, Any]:
        """Run full preprocessing pipeline and return intermediate inspection details."""
        if not text:
            return {
                "original": "",
                "bridged": "",
                "tokens": [],
                "filtered_tokens": [],
                "lemmatized_tokens": [],
                "normalized_text": "",
            }

        bridged = self.bridge_multilingual_terms(text)
        # Keep alphanumeric tokens plus special symbols relevant to tech (e.g. a*, c++, tf-idf -> tf idf).
        cleaned = bridged.lower()
        cleaned = cleaned.replace("tf-idf", "tfidf").replace("a*", "a star")
        cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        raw_tokens = self.tokenize(cleaned) if cleaned else []
        all_stopwords = self._stopwords | _TAMIL_STOPWORDS | _HINDI_STOPWORDS
        filtered = [tok for tok in raw_tokens if tok not in all_stopwords and len(tok) > 1]

        # If stopword filtering wiped out everything (e.g., "what is it?"), preserve raw tokens.
        if not filtered and raw_tokens:
            filtered = list(raw_tokens)

        lemmatized: list[str] = []
        for tok in filtered:
            lemma = self.lemmatize_token(tok)
            lemmatized.append(lemma)
            if expand_acronyms and lemma in ACRONYM_EXPANSIONS:
                for exp_tok in ACRONYM_EXPANSIONS[lemma].split():
                    if exp_tok not in lemmatized:
                        lemmatized.append(exp_tok)

        return {
            "original": text,
            "bridged": bridged.strip(),
            "tokens": raw_tokens,
            "filtered_tokens": filtered,
            "lemmatized_tokens": lemmatized,
            "normalized_text": " ".join(lemmatized),
        }

    def preprocess(self, text: str, expand_acronyms: bool = True) -> str:
        """Return normalized preprocessed string for vectorization."""
        return self.preprocess_with_details(text, expand_acronyms=expand_acronyms)["normalized_text"]
