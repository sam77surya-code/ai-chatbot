"""NLTK-based text preprocessing, lemmatization, and entity/signal extraction."""

from __future__ import annotations

import logging
import re
from typing import Any

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

_CONTRACTIONS: dict[str, str] = {
    "ain't": "is not",
    "aren't": "are not",
    "can't": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he's": "he is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it's": "it is",
    "let's": "let us",
    "mustn't": "must not",
    "shan't": "shall not",
    "she's": "she is",
    "shouldn't": "should not",
    "that's": "that is",
    "there's": "there is",
    "they're": "they are",
    "wasn't": "was not",
    "we're": "we are",
    "weren't": "were not",
    "what's": "what is",
    "where's": "where is",
    "who's": "who is",
    "won't": "will not",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have",
}

_KEEP_WORDS = {
    "no",
    "not",
    "never",
    "how",
    "when",
    "where",
    "why",
    "what",
    "who",
    "which",
    "can",
    "cannot",
    "after",
    "before",
    "without",
}

_FALLBACK_STOPWORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "as", "into",
    "about", "it", "this", "that", "i", "me", "my", "you", "your", "we", "our",
    "they", "their", "and", "or", "but", "if", "so", "do", "does", "did", "have",
    "has", "had", "will", "would", "could", "should", "please",
}

_FRUSTRATION_TERMS = {
    "angry",
    "awful",
    "broken",
    "frustrated",
    "horrible",
    "ridiculous",
    "scam",
    "terrible",
    "unacceptable",
    "urgent",
    "useless",
    "worst",
}

_AFFIRMATIVES = {
    "yes",
    "yeah",
    "yep",
    "yup",
    "sure",
    "ok",
    "okay",
    "please",
    "please do",
    "go ahead",
    "yes please",
    "definitely",
}

_NEGATIVES = {
    "no",
    "nope",
    "nah",
    "no thanks",
    "not really",
    "never mind",
    "nevermind",
    "all set",
    "im all set",
    "i am all set",
    "nothing else",
}

_ORDER_ID_RE = re.compile(r"(?:#?\bORD[-_ ]?(\d{3,10})\b|#(\d{4,10})\b)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _can_reach_host(host: str, port: int = 443, timeout: float = 1.5) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_nltk_resources() -> dict[str, bool]:
    """Verify or download required NLTK corpora, failing gracefully when offline."""
    resources = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }
    status: dict[str, bool] = {}
    missing: list[str] = []
    for pkg, path in resources.items():
        try:
            nltk.data.find(path)
            status[pkg] = True
        except LookupError:
            status[pkg] = False
            missing.append(pkg)

    if missing and _can_reach_host("raw.githubusercontent.com"):
        for pkg in missing:
            try:
                status[pkg] = bool(nltk.download(pkg, quiet=True))
            except Exception as exc:
                logger.warning("Could not download NLTK package '%s': %s", pkg, exc)
    elif missing:
        logger.info("Offline mode: skipping NLTK download for %s; using built-in fallbacks.", missing)
    return status


class TextPreprocessor:
    """Normalizes customer messages with NLTK tokenization, stopwords, and lemmatization."""

    def __init__(self, auto_download: bool = True) -> None:
        self.resource_status = ensure_nltk_resources() if auto_download else {}
        try:
            nltk_sw = set(stopwords.words("english"))
            self._stopwords = nltk_sw - _KEEP_WORDS
        except LookupError:
            self._stopwords = _FALLBACK_STOPWORDS - _KEEP_WORDS

        self._lemmatizer = WordNetLemmatizer()
        self._wordnet_ready = self._check_wordnet()

    @staticmethod
    def _check_wordnet() -> bool:
        try:
            nltk.data.find("corpora/wordnet")
            return True
        except LookupError:
            return False

    def expand_contractions(self, text: str) -> str:
        """Expand common English contractions for cleaner token matching."""
        normalized = text.lower().replace("’", "'")
        for contraction, expanded in _CONTRACTIONS.items():
            normalized = re.sub(rf"\b{re.escape(contraction)}\b", expanded, normalized)
        return normalized

    def tokenize(self, text: str) -> list[str]:
        """Tokenize cleaned text using NLTK punkt with regex fallback."""
        cleaned = re.sub(r"[^a-z0-9\s]", " ", text)
        try:
            tokens = word_tokenize(cleaned)
        except LookupError:
            tokens = re.findall(r"[a-z0-9]+", cleaned)
        return [tok for tok in tokens if tok.isalnum()]

    def lemmatize_token(self, token: str) -> str:
        """Lemmatize a single token using WordNet when available."""
        if not self._wordnet_ready:
            return token
        try:
            lemma = self._lemmatizer.lemmatize(token, pos="v")
            if lemma == token:
                lemma = self._lemmatizer.lemmatize(token, pos="n")
            return lemma
        except Exception:
            return token

    def preprocess(self, text: str) -> list[str]:
        """Full NLTK pipeline: expand contractions -> tokenize -> filter -> lemmatize."""
        expanded = self.expand_contractions(text)
        tokens = self.tokenize(expanded)
        processed: list[str] = []
        for tok in tokens:
            if tok in self._stopwords or len(tok) <= 1 and not tok.isdigit():
                continue
            processed.append(self.lemmatize_token(tok))
        return processed

    def preprocess_text(self, text: str) -> str:
        """Return space-joined normalized tokens."""
        return " ".join(self.preprocess(text))

    def extract_entities_and_signals(self, text: str) -> dict[str, Any]:
        """Extract structured customer-support entities and conversational signals."""
        entities: dict[str, Any] = {}

        order_match = _ORDER_ID_RE.search(text)
        if order_match:
            digits = order_match.group(1) or order_match.group(2)
            entities["order_id"] = f"#ORD-{digits}"

        email_match = _EMAIL_RE.search(text)
        if email_match:
            entities["email"] = email_match.group(0)

        lowered = re.sub(r"[^a-z0-9\s]", " ", self.expand_contractions(text)).strip()
        lowered = re.sub(r"\s+", " ", lowered)
        tokens = set(lowered.split())

        if tokens & _FRUSTRATION_TERMS:
            entities["sentiment"] = "frustrated"
        if lowered in _AFFIRMATIVES:
            entities["reply_type"] = "affirmative"
        elif lowered in _NEGATIVES:
            entities["reply_type"] = "negative"

        return entities
