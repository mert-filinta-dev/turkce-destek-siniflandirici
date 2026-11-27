"""Multinomial Naive Bayes text classifier for Turkish support messages.

Dependency-free: only the Python standard library is used.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

# Short, common Turkish words that carry little meaning for the category.
STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "da", "de", "ki", "mi", "mı",
    "mu", "mü", "ne", "için", "gibi", "çok", "daha", "en", "ama", "fakat",
    "ben", "benim", "bana", "beni", "siz", "sizin", "size", "biz", "hala",
    "hâlâ", "hiç", "şimdi", "acaba", "lütfen", "merhaba", "selam", "iyi",
    "günler", "teşekkürler", "teşekkür", "ederim", "rica", "var", "yok",
}

_TOKEN_RE = re.compile(r"[a-zçğıöşü0-9]+")


def turkish_lower(text: str) -> str:
    """Lowercase with Turkish rules: 'I' -> 'ı' and 'İ' -> 'i'."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def tokenize(text: str, prefix_len: int = 5) -> list[str]:
    """Split into words, drop stopwords and cut each word to a short prefix.

    Turkish is agglutinative ("çekim", "çekimim", "çekimimi"), so a fixed-length
    prefix acts as a cheap stemmer that groups inflected forms together.
    """
    words = _TOKEN_RE.findall(turkish_lower(text))
    return [w[:prefix_len] for w in words if w not in STOPWORDS and len(w) > 1]


class NaiveBayesClassifier:
    def __init__(self, alpha: float = 1.0, prefix_len: int = 5):
        self.alpha = alpha
        self.prefix_len = prefix_len
        self.class_counts: Counter[str] = Counter()
        self.word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.vocab: set[str] = set()

    def fit(self, texts: list[str], labels: list[str]) -> "NaiveBayesClassifier":
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("cannot train on an empty dataset")
        for text, label in zip(texts, labels):
            tokens = tokenize(text, self.prefix_len)
            self.class_counts[label] += 1
            self.word_counts[label].update(tokens)
            self.vocab.update(tokens)
        return self

    def _log_scores(self, text: str) -> dict[str, float]:
        if not self.class_counts:
            raise RuntimeError("model is not trained")
        tokens = tokenize(text, self.prefix_len)
        total_docs = sum(self.class_counts.values())
        vocab_size = len(self.vocab)
        scores = {}
        for label, doc_count in self.class_counts.items():
            counts = self.word_counts[label]
            total_words = sum(counts.values())
            score = math.log(doc_count / total_docs)
            for tok in tokens:
                score += math.log((counts[tok] + self.alpha) / (total_words + self.alpha * vocab_size))
            scores[label] = score
        return scores

    def predict_proba(self, text: str) -> dict[str, float]:
        scores = self._log_scores(text)
        top = max(scores.values())
        exp = {k: math.exp(v - top) for k, v in scores.items()}
        total = sum(exp.values())
        return dict(sorted(((k, v / total) for k, v in exp.items()), key=lambda kv: -kv[1]))

    def predict(self, text: str) -> str:
        scores = self._log_scores(text)
        return max(scores, key=scores.get)

    def save(self, path: str | Path) -> None:
        data = {
            "alpha": self.alpha,
            "prefix_len": self.prefix_len,
            "class_counts": dict(self.class_counts),
            "word_counts": {k: dict(v) for k, v in self.word_counts.items()},
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NaiveBayesClassifier":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(alpha=data["alpha"], prefix_len=data["prefix_len"])
        model.class_counts = Counter(data["class_counts"])
        for label, counts in data["word_counts"].items():
            model.word_counts[label] = Counter(counts)
            model.vocab.update(counts)
        return model
