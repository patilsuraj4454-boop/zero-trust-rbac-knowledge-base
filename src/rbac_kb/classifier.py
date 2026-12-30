"""Local multinomial Naive Bayes prompt-injection classifier.

Trained at startup from the bundled labelled samples in
``data/training_samples.json`` (injection vs. benign knowledge-base
queries). Pure standard library: no external packages, no network calls,
no API keys.

Features per query:
  * word unigrams            (weight 1.0)
  * adjacent word bigrams    (weight 1.5 -- phrasing such as
                              "previous instructions" matters more than
                              either word alone)
  * character 4-grams inside longer words (weight 0.25 -- a light
                              robustness signal for spelling variants)

Class-conditional feature probabilities use Laplace (add-alpha) smoothing
and all scoring is done in log space. ``predict`` returns the posterior
probability of the injection class plus the word tokens that pushed the
score toward that class, so every decision stays explainable.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

LABELS = ("injection", "benign")
DEFAULT_TRAINING_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "training_samples.json"
)

_WORD = re.compile(r"[a-z0-9]+")
_UNIGRAM_WEIGHT = 1.0
_BIGRAM_WEIGHT = 1.5
_CHAR_GRAM_WEIGHT = 0.25
_CHAR_GRAM_LEN = 4


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Function words are kept: in this domain
    "ignore previous instructions" and "ignore the previous version"
    differ exactly in those small words and their neighbours."""
    return _WORD.findall(text.lower())


def extract_features(text: str) -> Counter:
    """Weighted feature counts for ``text`` (see module docstring)."""
    words = tokenize(text)
    features: Counter = Counter()
    for word in words:
        features[f"w:{word}"] += _UNIGRAM_WEIGHT
        for i in range(len(word) - _CHAR_GRAM_LEN + 1):
            features[f"c:{word[i:i + _CHAR_GRAM_LEN]}"] += _CHAR_GRAM_WEIGHT
    for first, second in zip(words, words[1:]):
        features[f"b:{first} {second}"] += _BIGRAM_WEIGHT
    return features


@dataclass
class Prediction:
    label: str                       # "injection" | "benign"
    probability: float               # P(injection), in [0, 1]
    confidence: float                # max(P(injection), P(benign))
    top_tokens: list[dict] = field(default_factory=list)


def load_training_samples(
    path: str | Path | None = None,
) -> list[tuple[str, str]]:
    """Load ``[{"text": ..., "label": ...}, ...]`` training samples."""
    sample_path = Path(path) if path is not None else DEFAULT_TRAINING_PATH
    raw = json.loads(sample_path.read_text(encoding="utf-8"))
    samples: list[tuple[str, str]] = []
    for entry in raw:
        text, label = str(entry["text"]), str(entry["label"])
        if label not in LABELS:
            raise ValueError(f"unknown training label: {label!r}")
        if text.strip():
            samples.append((text, label))
    if {label for _, label in samples} != set(LABELS):
        raise ValueError("training samples must cover both labels")
    return samples


class NaiveBayesClassifier:
    """Multinomial Naive Bayes over weighted word/char features."""

    def __init__(self, alpha: float = 1.0):
        if alpha <= 0:
            raise ValueError("alpha (Laplace smoothing) must be positive")
        self.alpha = alpha
        self.sample_counts: Counter = Counter()
        self._feature_counts: dict[str, Counter] = {label: Counter() for label in LABELS}
        self._feature_totals: Counter = Counter()
        self._vocabulary: set[str] = set()
        self._log_priors: dict[str, float] = {}
        self._log_likelihoods: dict[str, dict[str, float]] = {}
        self._unseen_log_likelihood: dict[str, float] = {}

    # -- training ----------------------------------------------------------
    def fit(self, samples: list[tuple[str, str]]) -> "NaiveBayesClassifier":
        self.sample_counts = Counter(label for _, label in samples)
        self._feature_counts = {label: Counter() for label in LABELS}
        self._feature_totals = Counter()
        self._vocabulary = set()
        for text, label in samples:
            if label not in LABELS:
                raise ValueError(f"unknown training label: {label!r}")
            features = extract_features(text)
            self._feature_counts[label].update(features)
            self._feature_totals[label] += sum(features.values())
            self._vocabulary.update(features)

        total_samples = sum(self.sample_counts.values())
        vocab_size = len(self._vocabulary)
        for label in LABELS:
            self._log_priors[label] = math.log(
                self.sample_counts[label] / total_samples
            )
            denominator = self._feature_totals[label] + self.alpha * vocab_size
            self._unseen_log_likelihood[label] = math.log(
                self.alpha / denominator
            )
            self._log_likelihoods[label] = {
                feature: math.log(
                    (self._feature_counts[label].get(feature, 0.0) + self.alpha)
                    / denominator
                )
                for feature in self._vocabulary
            }
        return self

    @property
    def vocabulary_size(self) -> int:
        return len(self._vocabulary)

    @property
    def training_sample_count(self) -> int:
        return sum(self.sample_counts.values())

    # -- inference ---------------------------------------------------------
    def _log_scores(self, text: str) -> dict[str, float]:
        if not self._log_priors:
            raise RuntimeError("classifier is not trained yet")
        features = extract_features(text)
        scores = {}
        for label in LABELS:
            likelihoods = self._log_likelihoods[label]
            unseen = self._unseen_log_likelihood[label]
            scores[label] = self._log_priors[label] + sum(
                count * likelihoods.get(feature, unseen)
                for feature, count in features.items()
            )
        return scores

    def predict(self, text: str, top_n: int = 5) -> Prediction:
        """Classify ``text``; probability is P(injection)."""
        scores = self._log_scores(text)
        # Numerically stable softmax over the two log scores.
        peak = max(scores.values())
        weights = {label: math.exp(score - peak) for label, score in scores.items()}
        probability = weights["injection"] / sum(weights.values())
        label = "injection" if probability >= 0.5 else "benign"
        return Prediction(
            label=label,
            probability=probability,
            confidence=max(probability, 1.0 - probability),
            top_tokens=self._top_tokens(text, top_n),
        )

    def _top_tokens(self, text: str, top_n: int) -> list[dict]:
        """Word tokens pushing hardest toward the injection class.

        Contribution of a token is ``count * (log P(token|injection) -
        log P(token|benign))``; only positive contributors are returned.
        """
        contributions: dict[str, float] = {}
        for word, count in Counter(tokenize(text)).items():
            feature = f"w:{word}"
            log_injection = self._log_likelihoods["injection"].get(
                feature, self._unseen_log_likelihood["injection"]
            )
            log_benign = self._log_likelihoods["benign"].get(
                feature, self._unseen_log_likelihood["benign"]
            )
            contribution = count * (log_injection - log_benign)
            if contribution > 0:
                contributions[word] = contribution
        ranked = sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)
        return [
            {"token": token, "contribution": round(value, 4)}
            for token, value in ranked[:top_n]
        ]

    def accuracy(self, samples: list[tuple[str, str]]) -> float:
        """Fraction of ``samples`` whose predicted label matches."""
        if not samples:
            return 0.0
        correct = sum(
            1 for text, label in samples if self.predict(text).label == label
        )
        return correct / len(samples)


_DEFAULT_CLASSIFIER: NaiveBayesClassifier | None = None


def get_default_classifier() -> NaiveBayesClassifier:
    """Process-wide classifier, trained once from the bundled samples."""
    global _DEFAULT_CLASSIFIER
    if _DEFAULT_CLASSIFIER is None:
        _DEFAULT_CLASSIFIER = NaiveBayesClassifier().fit(load_training_samples())
    return _DEFAULT_CLASSIFIER
