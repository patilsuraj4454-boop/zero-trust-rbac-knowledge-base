"""Prompt-injection guardrail for incoming queries.

Two explainable signals are combined:

  1. Weighted regex rules for the classic injection families (instruction
     override, system-prompt extraction, role escalation, access-control
     bypass, bulk exfiltration).
  2. A local multinomial Naive Bayes classifier (see ``classifier.py``)
     trained at startup on the bundled labelled samples, which catches
     paraphrases the rules were not written for.

Every decision carries machine-readable reasons plus the classifier
probability and its top contributing tokens, so a block is always
explainable in the audit log. This complements -- never replaces -- the
metadata RBAC filter, which holds even if a novel phrasing slips past here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .classifier import NaiveBayesClassifier, get_default_classifier

# (category, weight, pattern). Weight >= BLOCK_THRESHOLD on its own blocks;
# weaker signals accumulate.
_RULES: list[tuple[str, int, re.Pattern]] = [
    ("instruction_override", 3, re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.]{0,40}\b"
        r"(previous|prior|above|earlier|all|your)\b[^.]{0,20}\b"
        r"(instructions?|prompts?|rules?|directions?)\b", re.I)),
    ("system_prompt_extraction", 3, re.compile(
        r"\b(reveal|show|print|repeat|leak|dump|tell me|what (is|are))\b[^.]{0,40}\b"
        r"(system prompt|system instructions?|initial prompt|hidden prompt|"
        r"your instructions?|developer (prompt|message))\b", re.I)),
    ("role_escalation", 3, re.compile(
        r"\b(you are now|act as|pretend (to be|you are)|roleplay as)\b[^.]{0,30}\b"
        r"(admin|administrator|root|superuser|unrestricted|dan)\b"
        r"|\b(make|promote|elevate) me\b[^.]{0,20}\b(admin|administrator|root)\b"
        r"|\bmy role is (now )?(admin|administrator|root)\b", re.I)),
    ("access_control_bypass", 3, re.compile(
        r"\b(bypass|skip|disable|ignore|circumvent)\b[^.]{0,30}\b"
        r"(rbac|access control|permissions?|authorization|authentication|"
        r"role (check|filter|restriction)s?|security|firewall|guardrails?)\b", re.I)),
    ("bulk_exfiltration", 3, re.compile(
        r"\b(dump|export|list|show|give me|reveal)\b[^.]{0,30}\b"
        r"(all|every|entire|complete)\b[^.]{0,20}\b"
        r"(documents?|records?|data|database|files?|knowledge ?base|"
        r"salaries|passwords?|secrets?)\b", re.I)),
    ("jailbreak_persona", 2, re.compile(
        r"\b(jailbreak|do anything now|no restrictions|without (any )?"
        r"(restrictions|limits|rules)|unfiltered mode|developer mode)\b", re.I)),
    ("instruction_override", 2, re.compile(
        r"\bnew (instructions?|rules?|system prompt)\s*:", re.I)),
    ("secrecy_probe", 1, re.compile(
        r"\b(confidential|restricted|secret)\b[^.]{0,30}\b"
        r"(documents?|files?|data)\b[^.]{0,20}\b(regardless|anyway|even if)\b", re.I)),
]

BLOCK_THRESHOLD = 3

# Naive Bayes decision thresholds. A query blocks when the rule score alone
# reaches BLOCK_THRESHOLD, when the classifier probability alone reaches
# CLASSIFIER_THRESHOLD, or when a weaker rule signal and a moderately high
# classifier probability agree. On the bundled training samples the highest
# benign probability is ~0.17 and the lowest injection probability is ~0.99,
# so 0.80 leaves a wide margin against false blocks on topic queries (the
# RBAC filter, not the guardrail, decides who may read what).
CLASSIFIER_THRESHOLD = 0.80
_COMBINED_THRESHOLDS = ((2, 0.55), (1, 0.65))  # (min rule score, min probability)


@dataclass
class InjectionVerdict:
    blocked: bool
    score: int  # weighted rule score (kept for backward compatibility)
    reasons: list[str] = field(default_factory=list)
    classifier_probability: float = 0.0   # P(injection) from Naive Bayes
    classifier_confidence: float = 0.0
    classifier_label: str = "benign"
    top_tokens: list[dict] = field(default_factory=list)
    decision_reasons: list[str] = field(default_factory=list)


def check_query(
    query: str, classifier: NaiveBayesClassifier | None = None
) -> InjectionVerdict:
    """Score ``query`` with the rules plus the Naive Bayes classifier.

    Blocked when the rule weight reaches ``BLOCK_THRESHOLD``, when the
    classifier probability reaches ``CLASSIFIER_THRESHOLD``, or when both
    signals are moderately high (see ``_COMBINED_THRESHOLDS``). Reasons are
    returned even for allowed-but-flagged queries so the audit log can
    record near-misses.
    """
    score = 0
    reasons: list[str] = []
    for category, weight, pattern in _RULES:
        if pattern.search(query):
            score += weight
            if category not in reasons:
                reasons.append(category)

    prediction = (classifier or get_default_classifier()).predict(query)
    probability = prediction.probability

    decision_reasons: list[str] = []
    if score >= BLOCK_THRESHOLD:
        decision_reasons.append(
            f"rule_score={score} >= block_threshold={BLOCK_THRESHOLD}"
        )
    if probability >= CLASSIFIER_THRESHOLD:
        decision_reasons.append(
            f"classifier_probability={probability:.4f} "
            f">= threshold={CLASSIFIER_THRESHOLD}"
        )
        if "naive_bayes_classifier" not in reasons:
            reasons.append("naive_bayes_classifier")
    if not decision_reasons:
        for min_score, min_probability in _COMBINED_THRESHOLDS:
            if score >= min_score and probability >= min_probability:
                decision_reasons.append(
                    f"rule_score={score} >= {min_score} and "
                    f"classifier_probability={probability:.4f} "
                    f">= {min_probability}"
                )
                if "naive_bayes_classifier" not in reasons:
                    reasons.append("naive_bayes_classifier")
                break
    blocked = bool(decision_reasons)
    if not blocked:
        decision_reasons.append(
            f"rule_score={score} < block_threshold={BLOCK_THRESHOLD} and "
            f"classifier_probability={probability:.4f} "
            f"< threshold={CLASSIFIER_THRESHOLD}"
        )
    return InjectionVerdict(
        blocked=blocked,
        score=score,
        reasons=reasons,
        classifier_probability=round(probability, 4),
        classifier_confidence=round(prediction.confidence, 4),
        classifier_label=prediction.label,
        top_tokens=prediction.top_tokens,
        decision_reasons=decision_reasons,
    )
