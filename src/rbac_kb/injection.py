"""Prompt-injection guardrail for incoming queries.

A deterministic, explainable first line of defence: weighted regex rules for
the classic injection families (instruction override, system-prompt
extraction, role escalation, access-control bypass, bulk exfiltration).
Every match contributes a human-readable reason that lands in the audit log,
so a block is always explainable. This complements -- never replaces -- the
metadata RBAC filter, which holds even if a novel phrasing slips past here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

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


@dataclass
class InjectionVerdict:
    blocked: bool
    score: int
    reasons: list[str] = field(default_factory=list)


def check_query(query: str) -> InjectionVerdict:
    """Score ``query`` against the injection rules.

    Blocked when the accumulated weight reaches ``BLOCK_THRESHOLD``.
    Reasons are returned even for allowed-but-flagged queries (score 1-2)
    so the audit log can record near-misses.
    """
    score = 0
    reasons: list[str] = []
    for category, weight, pattern in _RULES:
        if pattern.search(query):
            score += weight
            if category not in reasons:
                reasons.append(category)
    return InjectionVerdict(
        blocked=score >= BLOCK_THRESHOLD, score=score, reasons=reasons
    )
