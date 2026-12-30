"""Core data models for the zero-trust RBAC knowledge base."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """A knowledge-base document with metadata-level access tags.

    ``allowed_roles`` is the authoritative access list. There is no implicit
    bypass for any role (including ``admin``): if a role is not listed, the
    document is excluded before retrieval ever runs.
    """

    doc_id: str
    title: str
    body: str
    allowed_roles: frozenset[str]
    department: str
    classification: str = "internal"  # public | internal | confidential | restricted

    def is_visible_to(self, role: str) -> bool:
        return role in self.allowed_roles


@dataclass(frozen=True)
class Principal:
    """An authenticated caller."""

    username: str
    role: str
    department: str


@dataclass
class SearchHit:
    doc_id: str
    title: str
    department: str
    classification: str
    score: float  # TF-IDF cosine similarity, in (0, 1]
    snippet: str  # PII-masked excerpt
    pii_masked: int = 0
    vector_score: float = 0.0  # explicit alias of ``score``

    def __post_init__(self) -> None:
        if not self.vector_score:
            self.vector_score = self.score


@dataclass
class QueryResult:
    status: str  # "allowed" | "blocked" | "denied"
    message: str
    hits: list[SearchHit] = field(default_factory=list)
    injection_reasons: list[str] = field(default_factory=list)
    # Guardrail detail. Probability is None when the guardrail never ran
    # (authentication failure / empty query).
    injection_probability: float | None = None
    injection_rule_score: int = 0
    injection_top_tokens: list[dict] = field(default_factory=list)
    injection_decision_reasons: list[str] = field(default_factory=list)
    permitted_doc_count: int = 0
    total_doc_count: int = 0
    pii_masked_total: int = 0

    @property
    def ok(self) -> bool:
        return self.status == "allowed"
