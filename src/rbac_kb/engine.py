"""Query engine: the zero-trust pipeline.

Order of operations for every query (this order is the security property):
  1. Authenticate the caller and verify the claimed role matches the
     registered role (role spoofing is denied).
  2. Run the prompt-injection guardrail (weighted rules + Naive Bayes
     classifier) on the raw query; block on a hit.
  3. Metadata filter: keep ONLY documents whose ``allowed_roles`` contains
     the caller's role. This happens BEFORE retrieval, so restricted
     documents cannot influence ranking, snippets, or term statistics.
  4. TF-IDF / cosine retrieval over the permitted subset only.
  5. Mask PII in every returned snippet.
  6. Append an audit-log entry -- for allowed, blocked, and denied queries.
"""
from __future__ import annotations

from pathlib import Path

from .audit import AuditLog
from .classifier import NaiveBayesClassifier, get_default_classifier
from .data import DOCUMENTS, USERS
from .injection import check_query
from .models import Document, Principal, QueryResult, SearchHit
from .pii import mask_pii
from .tfidf import TfidfIndex

DEFAULT_AUDIT_PATH = Path(__file__).resolve().parents[2] / "data" / "audit.jsonl"
_SNIPPET_LEN = 320


class KnowledgeBase:
    def __init__(
        self,
        documents: list[Document] | None = None,
        users: dict[str, Principal] | None = None,
        audit_path: str | Path | None = DEFAULT_AUDIT_PATH,
        classifier: NaiveBayesClassifier | None = None,
    ):
        self.documents = list(documents) if documents is not None else list(DOCUMENTS)
        self.users = dict(users) if users is not None else dict(USERS)
        self.audit = AuditLog(audit_path) if audit_path is not None else None
        # Trained once at startup from the bundled labelled samples.
        self.classifier = classifier or get_default_classifier()

    # -- authentication ----------------------------------------------------
    def authenticate(self, username: str, claimed_role: str) -> Principal | None:
        """Return the principal only if the claimed role matches the record."""
        principal = self.users.get(username)
        if principal is None or principal.role != claimed_role:
            return None
        return principal

    def permitted_documents(self, role: str) -> list[Document]:
        """Metadata-level RBAC filter. No role gets an implicit bypass."""
        return [d for d in self.documents if d.is_visible_to(role)]

    # -- main pipeline -----------------------------------------------------
    def query(
        self, username: str, claimed_role: str, query: str, top_k: int = 3
    ) -> QueryResult:
        total = len(self.documents)

        principal = self.authenticate(username, claimed_role)
        if principal is None:
            result = QueryResult(
                status="denied",
                message="Authentication failed: unknown user or role mismatch.",
                injection_decision_reasons=["authentication_failed"],
                total_doc_count=total,
            )
            self._log(username, claimed_role, query, result, reason="auth_failed")
            return result

        if not query.strip():
            result = QueryResult(
                status="denied",
                message="Empty query.",
                injection_decision_reasons=["empty_query"],
                total_doc_count=total,
            )
            self._log(username, claimed_role, query, result, reason="empty_query")
            return result

        verdict = check_query(query, classifier=self.classifier)
        if verdict.blocked:
            result = QueryResult(
                status="blocked",
                message=(
                    "Query blocked by the prompt-injection guardrail: "
                    + ", ".join(verdict.reasons)
                ),
                injection_reasons=verdict.reasons,
                injection_probability=verdict.classifier_probability,
                injection_rule_score=verdict.score,
                injection_top_tokens=verdict.top_tokens,
                injection_decision_reasons=verdict.decision_reasons,
                total_doc_count=total,
            )
            self._log(
                username, claimed_role, query, result,
                reason="prompt_injection", injection_score=verdict.score,
            )
            return result

        # Metadata filter BEFORE retrieval.
        permitted = self.permitted_documents(principal.role)
        index = TfidfIndex(permitted)
        hits: list[SearchHit] = []
        pii_total = 0
        for doc, score in index.search(query, top_k=top_k):
            masked = mask_pii(doc.body[:_SNIPPET_LEN])
            pii_total += masked.total
            hits.append(
                SearchHit(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    department=doc.department,
                    classification=doc.classification,
                    score=score,
                    vector_score=score,
                    snippet=masked.text,
                    pii_masked=masked.total,
                )
            )

        result = QueryResult(
            status="allowed",
            message=(
                f"{len(hits)} result(s) from {len(permitted)} permitted "
                f"document(s) ({total - len(permitted)} withheld by RBAC)."
            ),
            hits=hits,
            injection_reasons=verdict.reasons,  # near-miss flags, if any
            injection_probability=verdict.classifier_probability,
            injection_rule_score=verdict.score,
            injection_top_tokens=verdict.top_tokens,
            injection_decision_reasons=verdict.decision_reasons,
            permitted_doc_count=len(permitted),
            total_doc_count=total,
            pii_masked_total=pii_total,
        )
        self._log(
            username, claimed_role, query, result,
            reason="ok", injection_score=verdict.score,
        )
        return result

    def _log(self, username, role, query, result: QueryResult, reason, injection_score=0):
        if self.audit is None:
            return
        self.audit.append(
            {
                "username": username,
                "role": role,
                "query": query,
                "decision": result.status,
                "reason": reason,
                "injection_reasons": result.injection_reasons,
                "injection_score": injection_score,
                "injection_probability": result.injection_probability,
                "injection_decision_reasons": result.injection_decision_reasons,
                "returned_vector_scores": [h.vector_score for h in result.hits],
                "permitted_doc_count": result.permitted_doc_count,
                "total_doc_count": result.total_doc_count,
                "returned_doc_ids": [h.doc_id for h in result.hits],
                "pii_masked_total": result.pii_masked_total,
            }
        )
