"""Web server: dashboard at / and JSON API for the RBAC knowledge base.

Run:  python app.py            (then open http://localhost:8000)
Port: set the PORT environment variable to change it.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rbac_kb.engine import KnowledgeBase  # noqa: E402
from rbac_kb.injection import CLASSIFIER_THRESHOLD  # noqa: E402
from rbac_kb.models import Document  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
LOGGER = logging.getLogger(__name__)
def _log(event, **fields):
    LOGGER.info(json.dumps({"event": event, **fields}))
MAX_BODY = int(os.environ.get("MAX_BODY_BYTES", str(5 * 1024 * 1024)))
AUDIT_PATH = os.environ.get("AUDIT_PATH", str(ROOT / "data" / "audit.jsonl"))
KB = KnowledgeBase(audit_path=AUDIT_PATH)


def query_payload(payload: dict) -> dict:
    username = str(payload.get("username") or payload.get("user") or "")
    role = str(payload.get("role") or payload.get("claimed_role") or "")
    query = str(payload.get("query") or "")
    if not username or not role or not query.strip():
        raise ValueError("username, role and query are required")
    top_k = max(1, min(int(payload.get("top_k") or 3), 20))
    result = KB.query(username, role, query, top_k=top_k)
    body = asdict(result)
    body["ok"] = result.ok
    # Each hit already carries score/vector_score (TF-IDF cosine). The
    # nested block mirrors the flat injection_* fields for convenience.
    body["injection_classifier"] = {
        "probability": result.injection_probability,
        "rule_score": result.injection_rule_score,
        "threshold": CLASSIFIER_THRESHOLD,
        "decision": (
            "not_evaluated" if result.injection_probability is None
            else "blocked" if result.status == "blocked" else "allowed"
        ),
        "decision_reasons": result.injection_decision_reasons,
        "top_tokens": result.injection_top_tokens,
    }
    return body


def add_document(payload: dict) -> dict:
    required = ("doc_id", "title", "body", "allowed_roles")
    missing = [key for key in required if not payload.get(key)]
    if missing:
        raise ValueError(f"missing fields: {', '.join(missing)}")
    roles = payload["allowed_roles"]
    if isinstance(roles, str):
        roles = [r.strip() for r in roles.split(",") if r.strip()]
    document = Document(
        doc_id=str(payload["doc_id"]),
        title=str(payload["title"]),
        body=str(payload["body"]),
        allowed_roles=frozenset(str(r) for r in roles),
        department=str(payload.get("department") or "general"),
        classification=str(payload.get("classification") or "internal"),
    )
    KB.documents = [d for d in KB.documents if d.doc_id != document.doc_id]
    KB.documents.append(document)
    return {"added": document.doc_id, "total_documents": len(KB.documents)}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        parsed = urlparse(self.path)
        params = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        if parsed.path in ("/", "/index.html", "/dashboard.html"):
            page = (ROOT / "dashboard.html").read_bytes()
            self._send(200, page, "text/html; charset=utf-8")
        elif parsed.path in ("/health", "/api/health"):
            self._json(200, {
                "status": "ok", "service": "zero-trust-rbac-kb",
                "documents": len(KB.documents),
                "classifier": {
                    "type": "multinomial_naive_bayes",
                    "training_samples": KB.classifier.training_sample_count,
                    "injection_samples": KB.classifier.sample_counts["injection"],
                    "benign_samples": KB.classifier.sample_counts["benign"],
                    "vocabulary_size": KB.classifier.vocabulary_size,
                    "threshold": CLASSIFIER_THRESHOLD,
                },
            })
        elif parsed.path == "/api/users":
            self._json(200, {"users": [asdict(u) for u in KB.users.values()]})
        elif parsed.path == "/api/docs":
            username = params.get("username") or params.get("user") or ""
            role = params.get("role") or ""
            if KB.authenticate(username, role) is None:
                self._json(403, {"error": "unknown user or role mismatch"})
                return
            docs = KB.permitted_documents(role)
            self._json(200, {"permitted": len(docs),
                             "total": len(KB.documents),
                             "documents": [
                                 {"doc_id": d.doc_id, "title": d.title,
                                  "department": d.department,
                                  "classification": d.classification}
                                 for d in docs]})
        elif parsed.path == "/api/audit":
            entries = KB.audit.read_all() if KB.audit else []
            self._json(200, {"entries": entries[-50:]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._json(400, {"error": "invalid Content-Length"}); return
        if length <= 0 or length > MAX_BODY:
            self._json(413, {"error": "request body missing or too large"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("JSON object body is required")
            if self.path == "/api/query":
                self._json(200, query_payload(payload))
            elif self.path == "/api/documents":
                self._json(201, add_document(payload))
            else:
                self._json(404, {"error": "not found"})
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # keep the server up on bad input
            self._json(500, {"error": "internal server error"})

    def log_message(self, format, *args) -> None:
        _log("http_request", method=self.command, path=self.path, client=self.client_address[0])


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Zero-Trust RBAC Knowledge Base running at http://localhost:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
