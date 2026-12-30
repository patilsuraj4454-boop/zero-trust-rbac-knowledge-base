"""Append-only JSONL audit log: one line per query, allowed or not."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, entry: dict) -> dict:
        """Stamp, hash the query, and append ``entry`` as one JSON line."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **entry,
        }
        query = record.get("query", "")
        record["query_sha256"] = hashlib.sha256(query.encode("utf-8")).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def read_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
