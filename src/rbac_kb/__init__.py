"""Zero-trust RBAC knowledge base with a prompt-injection firewall."""
from .classifier import NaiveBayesClassifier, Prediction
from .engine import KnowledgeBase
from .injection import check_query
from .models import Document, Principal, QueryResult
from .pii import mask_pii

__all__ = [
    "Document",
    "KnowledgeBase",
    "NaiveBayesClassifier",
    "Prediction",
    "Principal",
    "QueryResult",
    "check_query",
    "mask_pii",
]
