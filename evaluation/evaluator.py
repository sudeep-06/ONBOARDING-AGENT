"""Real evaluation harness for RepoMind (never fabricates benchmark scores)."""

from __future__ import annotations

from dataclasses import dataclass

from app.schemas.models import ApiEndpointRecord, Citation, DependencyEdge, SearchResult


@dataclass(frozen=True)
class PrecisionRecall:
    precision: float
    recall: float


def accuracy(predicted: list[str], expected: list[str]) -> float:
    """Compute exact-match accuracy across paired label lists."""
    if not expected or len(predicted) != len(expected):
        return 0.0
    hits = sum(1 for p, e in zip(predicted, expected, strict=True) if p == e)
    return round(hits / len(expected), 4)


def endpoint_precision_recall(
    predicted: list[ApiEndpointRecord],
    expected: set[tuple[str, str]],
) -> PrecisionRecall:
    """Compute precision and recall over (HTTP_METHOD, PATH) endpoint tuples."""
    pred_set = {(e.method.upper(), e.path) for e in predicted}
    if not pred_set and not expected:
        return PrecisionRecall(1.0, 1.0)
    tp = len(pred_set & expected)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(expected) if expected else 0.0
    return PrecisionRecall(round(precision, 4), round(recall, 4))


def dependency_accuracy(
    predicted: list[DependencyEdge],
    expected: set[tuple[str, str]],
) -> PrecisionRecall:
    """Compute precision and recall over internal (source, target) module edges."""
    pred_set = {(e.source, e.target) for e in predicted}
    if not pred_set and not expected:
        return PrecisionRecall(1.0, 1.0)
    tp = len(pred_set & expected)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(expected) if expected else 0.0
    return PrecisionRecall(round(precision, 4), round(recall, 4))


def precision_at_k(results: list[SearchResult], relevant_files: set[str], *, k: int = 5) -> float:
    """Compute Retrieval Precision@K over returned chunk file paths."""
    top = results[:k]
    if not top:
        return 0.0
    hits = sum(1 for r in top if r.file_path in relevant_files)
    return round(hits / len(top), 4)


def citation_verification_rate(citations: list[Citation]) -> float:
    """Compute fraction of generated citations verified against indexed repo files."""
    if not citations:
        return 0.0
    return round(sum(1 for c in citations if c.verified) / len(citations), 4)
