"""Retrieval and answer metrics.

The answer metrics are simple, automatic proxies. They are not a substitute for
a human judging relevance or faithfulness, and are reported as proxies.
"""

from __future__ import annotations

import re
from statistics import mean, median

Key = tuple[str, int | None]  # (filename, page or None)


def is_relevant(filename: str, page: int | None, relevant: list[dict]) -> bool:
    return any(
        filename == r["filename"] and ("page" not in r or page == r["page"]) for r in relevant
    )


def precision_at_k(ranked: list[Key], relevant: list[dict], k: int) -> float:
    return sum(is_relevant(f, p, relevant) for f, p in ranked[:k]) / k


def recall_at_k(ranked: list[Key], relevant: list[dict], k: int) -> float:
    found = sum(any(is_relevant(f, p, [r]) for f, p in ranked[:k]) for r in relevant)
    return found / len(relevant)


def reciprocal_rank(ranked: list[Key], relevant: list[dict]) -> float:
    for rank, (filename, page) in enumerate(ranked, start=1):
        if is_relevant(filename, page, relevant):
            return 1.0 / rank
    return 0.0


def keywords_present(answer: str, groups: list[list[str]]) -> bool:
    lowered = answer.lower()
    return all(any(option.lower() in lowered for option in group) for group in groups)


def unsupported_numbers(answer: str, context: str, question: str) -> list[str]:
    """Numbers stated in the answer that appear in neither the sources nor the question."""
    without_citations = re.sub(r"\[[\d,\s]+\]", " ", answer)

    def numbers(text: str) -> set[str]:
        return {n.replace(",", ".").rstrip(".") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}

    return sorted(numbers(without_citations) - numbers(context) - numbers(question))


def average(values: list[float]) -> float | None:
    return round(mean(values), 3) if values else None


def middle(values: list[float]) -> float | None:
    return round(median(values), 2) if values else None
