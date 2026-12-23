"""Evaluation metric definitions."""

from tests.evaluation import metrics

RANKED = [("a.pdf", 1), ("b.txt", None), ("a.pdf", 2)]


def test_ranking_metrics():
    relevant = [{"filename": "a.pdf", "page": 2}]

    assert metrics.precision_at_k(RANKED, relevant, 3) == 1 / 3
    assert metrics.recall_at_k(RANKED, relevant, 1) == 0.0
    assert metrics.recall_at_k(RANKED, relevant, 3) == 1.0
    assert metrics.reciprocal_rank(RANKED, relevant) == 1 / 3
    assert metrics.reciprocal_rank(RANKED, [{"filename": "z"}]) == 0.0


def test_answer_proxies():
    assert metrics.keywords_present("It is 6,5 hours", [["6.5", "6,5"], ["hour"]])
    assert not metrics.keywords_present("It is long", [["6.5"]])
    assert metrics.unsupported_numbers("Runs 6.5 h [1], costs 900.", "6.5 hours", "?") == ["900"]
    assert metrics.average([]) is None
