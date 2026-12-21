from datetime import datetime, timezone
from uuid import UUID

from app.schemas.search import SearchResponse, SearchResultItem
from evaluation.simple_eval import (
    QueryMetrics,
    evaluate_response,
    load_queries,
    summarize,
)


def make_result(
    incident_id: int,
    rank: int,
    *,
    rank_before: int | None = None,
) -> SearchResultItem:
    return SearchResultItem(
        id=UUID(int=incident_id),
        title=f"Incident {incident_id}",
        content="Evaluation fixture",
        category="delay",
        severity_level=3,
        occurred_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
        rank_before=rank_before if rank_before is not None else rank,
        rank_after=rank,
    )


def test_evaluation_queries_have_fixed_tuning_and_test_splits():
    dataset = load_queries()

    assert len(dataset["queries"]) == 13
    assert sum(query["split"] == "tuning" for query in dataset["queries"]) == 9
    assert sum(query["split"] == "test" for query in dataset["queries"]) == 4


def test_evaluate_response_reports_reciprocal_rank_and_relevant_rank_shift():
    response = SearchResponse(
        query="query",
        mode="hybrid+rerank",
        total_candidates=3,
        results=[
            make_result(1, 1, rank_before=2),
            make_result(2, 2, rank_before=1),
            make_result(3, 3),
        ],
    )
    baseline = SearchResponse(
        query="query",
        mode="hybrid",
        total_candidates=3,
        results=[
            make_result(2, 1),
            make_result(1, 2),
            make_result(3, 3),
        ],
    )

    metrics = evaluate_response(
        response,
        relevant_ids={str(UUID(int=1))},
        baseline=baseline,
    )

    assert metrics.reciprocal_rank == 1.0
    assert metrics.hit_at_3 == 1
    assert metrics.first_relevant_rank == 1
    assert metrics.relevant_rank_shifts == (1,)


def test_summarize_counts_misses_at_cutoff_plus_one():
    summary = summarize(
        [
            QueryMetrics(
                reciprocal_rank=0.5,
                hit_at_3=1,
                first_relevant_rank=2,
                relevant_rank_shifts=(),
            ),
            QueryMetrics(
                reciprocal_rank=0.0,
                hit_at_3=0,
                first_relevant_rank=None,
                relevant_rank_shifts=(),
            ),
        ],
        top_k=10,
    )

    assert summary["mrr"] == 0.25
    assert summary["hit_at_3"] == 0.5
    assert summary["mean_first_relevant_rank"] == 6.5
