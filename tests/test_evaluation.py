from datetime import datetime, timezone
import json
import math
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest

from app.schemas.search import SearchResponse, SearchResultItem
from app.services.reranker import RerankerWeights
from evaluation.simple_eval import (
    MODES,
    QueryMetrics,
    evaluate_response,
    evaluate_queries,
    load_queries,
    print_report,
    request_for,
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


def test_evaluation_queries_have_32_tuning_and_16_test_split():
    dataset = load_queries()

    assert len(dataset["queries"]) == 48
    assert sum(query["split"] == "tuning" for query in dataset["queries"]) == 32
    assert sum(query["split"] == "test" for query in dataset["queries"]) == 16
    assert dataset["label_status"] == "source_audited_user_review_recommended"
    tuning_labels = {
        incident_id
        for query in dataset["queries"]
        if query["split"] == "tuning"
        for incident_id in query["relevant_ids"]
    }
    test_labels = {
        incident_id
        for query in dataset["queries"]
        if query["split"] == "test"
        for incident_id in query["relevant_ids"]
    }
    assert tuning_labels.isdisjoint(test_labels)


def test_evaluation_labels_are_source_audited_not_retriever_derived():
    dataset = load_queries()
    sample = json.loads(
        Path("data/sample_incidents.json").read_text(encoding="utf-8")
    )
    sample_ids = {incident["id"] for incident in sample}

    assert "not retriever output" in dataset["label_note"]
    assert {query["type"] for query in dataset["queries"]} == {
        "paraphrase",
        "natural_question",
        "metadata_sensitive",
    }
    metadata_queries = [
        query
        for query in dataset["queries"]
        if query["type"] == "metadata_sensitive"
    ]
    assert len(metadata_queries) == 12
    assert all(
        query.get("category") and query.get("region")
        for query in metadata_queries
    )
    metadata_request = request_for(
        metadata_queries[0],
        dataset,
        "hybrid+rerank",
    )
    assert metadata_request.category == metadata_queries[0]["category"]
    assert metadata_request.region == metadata_queries[0]["region"]
    assert len({query["id"] for query in dataset["queries"]}) == len(
        dataset["queries"]
    )
    assert all(
        relevant_id in sample_ids
        for query in dataset["queries"]
        for relevant_id in query["relevant_ids"]
    )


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
    assert metrics.recall_at_10 == 1.0
    assert metrics.ndcg_at_10 == 1.0
    assert metrics.first_relevant_rank == 1
    assert metrics.relevant_rank_shifts == (1,)


def test_evaluate_response_reports_recall_and_ndcg_at_ten():
    response = SearchResponse(
        query="query",
        mode="sparse",
        total_candidates=11,
        results=[make_result(incident_id, incident_id) for incident_id in range(1, 12)],
    )

    metrics = evaluate_response(
        response,
        relevant_ids={str(UUID(int=2)), str(UUID(int=11))},
    )

    assert metrics.reciprocal_rank == 0.5
    assert metrics.hit_at_3 == 1
    assert metrics.recall_at_10 == 0.5
    assert metrics.ndcg_at_10 == pytest.approx(
        (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    )


def test_summarize_counts_misses_at_cutoff_plus_one():
    summary = summarize(
        [
            QueryMetrics(
                reciprocal_rank=0.5,
                hit_at_3=1,
                recall_at_10=0.25,
                ndcg_at_10=0.5,
                first_relevant_rank=2,
                relevant_rank_shifts=(),
            ),
            QueryMetrics(
                reciprocal_rank=0.0,
                hit_at_3=0,
                recall_at_10=0.0,
                ndcg_at_10=0.0,
                first_relevant_rank=None,
                relevant_rank_shifts=(),
            ),
        ],
        top_k=10,
    )

    assert summary["mrr"] == 0.25
    assert summary["hit_at_3"] == 0.5
    assert summary["recall_at_10"] == 0.125
    assert summary["ndcg_at_10"] == 0.25
    assert summary["mean_first_relevant_rank"] == 6.5


def test_print_report_separates_metadata_sensitive_metrics(capsys):
    ordinary_metric = QueryMetrics(
        reciprocal_rank=0.25,
        hit_at_3=0,
        recall_at_10=1.0,
        ndcg_at_10=0.5,
        first_relevant_rank=4,
        relevant_rank_shifts=(),
    )
    metadata_metric = QueryMetrics(
        reciprocal_rank=1.0,
        hit_at_3=1,
        recall_at_10=1.0,
        ndcg_at_10=1.0,
        first_relevant_rank=1,
        relevant_rank_shifts=(),
    )
    metrics_by_mode = {
        mode: [ordinary_metric, metadata_metric] for mode in MODES
    }
    weights = RerankerWeights(
        weight_v=0.5,
        weight_t=0.25,
        weight_c=0.15,
        weight_s=0.1,
    )
    grid_metrics = {
        "mrr": 1.0,
        "hit_at_3": 1.0,
        "recall_at_10": 1.0,
        "ndcg_at_10": 1.0,
        "mean_first_relevant_rank": 1.0,
    }

    print_report(
        "test",
        metrics_by_mode,
        top_k=10,
        selected_weights=weights,
        grid_scores=[(weights, grid_metrics)],
        queries=[
            {"id": "ordinary", "query": "general query", "type": "natural_question"},
            {"id": "metadata", "query": "latest critical incident", "type": "metadata_sensitive"},
        ],
    )

    output = capsys.readouterr().out
    assert "Metadata-sensitive subset (1 queries):" in output
    assert output.count("| vector | 1.000 |") == 1


def test_evaluation_compares_sparse_with_all_search_modes():
    assert MODES == ("vector", "sparse", "hybrid", "hybrid+rerank")


def test_evaluate_queries_collects_metrics_for_sparse_mode():
    def response_for_mode(_db, query, _dataset, _embeddings, mode, _weights):
        return SearchResponse(
            query=query["query"],
            mode=mode,
            total_candidates=1,
            results=[make_result(1, 1)],
        )

    with patch(
        "evaluation.simple_eval.run_query",
        side_effect=response_for_mode,
    ):
        metrics = evaluate_queries(
            MagicMock(),
            [{"query": "sample", "relevant_ids": [str(UUID(int=1))]}],
            {"top_k": 5},
            MagicMock(),
        )

    assert set(metrics) == set(MODES)
    assert len(metrics["sparse"]) == 1
    assert metrics["sparse"][0].reciprocal_rank == 1.0
    assert metrics["sparse"][0].ndcg_at_10 == 1.0
