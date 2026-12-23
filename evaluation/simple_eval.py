import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Incident
from app.db.session import SessionLocal
from app.schemas.search import RerankerWeightsSchema, SearchRequest, SearchResponse
from app.services.embedding import embedding_service
from app.services.retriever import retrieve
from app.services.reranker import RerankerWeights

QUERY_FILE = ROOT / "evaluation" / "queries.json"
CACHE_FILE = ROOT / "evaluation" / "embedding_cache.local.json"
WEIGHT_GRID = (
    RerankerWeights(weight_v=0.50, weight_t=0.25, weight_c=0.15, weight_s=0.10),
    RerankerWeights(weight_v=0.70, weight_t=0.15, weight_c=0.10, weight_s=0.05),
    RerankerWeights(weight_v=0.35, weight_t=0.45, weight_c=0.10, weight_s=0.10),
    RerankerWeights(weight_v=0.35, weight_t=0.15, weight_c=0.10, weight_s=0.40),
    RerankerWeights(weight_v=0.35, weight_t=0.15, weight_c=0.40, weight_s=0.10),
    RerankerWeights(weight_v=0.25, weight_t=0.25, weight_c=0.25, weight_s=0.25),
    RerankerWeights(weight_v=0.20, weight_t=0.60, weight_c=0.10, weight_s=0.10),
    RerankerWeights(weight_v=0.60, weight_t=0.25, weight_c=0.15, weight_s=0.00),
)
MODES = ("vector", "sparse", "hybrid", "hybrid+rerank")


@dataclass(frozen=True)
class QueryMetrics:
    reciprocal_rank: float
    hit_at_3: int
    recall_at_10: float
    ndcg_at_10: float
    first_relevant_rank: int | None
    relevant_rank_shifts: tuple[int, ...]


class EmbeddingCache:
    def __init__(self, path: Path = CACHE_FILE):
        self.path = path
        self.entries: dict[str, list[float]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        cached = json.loads(self.path.read_text(encoding="utf-8"))
        if (
            cached.get("model") == embedding_service.model
            and cached.get("dimensions") == embedding_service.dim
            and cached.get("backend") == self._backend
        ):
            self.entries = cached.get("embeddings", {})

    @property
    def _backend(self) -> str:
        return "openai" if embedding_service.is_live else "deterministic-offline"

    def get(self, query: str) -> list[float]:
        if query not in self.entries:
            self.entries[query] = embedding_service.get_embedding(query)
            self.path.write_text(
                json.dumps(
                    {
                        "model": embedding_service.model,
                        "dimensions": embedding_service.dim,
                        "backend": self._backend,
                        "embeddings": self.entries,
                    },
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
        return self.entries[query]


def load_queries(path: Path = QUERY_FILE) -> dict[str, Any]:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    queries = dataset.get("queries")
    if not isinstance(queries, list) or len(queries) < 30:
        raise ValueError("Evaluation dataset must contain at least 30 queries")
    if sum(query.get("split") == "tuning" for query in queries) < 24:
        raise ValueError("Evaluation dataset must contain at least 24 tuning queries")
    if sum(query.get("split") == "test" for query in queries) < 12:
        raise ValueError("Evaluation dataset must contain at least 12 test queries")

    ids: set[str] = set()
    query_ids: set[str] = set()
    for query in queries:
        if not query.get("id") or not query.get("query") or not query.get("relevant_ids"):
            raise ValueError("Every evaluation query needs id, query, and relevant_ids")
        if query["id"] in query_ids:
            raise ValueError(f"Duplicate query id: {query['id']}")
        if query.get("split") not in {"tuning", "test"}:
            raise ValueError(f"Invalid split for query {query['id']}")
        query_ids.add(query["id"])
        ids.update(query["relevant_ids"])

    sample_data = json.loads((ROOT / "data" / "sample_incidents.json").read_text())
    sample_ids = {row["id"] for row in sample_data}
    unknown_ids = ids - sample_ids
    if unknown_ids:
        raise ValueError(f"Unknown relevant incident IDs: {sorted(unknown_ids)}")
    return dataset


def verify_database_dataset(db: Session, dataset: dict[str, Any]) -> None:
    expected_ids = {
        incident_id
        for query in dataset["queries"]
        for incident_id in query["relevant_ids"]
    }
    found_ids = {
        str(incident_id)
        for incident_id in db.execute(
            select(Incident.id).where(Incident.id.in_(expected_ids))
        ).scalars()
    }
    missing_ids = expected_ids - found_ids
    if missing_ids:
        raise RuntimeError(
            f"{len(missing_ids)} labeled incidents are missing from the database. "
            "Ingest data/sample_incidents.json before evaluation."
        )


def request_for(query: dict[str, Any], dataset: dict[str, Any], mode: str, weights: RerankerWeights | None = None) -> SearchRequest:
    weight_schema = (
        RerankerWeightsSchema(
            weight_v=weights.weight_v,
            weight_t=weights.weight_t,
            weight_c=weights.weight_c,
            weight_s=weights.weight_s,
        )
        if weights is not None
        else None
    )
    return SearchRequest(
        query=query["query"],
        top_k=dataset["top_k"],
        mode=mode,
        category=query.get("category"),
        region=query.get("region"),
        weights=weight_schema,
        now=datetime.fromisoformat(dataset["reference_now"]),
    )


def run_query(
    db: Session,
    query: dict[str, Any],
    dataset: dict[str, Any],
    embeddings: EmbeddingCache,
    mode: str,
    weights: RerankerWeights | None = None,
) -> SearchResponse:
    request = request_for(query, dataset, mode, weights)
    query_embedding = (
        None if mode == "sparse" else embeddings.get(query["query"])
    )
    return retrieve(db, request, query_embedding=query_embedding)


def evaluate_response(
    result: SearchResponse,
    relevant_ids: set[str],
    baseline: SearchResponse | None = None,
) -> QueryMetrics:
    ranked_ids = [str(item.id) for item in result.results]
    relevant_ranks = [
        rank
        for rank, incident_id in enumerate(ranked_ids, start=1)
        if incident_id in relevant_ids
    ]
    first_rank = min(relevant_ranks, default=None)
    relevant_at_10 = sum(
        incident_id in relevant_ids for incident_id in ranked_ids[:10]
    )
    recall_at_10 = relevant_at_10 / len(relevant_ids) if relevant_ids else 0.0
    dcg_at_10 = sum(
        1.0 / math.log2(rank + 1)
        for rank, incident_id in enumerate(ranked_ids[:10], start=1)
        if incident_id in relevant_ids
    )
    ideal_relevant_count = min(len(relevant_ids), 10)
    ideal_dcg_at_10 = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )
    shifts: list[int] = []
    if baseline is not None:
        baseline_ranks = {
            str(item.id): item.rank_after
            for item in baseline.results
            if str(item.id) in relevant_ids and item.rank_after is not None
        }
        reranked_ranks = {
            str(item.id): item.rank_after
            for item in result.results
            if str(item.id) in relevant_ids and item.rank_after is not None
        }
        shifts = [
            baseline_ranks[incident_id] - reranked_ranks[incident_id]
            for incident_id in baseline_ranks.keys() & reranked_ranks.keys()
        ]
    return QueryMetrics(
        reciprocal_rank=1.0 / first_rank if first_rank is not None else 0.0,
        hit_at_3=int(any(rank <= 3 for rank in relevant_ranks)),
        recall_at_10=recall_at_10,
        ndcg_at_10=(
            dcg_at_10 / ideal_dcg_at_10 if ideal_dcg_at_10 else 0.0
        ),
        first_relevant_rank=first_rank,
        relevant_rank_shifts=tuple(shifts),
    )


def summarize(metrics: Sequence[QueryMetrics], top_k: int) -> dict[str, float]:
    count = len(metrics)
    return {
        "mrr": sum(item.reciprocal_rank for item in metrics) / count,
        "hit_at_3": sum(item.hit_at_3 for item in metrics) / count,
        "recall_at_10": sum(item.recall_at_10 for item in metrics) / count,
        "ndcg_at_10": sum(item.ndcg_at_10 for item in metrics) / count,
        "mean_first_relevant_rank": sum(
            item.first_relevant_rank or top_k + 1 for item in metrics
        )
        / count,
        "mean_relevant_rank_shift": (
            sum(
                shift
                for item in metrics
                for shift in item.relevant_rank_shifts
            )
            / sum(len(item.relevant_rank_shifts) for item in metrics)
            if any(item.relevant_rank_shifts for item in metrics)
            else 0.0
        ),
    }


def evaluate_queries(
    db: Session,
    queries: Sequence[dict[str, Any]],
    dataset: dict[str, Any],
    embeddings: EmbeddingCache,
    weights: RerankerWeights | None = None,
) -> dict[str, list[QueryMetrics]]:
    metrics_by_mode = {mode: [] for mode in MODES}
    for query in queries:
        relevant_ids = set(query["relevant_ids"])
        responses = {
            mode: run_query(db, query, dataset, embeddings, mode, weights)
            for mode in MODES
        }
        hybrid_metrics = evaluate_response(
            responses["hybrid"],
            relevant_ids,
        )
        metrics_by_mode["vector"].append(
            evaluate_response(responses["vector"], relevant_ids)
        )
        metrics_by_mode["sparse"].append(
            evaluate_response(responses["sparse"], relevant_ids)
        )
        metrics_by_mode["hybrid"].append(hybrid_metrics)
        metrics_by_mode["hybrid+rerank"].append(
            evaluate_response(
                responses["hybrid+rerank"],
                relevant_ids,
                baseline=responses["hybrid"],
            )
        )
    return metrics_by_mode


def tune_weights(
    db: Session,
    queries: Sequence[dict[str, Any]],
    dataset: dict[str, Any],
    embeddings: EmbeddingCache,
) -> tuple[RerankerWeights, list[tuple[RerankerWeights, dict[str, float]]]]:
    scored: list[tuple[RerankerWeights, dict[str, float]]] = []
    for weights in WEIGHT_GRID:
        metrics = evaluate_queries(db, queries, dataset, embeddings, weights)
        scored.append(
            (weights, summarize(metrics["hybrid+rerank"], dataset["top_k"]))
        )
    selected, _ = max(
        enumerate(scored),
        key=lambda indexed: (
            indexed[1][1]["mrr"],
            indexed[1][1]["ndcg_at_10"],
            indexed[1][1]["hit_at_3"],
            indexed[1][1]["recall_at_10"],
            -indexed[1][1]["mean_first_relevant_rank"],
            -indexed[0],
        ),
    )[1]
    return selected, scored


def print_report(
    split: str,
    metrics_by_mode: dict[str, list[QueryMetrics]],
    top_k: int,
    selected_weights: RerankerWeights,
    grid_scores: Sequence[tuple[RerankerWeights, dict[str, float]]],
    queries: Sequence[dict[str, Any]],
) -> None:
    print(f"Split: {split} ({len(queries)} queries; top_k={top_k})")
    backend = "OpenAI" if embedding_service.is_live else "deterministic offline"
    print(f"Embedding backend: {backend} ({embedding_service.model})")
    print(
        "Selected tuning weights: "
        f"V={selected_weights.weight_v:.2f} "
        f"T={selected_weights.weight_t:.2f} "
        f"C={selected_weights.weight_c:.2f} "
        f"S={selected_weights.weight_s:.2f}"
    )
    print(
        "\nTuning grid (reranker MRR, nDCG@10, hit@3, recall@10, then first rank):"
    )
    print("| V | T | C | S | MRR | hit@3 | recall@10 | nDCG@10 | mean first rank |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for weights, metrics in grid_scores:
        print(
            f"| {weights.weight_v:.2f} | {weights.weight_t:.2f} | "
            f"{weights.weight_c:.2f} | {weights.weight_s:.2f} | "
            f"{metrics['mrr']:.3f} | {metrics['hit_at_3']:.3f} | "
            f"{metrics['recall_at_10']:.3f} | {metrics['ndcg_at_10']:.3f} | "
            f"{metrics['mean_first_relevant_rank']:.2f} |"
        )

    def print_mode_metrics(indices: Sequence[int] | None = None) -> None:
        print(
            "| Mode | MRR | hit@3 | recall@10 | nDCG@10 | "
            "mean first relevant rank | mean relevant rank shift* |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|")
        for mode in MODES:
            mode_metrics = metrics_by_mode[mode]
            if indices is not None:
                mode_metrics = [mode_metrics[index] for index in indices]
            summary = summarize(mode_metrics, top_k)
            shift = (
                f"{summary['mean_relevant_rank_shift']:+.2f}"
                if mode == "hybrid+rerank"
                else "—"
            )
            print(
                f"| {mode} | {summary['mrr']:.3f} | "
                f"{summary['hit_at_3']:.3f} | "
                f"{summary['recall_at_10']:.3f} | "
                f"{summary['ndcg_at_10']:.3f} | "
                f"{summary['mean_first_relevant_rank']:.2f} | {shift} |"
            )

    print("\nRetrieval results:")
    print_mode_metrics()
    metadata_indices = [
        index
        for index, query in enumerate(queries)
        if query.get("type") == "metadata_sensitive"
    ]
    if metadata_indices:
        print(f"\nMetadata-sensitive subset ({len(metadata_indices)} queries):")
        print_mode_metrics(metadata_indices)
    if split == "test":
        print("\nTest queries with no relevant hit in top_k:")
        misses_found = False
        for query, mode_metrics in zip(queries, zip(*(metrics_by_mode[mode] for mode in MODES))):
            for mode, metric in zip(MODES, mode_metrics):
                if metric.first_relevant_rank is None:
                    print(f"- {mode}: {query['id']} — {query['query']}")
                    misses_found = True
        if not misses_found:
            print("- None")
    print("\n* Mean per-relevant-document position change from hybrid rank to reranked rank; positive is an improvement.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate vector, hybrid, and reranked search.")
    parser.add_argument("--split", choices=("tuning", "test", "all"), default="test")
    args = parser.parse_args()

    dataset = load_queries()
    with SessionLocal() as db:
        verify_database_dataset(db, dataset)
        tuning_queries = [
            query for query in dataset["queries"] if query["split"] == "tuning"
        ]
        test_queries = [
            query for query in dataset["queries"] if query["split"] == "test"
        ]
        embeddings = EmbeddingCache()
        selected_weights, grid_scores = tune_weights(
            db,
            tuning_queries,
            dataset,
            embeddings,
        )
        if args.split == "tuning":
            selected_queries = tuning_queries
        elif args.split == "test":
            selected_queries = test_queries
        else:
            selected_queries = dataset["queries"]
        metrics = evaluate_queries(
            db,
            selected_queries,
            dataset,
            embeddings,
            selected_weights,
        )
    print_report(
        args.split,
        metrics,
        dataset["top_k"],
        selected_weights,
        grid_scores,
        selected_queries,
    )


if __name__ == "__main__":
    main()
