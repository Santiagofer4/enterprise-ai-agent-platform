
from typing import Any

from app.services.search_service import SearchService
from app.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


async def evaluate_retrieval_dataset(
    search_service: SearchService,
    dataset: dict[str, Any],
    k: int = 5,
) -> dict[str, Any]:
    """Evaluate retrieval performance across a labeled dataset.

    Executes each query using the SearchService and calculates
    Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).

    Args:
        search_service: Service used to retrieve relevant chunks.
        dataset: Dataset containing queries and relevant chunk IDs.
        k: Number of results to retrieve for each query.

    Returns:
        A dictionary containing per-query metrics and aggregated metrics.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    queries = dataset.get("queries", [])

    if not queries:
        raise ValueError("dataset must contain at least one query")

    query_results: list[dict[str, Any]] = []

    precision_scores: list[float] = []
    recall_scores: list[float] = []
    reciprocal_rank_scores: list[float] = []

    for query_item in queries:
        query = query_item["query"]
        relevant_ids = query_item["relevant_chunk_ids"]

        retrieved_results = await search_service.search(
            query=query,
            top_k=k,
        )

        retrieved_ids = [
            result.id
            for result in retrieved_results
        ]

        precision = precision_at_k(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            k=k,
        )

        recall = recall_at_k(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            k=k,
        )

        rr = reciprocal_rank(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        reciprocal_rank_scores.append(rr)

        query_results.append(
            {
                "query": query,
                "retrieved_ids": retrieved_ids,
                "relevant_ids": list(relevant_ids),
                "precision_at_k": precision,
                "recall_at_k": recall,
                "reciprocal_rank": rr,
            }
        )

    number_of_queries = len(query_results)

    mean_precision = sum(precision_scores) / number_of_queries
    mean_recall = sum(recall_scores) / number_of_queries
    mean_reciprocal_rank = (
        sum(reciprocal_rank_scores) / number_of_queries
    )

    return {
        "dataset_name": dataset.get("dataset_name"),
        "k": k,
        "number_of_queries": number_of_queries,
        "metrics": {
            "precision_at_k": mean_precision,
            "recall_at_k": mean_recall,
            "mrr": mean_reciprocal_rank,
        },
        "query_results": query_results,
    }
