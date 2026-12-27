
from collections.abc import Collection, Sequence


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Collection[str],
    k: int,
) -> float:
    """Calculate Precision@K for a ranked list of retrieved chunk IDs.

    Precision@K = relevant retrieved chunks in top K / K.

    The denominator is K, even if fewer than K chunks were retrieved.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant_set = set(relevant_ids)
    retrieved_at_k = retrieved_ids[:k]

    relevant_count = sum(
        1
        for chunk_id in retrieved_at_k
        if chunk_id in relevant_set
    )

    return relevant_count / k


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Collection[str],
    k: int,
) -> float:
    """Calculate Recall@K for a ranked list of retrieved chunk IDs.

    Recall@K = relevant retrieved chunks in top K / total relevant chunks.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant_set = set(relevant_ids)

    if not relevant_set:
        return 0.0

    retrieved_at_k = retrieved_ids[:k]

    relevant_retrieved = {
        chunk_id
        for chunk_id in retrieved_at_k
        if chunk_id in relevant_set
    }

    return len(relevant_retrieved) / len(relevant_set)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Collection[str],
) -> float:
    """Calculate Reciprocal Rank for a ranked list of retrieved chunk IDs.

    Reciprocal Rank = 1 / rank of the first relevant retrieved chunk.

    Returns 0.0 when no relevant chunk is retrieved.
    """

    relevant_set = set(relevant_ids)

    if not relevant_set:
        return 0.0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_set:
            return 1.0 / rank

    return 0.0
