
import asyncio
import json

from app.api.routes.embeddings import get_embedding_provider
from app.api.routes.search import get_vector_store
from app.embeddings.embedding_service import EmbeddingService
from app.services.search_service import SearchService
from app.evaluation.retrieval_evaluator import evaluate_retrieval_dataset


async def main() -> None:
    # Resolve dependencies manually because this script
    # is not executed by FastAPI.
    embedding_provider = get_embedding_provider()

    embedding_service = EmbeddingService(
        provider=embedding_provider,
    )

    vector_store = get_vector_store()

    search_service = SearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    with open(
        "data/evaluation/retrieval_dataset.json",
        "r",
        encoding="utf-8",
    ) as dataset_file:
        dataset = json.load(dataset_file)

    for k in [1, 2, 3]:
        evaluation = await evaluate_retrieval_dataset(
            search_service=search_service,
            dataset=dataset,
            k=k,
        )

        print(f"\n{'=' * 50}")
        print(f"Evaluation with K={k}")
        print(f"{'=' * 50}")

        print(
            json.dumps(
                evaluation,
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
