import asyncio

from app.documents.chunker import DocumentChunker
from app.embeddings.embedding_service import EmbeddingService
from app.embeddings.providers.huggingface import HuggingFaceEmbeddingProvider
from app.services.document_service import DocumentService
from app.vectorstores.chroma import ChromaVectorStore


async def main() -> None:
    # Initialize embedding components
    embedding_service = EmbeddingService(
        provider=HuggingFaceEmbeddingProvider(),
    )

    # Initialize persistent vector store
    vector_store = ChromaVectorStore(
        persist_directory="./data/chroma",
        collection_name="documents",
    )

    # Initialize document service
    document_service = DocumentService(
        chunker=DocumentChunker(
            chunk_size=200,
            chunk_overlap=40,
        ),
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    # Ingest a sample document
    document_id = "manual-test-doc-001"

    document_text = """
    Artificial intelligence uses machine learning models to
    analyze data and make predictions.

    Vector embeddings represent text as numerical vectors.
    These vectors capture semantic meaning and allow systems
    to compare documents based on their content.

    Semantic search retrieves information according to meaning
    rather than relying only on exact keyword matches.
    """

    stored_ids = await document_service.ingest_document(
        document_id=document_id,
        text=document_text,
    )

    print(f"Ingested chunks: {len(stored_ids)}")

    # Generate an embedding for the search query
    query = "How can text meaning be represented numerically?"

    query_embedding = await embedding_service.embed_query(query)

    # Perform semantic search
    results = await vector_store.similarity_search(
        query_embedding=query_embedding,
        top_k=3,
    )

    print(f"\nQuery: {query}")
    print(f"Results: {len(results)}")

    for result in results:
        print("\n------------------------------")
        print(f"ID: {result.id}")
        print(f"Distance: {result.distance:.4f}")
        print(f"Metadata: {result.metadata}")
        print(f"Text: {result.text}")


if __name__ == "__main__":
    asyncio.run(main())