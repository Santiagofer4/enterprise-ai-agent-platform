
import json
from datetime import datetime

import requests


BASE_URL = "http://127.0.0.1:8000/api/v1/rag/query"

TOP_K = 5
TEMPERATURE = 0.0
MAX_TOKENS = 500

EVALUATION_QUERIES = [
    {
        "category": "relevant",
        "query": "What embedding model does the platform use?",
    },
    {
        "category": "relevant",
        "query": "How does the platform process uploaded PDF and TXT documents?",
    },
    {
        "category": "relevant",
        "query": "How does Chroma store and retrieve document embeddings?",
    },
    {
        "category": "relevant",
        "query": "What is the responsibility of the RAGService?",
    },
    {
        "category": "relevant",
        "query": "How does the AIService interact with the LLM provider?",
    },
    {
        "category": "partially_relevant",
        "query": "How can I improve the semantic search accuracy of the platform?",
    },
    {
        "category": "partially_relevant",
        "query": "How can I add support for new document types?",
    },
    {
        "category": "partially_relevant",
        "query": "How can I deploy the platform to production?",
    },
    {
        "category": "irrelevant",
        "query": "How do I make sourdough bread?",
    },
    {
        "category": "irrelevant",
        "query": "Who won the FIFA World Cup 2022?",
    },
    {
        "category": "irrelevant",
        "query": "What are the best exercises to build muscle?",
    },
]


def evaluate_query(item: dict) -> dict:
    payload = {
        "query": item["query"],
        "top_k": TOP_K,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }

    print("\n" + "=" * 80)
    print(f"Category: {item['category']}")
    print(f"Query: {item['query']}")

    try:
        response = requests.post(
            BASE_URL,
            json=payload,
            timeout=180,
        )

        response.raise_for_status()
        result = response.json()

    except requests.RequestException as exc:
        print(f"Request failed: {exc}")

        return {
            "category": item["category"],
            "query": item["query"],
            "error": str(exc),
        }

    print(f"\nHas context: {result['has_context']}")
    print(f"\nAnswer:\n{result['answer']}")

    print("\nRetrieved sources:")

    for index, source in enumerate(result.get("sources", []), start=1):
        print(f"\nSource {index}")
        print(f"ID: {source['id']}")
        print(f"Distance: {source['distance']}")
        print(f"Text: {source['text']}")

    return {
        "category": item["category"],
        "query": item["query"],
        "answer": result["answer"],
        "has_context": result["has_context"],
        "sources": result.get("sources", []),
    }


def main():
    results = []

    print(f"Running {len(EVALUATION_QUERIES)} RAG evaluation queries...")
    print(f"Endpoint: {BASE_URL}")

    for item in EVALUATION_QUERIES:
        result = evaluate_query(item)
        results.append(result)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"rag_evaluation_{timestamp}.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 80)
    print("Evaluation completed.")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
