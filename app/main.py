
import logging

from fastapi import FastAPI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

from app.api.routes.ai import router as ai_router
from app.api.routes.documents import router as documents_router
from app.api.routes.embeddings import router as embeddings_router
from app.api.routes.rag import router as rag_router
from app.api.routes.search import router as search_router

app = FastAPI(
    title="Enterprise AI Agent Platform",
    description="An AI-powered enterprise workflow platform",
    version="0.1.0",
)

app.include_router(ai_router)
app.include_router(embeddings_router)
app.include_router(search_router)
app.include_router(documents_router)
app.include_router(rag_router)


@app.get("/health")
def health_check():
    return {"status": "healthy"}
