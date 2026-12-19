from fastapi import FastAPI

from app.api.routes.ai import router as ai_router

app = FastAPI(
    title="Enterprise AI Agent Platform",
    description="An AI-powered enterprise workflow platform",
    version="0.1.0",
)

app.include_router(ai_router)


@app.get("/health")
def health_check():
    return {"status": "healthy"}
