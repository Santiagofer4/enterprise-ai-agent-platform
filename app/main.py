from fastapi import FastAPI

app = FastAPI(
    title="Enterprise AI Agent Platform",
    description="An AI-powered enterprise workflow platform",
    version="0.1.0",
)


@app.get("/health")
def health_check():
    return {"status": "healthy"}