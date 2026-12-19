from pydantic import BaseModel


class LLMUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class LLMResponse(BaseModel):
    content: str
    model: str
    provider: str
    usage: LLMUsage
    latency_ms: float