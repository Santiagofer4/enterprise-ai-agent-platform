
from typing import Dict, Literal, Optional

from pydantic import BaseModel

from app.core.config import (
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_MAX_TOKENS,
)


class LLMRequest(BaseModel):
    system_prompt: Optional[str] = None
    prompt: str
    temperature: float = DEFAULT_LLM_TEMPERATURE
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS
    output_schema: Optional[Dict] = None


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


class TicketClassification(BaseModel):
    category: Literal[
        "technical_issue",
        "billing",
        "account",
        "other",
    ]

    priority: Literal[
        "low",
        "medium",
        "high",
    ]

    summary: str
