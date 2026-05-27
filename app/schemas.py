from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SourceItem(BaseModel):
    title: str
    source: str
    score: float
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    question: str
    sources: list[SourceItem]
    mode: str
