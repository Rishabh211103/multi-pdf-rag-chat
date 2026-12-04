from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int
    size_bytes: int
    uploaded_at: datetime


class UploadResult(BaseModel):
    filename: str
    status: Literal["indexed", "duplicate", "failed"]
    document: DocumentInfo | None = None
    error: str | None = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatTurn] = Field(default_factory=list)
    doc_ids: list[str] | None = Field(
        default=None, description="Restrict retrieval to these documents. Omit to search all."
    )


class Source(BaseModel):
    index: int
    doc_id: str
    filename: str
    page: int
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    standalone_question: str


# ---------------- Test-case generator agent ----------------


class TestGenRequest(BaseModel):
    doc_ids: list[str] = Field(min_length=1, max_length=20, description="Requirement documents to read.")
    focus: str | None = Field(
        default=None, max_length=500, description="Optional feature or section to generate tests for."
    )


class ReviewRequest(BaseModel):
    approve: list[str] = Field(default_factory=list, description="Test case IDs to approve.")
    reject: list[str] = Field(default_factory=list, description="Test case IDs to reject.")
    feedback: str | None = Field(
        default=None, max_length=2000, description="With rejections, the agent rewrites those tests using this."
    )


class RequirementOut(BaseModel):
    id: str
    text: str
    filename: str
    page: int


class TestCaseOut(BaseModel):
    id: str
    requirement_id: str
    title: str
    type: Literal["positive", "negative", "edge"]
    priority: Literal["high", "medium", "low"]
    preconditions: list[str]
    steps: list[str]
    expected_result: str
    status: Literal["pending", "approved"]


class TestRun(BaseModel):
    run_id: str
    status: Literal["drafting", "awaiting_review", "approved", "failed"]
    requirements: list[RequirementOut]
    test_cases: list[TestCaseOut]
    issues: list[str]
    revisions: int
