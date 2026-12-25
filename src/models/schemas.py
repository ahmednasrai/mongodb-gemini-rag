from typing import Literal
from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    source: str
    page: int
    text: str
    score: float


class DocumentSummary(BaseModel):
    source: str
    chunks: int
    pages_count: int


class UploadResponse(BaseModel):
    status: Literal["indexed", "skipped"]
    source: str
    pages: int = 0
    chunks_added: int = 0
    message: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, description="User question to answer from indexed docs")
    session_id: str = Field(default="api_default", description="Conversation session identifier")


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)


class DocumentsResponse(BaseModel):
    documents: list[DocumentSummary]


class DeleteDocumentResponse(BaseModel):
    status: Literal["deleted"]
    source: str
    chunks_deleted: int
