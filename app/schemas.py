from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class UploadFileResult(BaseModel):
    filename: str
    success: bool
    document_id: Optional[int] = None
    message: str


class UploadResponse(BaseModel):
    success_count: int
    failed_count: int
    results: list[UploadFileResult]


class ParsedSegment(BaseModel):
    index: int
    page_number: Optional[int] = None
    text: str


class ParsedDocumentResult(BaseModel):
    document_id: int
    filename: str
    file_type: str
    storage_path: str
    full_text: str = ""
    segments: list[ParsedSegment] = Field(default_factory=list)
    success: bool
    error_message: Optional[str] = None


class ChunkItem(BaseModel):
    document_id: int
    filename: str
    file_type: str
    chunk_index: int
    page_number: Optional[int] = None
    paragraph_label: str
    source_segment_indices: list[int] = Field(default_factory=list)
    source_page_numbers: list[int] = Field(default_factory=list)
    text: str
    char_count: int


class ChunkingResult(BaseModel):
    document_id: int
    success: bool
    chunks: list[ChunkItem] = Field(default_factory=list)
    error_message: Optional[str] = None


class DocumentProcessResult(BaseModel):
    document_id: int
    filename: str
    parse_success: bool
    chunk_success: bool
    chunk_count: int = 0
    message: str


class BatchProcessRequest(BaseModel):
    document_ids: list[int] = Field(min_length=1)


class BatchProcessResponse(BaseModel):
    requested_ids: list[int] = Field(default_factory=list)
    missing_ids: list[int] = Field(default_factory=list)
    results: list[DocumentProcessResult] = Field(default_factory=list)


class ChunkEmbeddingRecord(BaseModel):
    row_index: int
    chunk_id: int
    document_id: int
    filename: str
    page_number: Optional[int] = None
    paragraph_label: Optional[str] = None
    content: str


class RetrievalRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=20)


class RetrievedChunk(BaseModel):
    chunk_id: int
    document_id: int
    filename: str
    page_number: Optional[int] = None
    paragraph_label: Optional[str] = None
    content: str
    score: float


class RetrievalResponse(BaseModel):
    question: str
    top_k: int
    results: list[RetrievedChunk] = Field(default_factory=list)
    has_enough_evidence: bool
    message: str


class IndexBuildResponse(BaseModel):
    indexed_chunk_count: int
    message: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=20)


class AnswerCitation(BaseModel):
    id: int
    chunk_id: int
    document_id: int
    document: str
    page: Optional[int] = None
    paragraph: Optional[str] = None
    quote: str
    score: Optional[float] = None


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[AnswerCitation] = Field(default_factory=list)
    enough_evidence: bool
    message: str


class ModelCitationRef(BaseModel):
    id: int


class ModelAnswerPayload(BaseModel):
    answer: str
    citations: list[ModelCitationRef] = Field(default_factory=list)
    enough_evidence: bool
