from __future__ import annotations

import numpy as np

from app.schemas import RetrievalResponse, RetrievedChunk
from app.services.embedding_service import embed_query
from app.services.vector_index_service import load_chunk_index

DEFAULT_TOP_K = 8
MIN_EVIDENCE_SCORE = 0.12
MESSAGE_INDEX_NOT_READY = "index not ready"
MESSAGE_INDEX_DIMENSION_MISMATCH = "index dimension mismatch, please rebuild index"
MESSAGE_INSUFFICIENT_EVIDENCE = "insufficient evidence"
MESSAGE_RETRIEVAL_OK = "ok"


def retrieve_chunks(question: str, top_k: int = DEFAULT_TOP_K) -> RetrievalResponse:
    """Retrieve the most relevant chunks from the local vector index."""
    normalized_question = question.strip()
    embeddings, records = load_chunk_index()
    if not normalized_question or embeddings.size == 0 or not records:
        return _build_empty_response(normalized_question, top_k, MESSAGE_INDEX_NOT_READY)

    query_vector = embed_query(normalized_question)
    if embeddings.shape[1] != query_vector.shape[0]:
        return _build_empty_response(
            normalized_question,
            top_k,
            MESSAGE_INDEX_DIMENSION_MISMATCH,
        )

    similarities = embeddings @ query_vector
    candidate_indices = np.argsort(-similarities)[:top_k]

    results: list[RetrievedChunk] = []
    seen_contents: set[str] = set()
    for index in candidate_indices:
        record = records[int(index)]
        if record.content in seen_contents:
            continue

        seen_contents.add(record.content)
        results.append(
            RetrievedChunk(
                chunk_id=record.chunk_id,
                document_id=record.document_id,
                filename=record.filename,
                page_number=record.page_number,
                paragraph_label=record.paragraph_label,
                content=record.content,
                score=float(similarities[int(index)]),
            )
        )

    if not results:
        return _build_empty_response(normalized_question, top_k, MESSAGE_INSUFFICIENT_EVIDENCE)

    if results[0].score < MIN_EVIDENCE_SCORE:
        return RetrievalResponse(
            question=normalized_question,
            top_k=top_k,
            results=results,
            has_enough_evidence=False,
            message=MESSAGE_INSUFFICIENT_EVIDENCE,
        )

    return RetrievalResponse(
        question=normalized_question,
        top_k=top_k,
        results=results,
        has_enough_evidence=True,
        message=MESSAGE_RETRIEVAL_OK,
    )


def _build_empty_response(question: str, top_k: int, message: str) -> RetrievalResponse:
    return RetrievalResponse(
        question=question,
        top_k=top_k,
        results=[],
        has_enough_evidence=False,
        message=message,
    )
