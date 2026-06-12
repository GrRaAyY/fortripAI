from __future__ import annotations

import json

import numpy as np
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Chunk, Document
from app.schemas import ChunkEmbeddingRecord
from app.services.embedding_service import embed_texts

EMBEDDINGS_FILE_NAME = "chunk_embeddings.npy"
INDEX_FILE_NAME = "chunk_index.json"
EMPTY_EMBEDDINGS = np.zeros((0, 0), dtype=np.float32)


def rebuild_chunk_index(db: Session) -> int:
    """Rebuild the local chunk vector index from the database."""
    records = _load_chunk_records(db)
    texts = [record.content for record in records]
    embeddings = embed_texts(texts) if texts else EMPTY_EMBEDDINGS

    settings.vectors_dir.mkdir(parents=True, exist_ok=True)
    np.save(_get_embeddings_file_path(), embeddings)
    _write_index_records(records)
    return len(records)


def load_chunk_index() -> tuple[np.ndarray, list[ChunkEmbeddingRecord]]:
    """Load local embeddings and chunk metadata from disk."""
    embeddings_path = _get_embeddings_file_path()
    index_path = _get_index_file_path()

    if not embeddings_path.exists() or not index_path.exists():
        return EMPTY_EMBEDDINGS, []

    embeddings = np.load(embeddings_path)
    with index_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    records = [ChunkEmbeddingRecord.model_validate(item) for item in payload]
    return embeddings.astype(np.float32), records


def _load_chunk_records(db: Session) -> list[ChunkEmbeddingRecord]:
    rows = (
        db.query(Chunk, Document.filename)
        .join(Document, Chunk.document_id == Document.id)
        .order_by(Chunk.document_id.asc(), Chunk.chunk_index.asc())
        .all()
    )

    records: list[ChunkEmbeddingRecord] = []
    for row_index, (chunk, filename) in enumerate(rows):
        records.append(
            ChunkEmbeddingRecord(
                row_index=row_index,
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                page_number=chunk.page_number,
                paragraph_label=chunk.paragraph_label,
                content=chunk.content,
            )
        )

    return records


def _write_index_records(records: list[ChunkEmbeddingRecord]) -> None:
    payload = [record.model_dump() for record in records]
    with _get_index_file_path().open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def _get_embeddings_file_path():
    return settings.vectors_dir / EMBEDDINGS_FILE_NAME


def _get_index_file_path():
    return settings.vectors_dir / INDEX_FILE_NAME
