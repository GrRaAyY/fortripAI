from __future__ import annotations

from sqlalchemy.orm import Session

from app.models import Chunk, Document
from app.schemas import ChunkingResult


def delete_document_chunks(document_id: int, db: Session) -> int:
    """Delete existing chunk rows for a document before rewriting them."""
    return (
        db.query(Chunk)
        .filter(Chunk.document_id == document_id)
        .delete(synchronize_session=False)
    )


def save_chunks(
    document: Document,
    chunking_result: ChunkingResult,
    db: Session,
) -> int:
    """Replace a document's chunk rows with the latest chunking result."""
    delete_document_chunks(document.id, db)

    for chunk_item in chunking_result.chunks:
        db.add(
            Chunk(
                document_id=document.id,
                chunk_index=chunk_item.chunk_index,
                page_number=chunk_item.page_number,
                paragraph_label=chunk_item.paragraph_label,
                content=chunk_item.text,
                char_count=chunk_item.char_count,
            )
        )

    db.commit()
    return len(chunking_result.chunks)
