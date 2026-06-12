from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy.orm import Session

from app.models import Document
from app.schemas import DocumentProcessResult
from app.services.chunker import chunk_document
from app.services.chunk_persistence_service import save_chunks
from app.services.file_parser import parse_document

ERROR_DOCUMENT_PROCESSING_FAILED = "document processing failed"
ERROR_CHUNK_PERSISTENCE_FAILED = "chunk persistence failed"
SUCCESS_DOCUMENT_PROCESSED = "processed"


def process_document(document: Document, db: Session) -> DocumentProcessResult:
    """Run parse -> chunk -> replace chunk rows for a single document."""
    parse_success = False
    chunk_success = False

    try:
        parsed_result = parse_document(document)
        parse_success = parsed_result.success
        if not parse_success:
            return _build_process_result(
                document=document,
                parse_success=False,
                chunk_success=False,
                chunk_count=0,
                message=parsed_result.error_message or ERROR_DOCUMENT_PROCESSING_FAILED,
            )

        chunking_result = chunk_document(parsed_result)
        chunk_success = chunking_result.success
        if not chunk_success:
            return _build_process_result(
                document=document,
                parse_success=True,
                chunk_success=False,
                chunk_count=0,
                message=chunking_result.error_message or ERROR_DOCUMENT_PROCESSING_FAILED,
            )

        chunk_count = save_chunks(document, chunking_result, db)
        return _build_process_result(
            document=document,
            parse_success=True,
            chunk_success=True,
            chunk_count=chunk_count,
            message=SUCCESS_DOCUMENT_PROCESSED,
        )
    except Exception:
        db.rollback()
        return _build_process_result(
            document=document,
            parse_success=parse_success,
            chunk_success=False if parse_success else chunk_success,
            chunk_count=0,
            message=(
                ERROR_CHUNK_PERSISTENCE_FAILED if parse_success else ERROR_DOCUMENT_PROCESSING_FAILED
            ),
        )


def process_documents(
    documents: Iterable[Document],
    db: Session,
) -> list[DocumentProcessResult]:
    """Process documents sequentially without aborting the batch on failure."""
    results: list[DocumentProcessResult] = []
    for document in documents:
        try:
            results.append(process_document(document, db))
        except Exception:
            db.rollback()
            results.append(
                _build_process_result(
                    document=document,
                    parse_success=False,
                    chunk_success=False,
                    chunk_count=0,
                    message=ERROR_DOCUMENT_PROCESSING_FAILED,
                )
            )
    return results


def _build_process_result(
    document: Document,
    parse_success: bool,
    chunk_success: bool,
    chunk_count: int,
    message: str,
) -> DocumentProcessResult:
    return DocumentProcessResult(
        document_id=document.id,
        filename=document.filename,
        parse_success=parse_success,
        chunk_success=chunk_success,
        chunk_count=chunk_count,
        message=message,
    )
