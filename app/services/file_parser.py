from __future__ import annotations

from collections.abc import Iterable
import re

from pypdf import PdfReader

from app.config import settings
from app.models import Document
from app.schemas import ParsedDocumentResult, ParsedSegment

ERROR_FILE_NOT_FOUND = "file not found"
ERROR_TEXT_DECODE_FAILED = "text decode failed"
ERROR_MARKDOWN_DECODE_FAILED = "markdown decode failed"
ERROR_PDF_READ_FAILED = "pdf read failed"
ERROR_PDF_TEXT_EXTRACTION_FAILED = "pdf text extraction failed, possibly scanned PDF"
ERROR_UNSUPPORTED_FILE_TYPE = "unsupported file type"
ERROR_PARSE_FAILED = "parse failed unexpectedly"


def parse_txt_document(document: Document) -> ParsedDocumentResult:
    """Parse a txt document into normalized text segments."""
    return _parse_text_document(document, decode_error_message=ERROR_TEXT_DECODE_FAILED)


def parse_markdown_document(document: Document) -> ParsedDocumentResult:
    """Parse a markdown document while preserving original markdown text."""
    return _parse_text_document(
        document,
        decode_error_message=ERROR_MARKDOWN_DECODE_FAILED,
    )


def parse_pdf_document(document: Document) -> ParsedDocumentResult:
    """Parse a PDF document and keep page-level provenance."""
    file_path = _resolve_document_path(document)
    if not file_path.exists():
        return _build_failed_result(document, ERROR_FILE_NOT_FOUND)

    try:
        reader = PdfReader(str(file_path))
    except Exception:
        return _build_failed_result(document, ERROR_PDF_READ_FAILED)

    segments: list[ParsedSegment] = []
    full_text_parts: list[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""

        normalized_text = _normalize_text(page_text)
        if not normalized_text:
            continue

        segments.append(
            ParsedSegment(
                index=len(segments) + 1,
                page_number=page_number,
                text=normalized_text,
            )
        )
        full_text_parts.append(normalized_text)

    if not segments:
        return _build_failed_result(
            document,
            ERROR_PDF_TEXT_EXTRACTION_FAILED,
        )

    return _build_success_result(
        document=document,
        full_text="\n\n".join(full_text_parts),
        segments=segments,
    )


def parse_document(document: Document) -> ParsedDocumentResult:
    """Dispatch parsing based on document file type."""
    file_type = _normalize_file_type(document.file_type)
    if file_type == "txt":
        return parse_txt_document(document)
    if file_type == "md":
        return parse_markdown_document(document)
    if file_type == "pdf":
        return parse_pdf_document(document)
    return _build_failed_result(document, ERROR_UNSUPPORTED_FILE_TYPE)


def parse_documents(documents: Iterable[Document]) -> list[ParsedDocumentResult]:
    """Parse multiple documents without aborting on single-file failures."""
    results: list[ParsedDocumentResult] = []
    for document in documents:
        try:
            results.append(parse_document(document))
        except Exception:
            results.append(_build_failed_result(document, ERROR_PARSE_FAILED))
    return results


def _parse_text_document(
    document: Document,
    decode_error_message: str,
) -> ParsedDocumentResult:
    file_path = _resolve_document_path(document)
    if not file_path.exists():
        return _build_failed_result(document, ERROR_FILE_NOT_FOUND)

    try:
        raw_bytes = file_path.read_bytes()
    except OSError:
        return _build_failed_result(document, decode_error_message)

    decoded_text = _decode_text_bytes(raw_bytes)
    if decoded_text is None:
        return _build_failed_result(document, decode_error_message)

    full_text = _normalize_text(decoded_text)
    segments = _build_text_segments(full_text)
    return _build_success_result(
        document=document,
        full_text=full_text,
        segments=segments,
    )


def _decode_text_bytes(raw_bytes: bytes) -> str | None:
    for encoding in ("utf-8", "gbk"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return None


def _normalize_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return normalized


def _build_text_segments(text: str) -> list[ParsedSegment]:
    if not text:
        return []

    raw_segments = [segment.strip() for segment in re.split(r"\n\s*\n+", text)]
    non_empty_segments = [segment for segment in raw_segments if segment]
    if not non_empty_segments:
        non_empty_segments = [text]

    return [
        ParsedSegment(index=index, page_number=None, text=segment)
        for index, segment in enumerate(non_empty_segments, start=1)
    ]


def _resolve_document_path(document: Document):
    return settings.base_dir / document.storage_path


def _normalize_file_type(file_type: str) -> str:
    return file_type.lower().strip()


def _build_success_result(
    document: Document,
    full_text: str,
    segments: list[ParsedSegment],
) -> ParsedDocumentResult:
    return ParsedDocumentResult(
        document_id=document.id,
        filename=document.filename,
        file_type=_normalize_file_type(document.file_type),
        storage_path=document.storage_path,
        full_text=full_text,
        segments=segments,
        success=True,
        error_message=None,
    )


def _build_failed_result(document: Document, error_message: str) -> ParsedDocumentResult:
    return ParsedDocumentResult(
        document_id=document.id,
        filename=document.filename,
        file_type=_normalize_file_type(document.file_type),
        storage_path=document.storage_path,
        full_text="",
        segments=[],
        success=False,
        error_message=error_message,
    )
