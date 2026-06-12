from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import re

from app.schemas import ChunkItem, ChunkingResult, ParsedDocumentResult, ParsedSegment

ERROR_PARSED_DOCUMENT_INVALID = "parsed document is invalid"
ERROR_CHUNKING_FAILED = "chunking failed"
PDF_PAGE_SPLIT_THRESHOLD = 800
TEXT_MIN_CHUNK_CHARS = 250
TEXT_MAX_CHUNK_CHARS = 700
TEXT_OVERLAP_CHARS = 100
DEFAULT_MIN_CHUNK_CHARS = 300
DEFAULT_MAX_CHUNK_CHARS = 800
DEFAULT_OVERLAP_CHARS = 120
SENTENCE_END_PATTERN = re.compile(r".+?(?:[。？！；]|$)", re.S)


@dataclass
class PreparedParagraph:
    text: str
    page_number: int | None
    source_segment_index: int


def prepare_source_paragraphs(
    parsed_document: ParsedDocumentResult,
) -> list[PreparedParagraph]:
    """Convert parsed document segments into a normalized paragraph stream."""
    return _prepare_source_paragraphs(parsed_document)


def chunk_document(parsed_document: ParsedDocumentResult) -> ChunkingResult:
    """Build basic chunks from a parsed document with lightweight overlap."""
    if not parsed_document.success:
        return _build_failed_chunking_result(
            parsed_document,
            parsed_document.error_message or ERROR_PARSED_DOCUMENT_INVALID,
        )

    try:
        min_chunk_chars, max_chunk_chars, overlap_chars = _get_chunk_limits(
            parsed_document.file_type
        )
        paragraphs = _prepare_source_paragraphs(parsed_document)
        chunks = _merge_paragraphs_to_chunks(
            parsed_document,
            paragraphs,
            min_chunk_chars=min_chunk_chars,
            max_chunk_chars=max_chunk_chars,
        )
        chunks = _apply_chunk_overlap(chunks, overlap_chars=overlap_chars)
        return ChunkingResult(
            document_id=parsed_document.document_id,
            success=True,
            chunks=chunks,
            error_message=None,
        )
    except Exception:
        return _build_failed_chunking_result(parsed_document, ERROR_CHUNKING_FAILED)


def chunk_documents(
    parsed_documents: Iterable[ParsedDocumentResult],
) -> list[ChunkingResult]:
    """Chunk multiple parsed documents through the same public entrypoint."""
    results: list[ChunkingResult] = []
    for parsed_document in parsed_documents:
        try:
            results.append(chunk_document(parsed_document))
        except Exception:
            results.append(_build_failed_chunking_result(parsed_document, ERROR_CHUNKING_FAILED))
    return results


def _prepare_source_paragraphs(
    parsed_document: ParsedDocumentResult,
) -> list[PreparedParagraph]:
    if not parsed_document.success:
        return []

    file_type = parsed_document.file_type.lower().strip()
    if file_type == "pdf":
        return _prepare_pdf_paragraphs(parsed_document.segments)
    return _prepare_text_paragraphs(parsed_document.segments)


def _merge_paragraphs_to_chunks(
    parsed_document: ParsedDocumentResult,
    paragraphs: list[PreparedParagraph],
    min_chunk_chars: int,
    max_chunk_chars: int,
) -> list[ChunkItem]:
    chunks: list[ChunkItem] = []
    buffer: list[PreparedParagraph] = []

    for paragraph in paragraphs:
        paragraphs_to_merge = [paragraph]
        if _is_overlong_paragraph(paragraph, max_chunk_chars):
            split_paragraphs = _split_overlong_paragraph(paragraph, max_chunk_chars)
            if len(split_paragraphs) > 1 or split_paragraphs[0].text != paragraph.text:
                paragraphs_to_merge = split_paragraphs

        for current_paragraph in paragraphs_to_merge:
            if _is_overlong_paragraph(current_paragraph, max_chunk_chars):
                if buffer:
                    chunks.append(_build_chunk_item(parsed_document, len(chunks) + 1, buffer))
                    buffer = []
                chunks.append(
                    _build_chunk_item(
                        parsed_document,
                        len(chunks) + 1,
                        [current_paragraph],
                    )
                )
                continue

            if not buffer:
                buffer = [current_paragraph]
                continue

            projected_buffer = [*buffer, current_paragraph]
            projected_length = len(_join_paragraph_texts(projected_buffer))
            current_length = len(_join_paragraph_texts(buffer))

            if projected_length <= max_chunk_chars:
                buffer = projected_buffer
                continue

            if current_length < min_chunk_chars:
                buffer = projected_buffer
                chunks.append(_build_chunk_item(parsed_document, len(chunks) + 1, buffer))
                buffer = []
                continue

            chunks.append(_build_chunk_item(parsed_document, len(chunks) + 1, buffer))
            buffer = [current_paragraph]

    if buffer:
        chunks.append(_build_chunk_item(parsed_document, len(chunks) + 1, buffer))

    return chunks


def _prepare_text_paragraphs(segments: list[ParsedSegment]) -> list[PreparedParagraph]:
    paragraphs: list[PreparedParagraph] = []
    for segment in segments:
        normalized_text = _normalize_text(segment.text)
        if not normalized_text:
            continue

        paragraphs.append(
            PreparedParagraph(
                text=normalized_text,
                page_number=None,
                source_segment_index=segment.index,
            )
        )
    return paragraphs


def _prepare_pdf_paragraphs(segments: list[ParsedSegment]) -> list[PreparedParagraph]:
    paragraphs: list[PreparedParagraph] = []
    for segment in segments:
        normalized_text = _normalize_text(segment.text)
        if not normalized_text:
            continue

        page_paragraphs = [normalized_text]
        if len(normalized_text) > PDF_PAGE_SPLIT_THRESHOLD:
            split_parts = _split_by_blank_lines(normalized_text)
            if split_parts:
                page_paragraphs = split_parts

        for paragraph_text in page_paragraphs:
            paragraphs.append(
                PreparedParagraph(
                    text=paragraph_text,
                    page_number=segment.page_number,
                    source_segment_index=segment.index,
                )
            )
    return paragraphs


def _split_by_blank_lines(text: str) -> list[str]:
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return []

    raw_parts = [part.strip() for part in re.split(r"\n\s*\n+", normalized_text)]
    non_empty_parts = [part for part in raw_parts if part]
    if non_empty_parts:
        return non_empty_parts
    return [normalized_text]


def _normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _split_by_sentence_punctuation(text: str) -> list[str]:
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return []

    sentences = [sentence.strip() for sentence in SENTENCE_END_PATTERN.findall(normalized_text)]
    return [sentence for sentence in sentences if sentence]


def _split_overlong_paragraph(
    paragraph: PreparedParagraph,
    max_chunk_chars: int,
) -> list[PreparedParagraph]:
    if not _is_overlong_paragraph(paragraph, max_chunk_chars):
        return [paragraph]

    sentences = _split_by_sentence_punctuation(paragraph.text)
    if len(sentences) <= 1:
        return [paragraph]

    split_paragraphs: list[PreparedParagraph] = []
    current_sentences: list[str] = []

    for sentence in sentences:
        projected_text = "".join([*current_sentences, sentence])
        if not current_sentences or len(projected_text) <= max_chunk_chars:
            current_sentences.append(sentence)
            continue

        split_paragraphs.append(
            PreparedParagraph(
                text="".join(current_sentences),
                page_number=paragraph.page_number,
                source_segment_index=paragraph.source_segment_index,
            )
        )
        current_sentences = [sentence]

    if current_sentences:
        split_paragraphs.append(
            PreparedParagraph(
                text="".join(current_sentences),
                page_number=paragraph.page_number,
                source_segment_index=paragraph.source_segment_index,
            )
        )

    return split_paragraphs or [paragraph]


def _apply_chunk_overlap(chunks: list[ChunkItem], overlap_chars: int) -> list[ChunkItem]:
    if len(chunks) <= 1:
        return chunks

    overlapped_chunks: list[ChunkItem] = []
    for index, chunk in enumerate(chunks):
        if index == 0:
            overlapped_chunks.append(_clone_chunk(chunk))
            continue

        overlap_text = _get_overlap_text(chunks[index - 1].text, overlap_chars)
        merged_text = f"{overlap_text}\n\n{chunk.text}" if overlap_text else chunk.text
        overlapped_chunks.append(_clone_chunk(chunk, text=merged_text))

    return overlapped_chunks


def _get_overlap_text(previous_text: str, overlap_chars: int) -> str:
    normalized_text = previous_text.strip()
    if not normalized_text or overlap_chars <= 0:
        return ""
    return normalized_text[-overlap_chars:]


def _build_chunk_item(
    parsed_document: ParsedDocumentResult,
    chunk_index: int,
    paragraphs: list[PreparedParagraph],
) -> ChunkItem:
    chunk_text = _join_paragraph_texts(paragraphs)
    source_segment_indices = _collect_source_segment_indices(paragraphs)
    source_page_numbers = _collect_source_page_numbers(paragraphs)
    return ChunkItem(
        document_id=parsed_document.document_id,
        filename=parsed_document.filename,
        file_type=parsed_document.file_type.lower().strip(),
        chunk_index=chunk_index,
        page_number=_estimate_chunk_page_number(paragraphs),
        paragraph_label=_build_paragraph_label(source_segment_indices, chunk_index),
        source_segment_indices=source_segment_indices,
        source_page_numbers=source_page_numbers,
        text=chunk_text,
        char_count=len(chunk_text),
    )


def _clone_chunk(chunk: ChunkItem, text: str | None = None) -> ChunkItem:
    next_text = chunk.text if text is None else text
    return ChunkItem(
        document_id=chunk.document_id,
        filename=chunk.filename,
        file_type=chunk.file_type,
        chunk_index=chunk.chunk_index,
        page_number=chunk.page_number,
        paragraph_label=chunk.paragraph_label,
        source_segment_indices=list(chunk.source_segment_indices),
        source_page_numbers=list(chunk.source_page_numbers),
        text=next_text,
        char_count=len(next_text),
    )


def _join_paragraph_texts(paragraphs: list[PreparedParagraph]) -> str:
    return "\n\n".join(paragraph.text for paragraph in paragraphs if paragraph.text)


def _estimate_chunk_page_number(paragraphs: list[PreparedParagraph]) -> int | None:
    page_numbers = _collect_source_page_numbers(paragraphs)
    if not page_numbers:
        return None
    if len(set(page_numbers)) == 1:
        return page_numbers[0]
    return page_numbers[0]


def _is_overlong_paragraph(paragraph: PreparedParagraph, max_chunk_chars: int) -> bool:
    return len(paragraph.text) > max_chunk_chars


def _get_chunk_limits(file_type: str) -> tuple[int, int, int]:
    normalized_file_type = file_type.lower().strip()
    if normalized_file_type in {"txt", "md"}:
        return TEXT_MIN_CHUNK_CHARS, TEXT_MAX_CHUNK_CHARS, TEXT_OVERLAP_CHARS
    return DEFAULT_MIN_CHUNK_CHARS, DEFAULT_MAX_CHUNK_CHARS, DEFAULT_OVERLAP_CHARS


def _collect_source_segment_indices(paragraphs: list[PreparedParagraph]) -> list[int]:
    source_segment_indices: list[int] = []
    seen_indices: set[int] = set()
    for paragraph in paragraphs:
        if paragraph.source_segment_index in seen_indices:
            continue
        seen_indices.add(paragraph.source_segment_index)
        source_segment_indices.append(paragraph.source_segment_index)
    return source_segment_indices


def _collect_source_page_numbers(paragraphs: list[PreparedParagraph]) -> list[int]:
    source_page_numbers: list[int] = []
    seen_pages: set[int] = set()
    for paragraph in paragraphs:
        if paragraph.page_number is None or paragraph.page_number in seen_pages:
            continue
        seen_pages.add(paragraph.page_number)
        source_page_numbers.append(paragraph.page_number)
    return source_page_numbers


def _build_paragraph_label(source_segment_indices: list[int], chunk_index: int) -> str:
    if not source_segment_indices:
        return f"P{chunk_index:02d}"

    start_index = source_segment_indices[0]
    end_index = source_segment_indices[-1]
    if start_index == end_index:
        return f"P{start_index:02d}"
    return f"P{start_index:02d}-P{end_index:02d}"


def _build_failed_chunking_result(
    parsed_document: ParsedDocumentResult,
    error_message: str,
) -> ChunkingResult:
    return ChunkingResult(
        document_id=parsed_document.document_id,
        success=False,
        chunks=[],
        error_message=error_message,
    )
