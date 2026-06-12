from __future__ import annotations

from dataclasses import dataclass

from app.schemas import AnswerCitation, RetrievedChunk


@dataclass(frozen=True)
class EvidenceItem:
    citation_id: int
    chunk: RetrievedChunk


def build_evidence_items(
    chunks: list[RetrievedChunk],
    max_items: int = 6,
) -> list[EvidenceItem]:
    """Assign per-answer citation ids to retrieved chunks."""
    evidence_items: list[EvidenceItem] = []
    for index, chunk in enumerate(chunks[:max_items], start=1):
        evidence_items.append(EvidenceItem(citation_id=index, chunk=chunk))
    return evidence_items


def format_evidence_block(evidence_items: list[EvidenceItem]) -> str:
    """Format retrieved chunks for the constrained answer prompt."""
    blocks: list[str] = []
    for item in evidence_items:
        chunk = item.chunk
        page = chunk.page_number if chunk.page_number is not None else "N/A"
        paragraph = chunk.paragraph_label or "N/A"
        blocks.append(
            "\n".join(
                [
                    f"[{item.citation_id}]",
                    f"File: {chunk.filename}",
                    f"Page: {page}",
                    f"Paragraph: {paragraph}",
                    f"Content: {chunk.content}",
                ]
            )
        )
    return "\n\n".join(blocks)


def build_answer_citations(
    citation_ids: list[int],
    evidence_items: list[EvidenceItem],
) -> list[AnswerCitation]:
    """Map model citation ids back to real chunk metadata."""
    evidence_by_id = {item.citation_id: item.chunk for item in evidence_items}
    citations: list[AnswerCitation] = []
    seen_ids: set[int] = set()

    for citation_id in citation_ids:
        if citation_id in seen_ids or citation_id not in evidence_by_id:
            continue

        chunk = evidence_by_id[citation_id]
        citations.append(
            AnswerCitation(
                id=citation_id,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document=chunk.filename,
                page=chunk.page_number,
                paragraph=chunk.paragraph_label,
                quote=chunk.content,
                score=chunk.score,
            )
        )
        seen_ids.add(citation_id)

    return citations


def extract_valid_citation_ids(
    citation_ids: list[int],
    evidence_items: list[EvidenceItem],
) -> list[int]:
    """Keep citation ids that exist in the current evidence set."""
    valid_ids = {item.citation_id for item in evidence_items}
    seen_ids: set[int] = set()
    filtered_ids: list[int] = []
    for citation_id in citation_ids:
        if citation_id in valid_ids and citation_id not in seen_ids:
            filtered_ids.append(citation_id)
            seen_ids.add(citation_id)
    return filtered_ids
