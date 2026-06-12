from __future__ import annotations

import json
import re
from typing import Any
from urllib import request

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import settings
from app.models import QALog
from app.schemas import AskResponse, ModelAnswerPayload
from app.services.citation import (
    EvidenceItem,
    build_answer_citations,
    build_evidence_items,
    extract_valid_citation_ids,
    format_evidence_block,
)
from app.services.retrieval_service import retrieve_chunks

DEFAULT_TOP_K = 8
MAX_EVIDENCE_CHUNKS = 6
MESSAGE_OK = "ok"
MESSAGE_INSUFFICIENT_EVIDENCE = "insufficient evidence"
MESSAGE_FALLBACK_EVIDENCE = "fallback from retrieved evidence"
REFUSAL_ANSWER = (
    "当前已上传笔记没有足够依据回答该问题。下面是系统检索到的最接近片段，"
    "但它们不足以直接支持结论。"
)
SYSTEM_PROMPT = """你是一个基于用户个人笔记的问答助手。
你只能根据用户提供的证据片段回答问题。
禁止使用证据之外的事实、常识或推测。
答案中的每个关键判断都必须带引用编号，例如 [1]。
如果证据不足以回答问题，请明确说明：当前已上传笔记没有足够依据回答该问题。
如果不同证据之间存在冲突，请如实说明冲突，并标注对应引用。
你必须只输出合法 JSON，不要输出 Markdown、解释或额外文本。"""


def answer_question(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    db: Session | None = None,
) -> AskResponse:
    """Answer a question using retrieved chunks as the only allowed evidence."""
    normalized_question = question.strip()
    retrieval = retrieve_chunks(normalized_question, top_k)
    evidence_items = build_evidence_items(retrieval.results, MAX_EVIDENCE_CHUNKS)

    if not retrieval.has_enough_evidence:
        response = _build_refusal_response(normalized_question, evidence_items)
        _save_qa_log(db, response)
        return response

    if not settings.openai_api_key:
        response = _build_evidence_fallback_response(normalized_question, evidence_items)
        _save_qa_log(db, response)
        return response

    try:
        raw_content = _call_chat_api(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=_build_user_prompt(normalized_question, evidence_items),
        )
        model_payload = _parse_model_answer(raw_content)
    except Exception:
        response = _build_evidence_fallback_response(normalized_question, evidence_items)
        _save_qa_log(db, response)
        return response

    model_citation_ids = _collect_model_citation_ids(model_payload)
    valid_citation_ids = extract_valid_citation_ids(model_citation_ids, evidence_items)
    if not model_payload.enough_evidence or not valid_citation_ids:
        response = _build_evidence_fallback_response(normalized_question, evidence_items)
        _save_qa_log(db, response)
        return response

    response = AskResponse(
        question=normalized_question,
        answer=model_payload.answer,
        citations=build_answer_citations(valid_citation_ids, evidence_items),
        enough_evidence=True,
        message=MESSAGE_OK,
    )
    _save_qa_log(db, response)
    return response


def _build_user_prompt(question: str, evidence_items: list[EvidenceItem]) -> str:
    evidence_block = format_evidence_block(evidence_items)
    return f"""问题：
{question}

证据片段：
{evidence_block}

请按以下 JSON 格式输出：
{{
  "answer": "回答正文，关键判断后带 [1] 这样的引用编号",
  "citations": [{{"id": 1}}],
  "enough_evidence": true
}}"""


def _call_chat_api(system_prompt: str, user_prompt: str) -> str:
    base_url = settings.openai_base_url.rstrip("/")
    url = f"{base_url}/chat/completions"
    payload: dict[str, Any] = {
        "model": settings.chat_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": settings.chat_temperature,
        "max_tokens": settings.answer_max_tokens,
    }
    encoded_payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    chat_request = request.Request(
        url,
        data=encoded_payload,
        headers={
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    with request.urlopen(chat_request, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))

    message = data["choices"][0]["message"]
    return message.get("content") or message.get("reasoning_content") or ""


def _parse_model_answer(raw_content: str) -> ModelAnswerPayload:
    json_text = _extract_json_text(raw_content)
    payload = json.loads(json_text)
    payload = _normalize_model_payload(payload)
    try:
        return ModelAnswerPayload.model_validate(payload)
    except ValidationError as exc:
        raise ValueError("invalid model answer payload") from exc


def _normalize_model_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("model payload must be a json object")

    raw_citations = payload.get("citations", [])
    normalized_citations: list[dict[str, int]] = []
    if isinstance(raw_citations, list):
        for item in raw_citations:
            if isinstance(item, int):
                normalized_citations.append({"id": item})
            elif isinstance(item, str) and item.isdigit():
                normalized_citations.append({"id": int(item)})
            elif isinstance(item, dict) and "id" in item:
                normalized_citations.append({"id": int(item["id"])})

    payload["citations"] = normalized_citations
    if "enough_evidence" not in payload:
        payload["enough_evidence"] = bool(normalized_citations)
    return payload


def _extract_json_text(raw_content: str) -> str:
    text = raw_content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("model response does not contain json")
    return text[start : end + 1]


def _collect_model_citation_ids(model_payload: ModelAnswerPayload) -> list[int]:
    citation_ids = [citation.id for citation in model_payload.citations]
    answer_citation_ids = [
        int(match)
        for match in re.findall(r"\[(\d+)\]", model_payload.answer)
    ]
    return [*citation_ids, *answer_citation_ids]


def _build_refusal_response(
    question: str,
    evidence_items: list[EvidenceItem],
    message: str = MESSAGE_INSUFFICIENT_EVIDENCE,
) -> AskResponse:
    citation_ids = [item.citation_id for item in evidence_items]
    return AskResponse(
        question=question,
        answer=REFUSAL_ANSWER,
        citations=build_answer_citations(citation_ids, evidence_items),
        enough_evidence=False,
        message=message,
    )


def _build_evidence_fallback_response(
    question: str,
    evidence_items: list[EvidenceItem],
) -> AskResponse:
    if not evidence_items:
        return _build_refusal_response(question, evidence_items)

    top_item = evidence_items[0]
    answer = (
        "根据检索到的笔记片段，最相关的原文证据如下。"
        f"请以该引用为准进行核验[{top_item.citation_id}]。\n\n"
        f"{top_item.chunk.content}"
    )
    return AskResponse(
        question=question,
        answer=answer,
        citations=build_answer_citations([top_item.citation_id], evidence_items),
        enough_evidence=True,
        message=MESSAGE_FALLBACK_EVIDENCE,
    )


def _save_qa_log(db: Session | None, response: AskResponse) -> None:
    if db is None:
        return

    try:
        db.add(
            QALog(
                question=response.question,
                answer=response.answer,
                citations_json=json.dumps(
                    [citation.model_dump() for citation in response.citations],
                    ensure_ascii=False,
                ),
            )
        )
        db.commit()
    except Exception:
        db.rollback()
