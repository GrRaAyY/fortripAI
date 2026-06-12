from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db, init_db
from app.schemas import (
    AskRequest,
    AskResponse,
    BatchProcessRequest,
    BatchProcessResponse,
    DocumentProcessResult,
    IndexBuildResponse,
    RetrievalRequest,
    RetrievalResponse,
    UploadFileResult,
    UploadResponse,
)
from app.services.answerer import answer_question
from app.services.document_pipeline import process_document, process_documents
from app.services.document_service import (
    create_document_record,
    get_document_by_id,
    get_documents_by_ids,
)
from app.services.file_storage import is_allowed_extension, save_upload_file
from app.services.retrieval_service import retrieve_chunks
from app.services.vector_index_service import rebuild_chunk_index


class UTF8JSONResponse(JSONResponse):
    """Make JSON charset explicit for older Windows PowerShell clients."""

    media_type = "application/json; charset=utf-8"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize local resources when the app starts."""
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    lifespan=lifespan,
    default_response_class=UTF8JSONResponse,
)
templates = Jinja2Templates(directory=str(settings.base_dir / "app" / "templates"))


@app.get("/", response_class=HTMLResponse)
async def root(request: Request) -> HTMLResponse:
    """Render a minimal upload page for manual testing."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "app_name": settings.app_name,
        },
    )


@app.get("/health")
async def health() -> dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "ok"}


@app.post("/api/upload", response_model=UploadResponse)
async def upload_files(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> UploadResponse:
    """Upload one or more files and persist document metadata."""
    results: list[UploadFileResult] = []

    for upload in files:
        original_name = upload.filename or "unnamed"

        if not is_allowed_extension(original_name):
            results.append(
                UploadFileResult(
                    filename=original_name,
                    success=False,
                    document_id=None,
                    message="unsupported file type",
                )
            )
            continue

        stored_file = None
        try:
            stored_file = save_upload_file(upload)
            document = create_document_record(db, stored_file)

            results.append(
                UploadFileResult(
                    filename=stored_file.original_filename,
                    success=True,
                    document_id=document.id,
                    message="uploaded",
                )
            )
        except Exception as exc:
            db.rollback()
            if stored_file is not None:
                saved_path = settings.base_dir / stored_file.storage_path
                if saved_path.exists():
                    saved_path.unlink()

            results.append(
                UploadFileResult(
                    filename=original_name,
                    success=False,
                    document_id=None,
                    message=f"upload failed: {exc}",
                )
            )
        finally:
            await upload.close()

    success_count = sum(1 for item in results if item.success)
    failed_count = len(results) - success_count
    return UploadResponse(
        success_count=success_count,
        failed_count=failed_count,
        results=results,
    )


@app.post("/api/process/{document_id}", response_model=DocumentProcessResult)
async def process_uploaded_document(
    document_id: int,
    db: Session = Depends(get_db),
) -> DocumentProcessResult:
    """Trigger parse -> chunk -> chunk persistence for one uploaded document."""
    document = get_document_by_id(db, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")

    return process_document(document, db)


@app.post("/api/process", response_model=BatchProcessResponse)
async def process_uploaded_documents(
    payload: BatchProcessRequest,
    db: Session = Depends(get_db),
) -> BatchProcessResponse:
    """Trigger parse -> chunk -> chunk persistence for multiple uploaded documents."""
    requested_ids = list(dict.fromkeys(payload.document_ids))
    documents = get_documents_by_ids(db, requested_ids)
    documents_by_id = {document.id: document for document in documents}

    ordered_documents = [
        documents_by_id[document_id]
        for document_id in requested_ids
        if document_id in documents_by_id
    ]
    missing_ids = [
        document_id for document_id in requested_ids if document_id not in documents_by_id
    ]

    return BatchProcessResponse(
        requested_ids=requested_ids,
        missing_ids=missing_ids,
        results=process_documents(ordered_documents, db),
    )


@app.post("/api/index/rebuild", response_model=IndexBuildResponse)
async def rebuild_retrieval_index(
    db: Session = Depends(get_db),
) -> IndexBuildResponse:
    """Rebuild the local chunk embedding index."""
    indexed_chunk_count = rebuild_chunk_index(db)
    return IndexBuildResponse(
        indexed_chunk_count=indexed_chunk_count,
        message="index rebuilt",
    )


@app.post("/api/retrieve", response_model=RetrievalResponse)
async def retrieve_relevant_chunks(
    payload: RetrievalRequest,
) -> RetrievalResponse:
    """Retrieve the most relevant chunks for a question."""
    return retrieve_chunks(payload.question, payload.top_k)


@app.post("/api/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest, db: Session = Depends(get_db)) -> AskResponse:
    """Answer a question with retrieved note chunks and source citations."""
    return answer_question(payload.question, payload.top_k, db)
