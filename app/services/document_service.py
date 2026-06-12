from sqlalchemy.orm import Session

from app.models import Document
from app.services.file_storage import StoredFile


def create_document_record(db: Session, stored_file: StoredFile) -> Document:
    """Persist uploaded file metadata into the documents table."""
    document = Document(
        filename=stored_file.original_filename,
        file_type=stored_file.file_type,
        storage_path=stored_file.storage_path,
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


def get_document_by_id(db: Session, document_id: int) -> Document | None:
    """Fetch a single document by id for downstream processing."""
    return db.query(Document).filter(Document.id == document_id).first()


def get_documents_by_ids(db: Session, document_ids: list[int]) -> list[Document]:
    """Fetch multiple documents by ids for batch processing."""
    return db.query(Document).filter(Document.id.in_(document_ids)).all()
