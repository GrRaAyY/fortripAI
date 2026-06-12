from sqlalchemy import select
from app.db import SessionLocal
from app.models import Document
from app.services.file_parser import parse_document

db = SessionLocal()
docs = db.execute(select(Document)).scalars().all()
print([(d.id, d.filename, d.file_type, d.storage_path) for d in docs])

db = SessionLocal()
docs = db.execute(select(Document)).scalars().all()
txt_doc = next(d for d in docs if d.filename == "test1.txt")
md_doc = next(d for d in docs if d.filename == "test2.md")
pdf_doc = next(d for d in docs if d.filename == "test3.pdf")

txt_result = parse_document(txt_doc)
print(txt_result.model_dump())
md_result = parse_document(md_doc)
print(md_result.model_dump())
pdf_result = parse_document(pdf_doc)
print(pdf_result.model_dump())


missing_doc = Document(
    id=9991,
    filename="missing.txt",
    file_type="txt",
    storage_path="data/uploads/not_exists.txt",
)

missing_result = parse_document(missing_doc)
print(missing_result.model_dump())

unsupported_doc = Document(
    id=9992,
    filename="notes.docx",
    file_type="docx",
    storage_path="data/uploads/notes.docx",
)

unsupported_result = parse_document(unsupported_doc)
print(unsupported_result.model_dump())
