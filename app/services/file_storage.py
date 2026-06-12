from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from app.config import settings

ALLOWED_EXTENSIONS = {"txt", "md", "pdf"}
_UNSAFE_CHARS = re.compile(r"[^\w.-]+", re.UNICODE)


@dataclass
class StoredFile:
    original_filename: str
    stored_filename: str
    storage_path: str
    file_type: str


def get_file_extension(filename: str | None) -> str:
    if not filename:
        return ""
    return Path(filename).suffix.lower().lstrip(".")


def is_allowed_extension(filename: str | None) -> bool:
    return get_file_extension(filename) in ALLOWED_EXTENSIONS


def sanitize_filename(filename: str | None) -> tuple[str, str]:
    raw_name = Path(filename or "").name.strip()
    suffix = Path(raw_name).suffix.lower()
    stem = Path(raw_name).stem if raw_name else ""

    safe_stem = _UNSAFE_CHARS.sub("_", stem).strip("._")
    if not safe_stem:
        safe_stem = "upload"

    safe_suffix = _UNSAFE_CHARS.sub("", suffix)
    return safe_stem, safe_suffix


def build_storage_name(filename: str | None) -> tuple[str, str]:
    safe_stem, safe_suffix = sanitize_filename(filename)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    unique_token = uuid4().hex[:8]
    stored_filename = f"{safe_stem}_{timestamp}_{unique_token}{safe_suffix}"
    file_type = safe_suffix.lstrip(".")
    return stored_filename, file_type


def save_upload_file(upload_file: UploadFile) -> StoredFile:
    original_filename = upload_file.filename or "unnamed"
    stored_filename, file_type = build_storage_name(original_filename)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    destination = settings.uploads_dir / stored_filename

    upload_file.file.seek(0)
    with destination.open("wb") as output:
        while True:
            chunk = upload_file.file.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)

    relative_path = destination.relative_to(settings.base_dir).as_posix()
    return StoredFile(
        original_filename=original_filename,
        stored_filename=stored_filename,
        storage_path=relative_path,
        file_type=file_type,
    )
