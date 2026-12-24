"""Bounded text extraction and idempotent Amharic lexicon import for PDFs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from typing import Any

from pypdf import PdfReader

from .normalization import Normalizer
from .storage import CandidateStore


MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 500
MIN_TOKEN_LENGTH = 2
MAX_TOKEN_LENGTH = 40


class PDFImportError(ValueError):
    """A user-correctable PDF import problem with a safe display message."""


@dataclass(frozen=True)
class PDFImportResult:
    filename: str
    checksum: str
    page_count: int
    pages_with_text: int
    pages_failed: int
    token_occurrences: int
    unique_words: int
    duplicate_occurrences: int
    newly_added_words: int
    already_imported: bool


def import_pdf_bytes(
    filename: str,
    data: bytes,
    store: CandidateStore,
    normalizer: Normalizer,
) -> PDFImportResult:
    """Extract selectable PDF text, keep Ethiopic word evidence, and ingest once."""
    if not data:
        raise PDFImportError("Choose a PDF file before importing.")
    if len(data) > MAX_PDF_BYTES:
        raise PDFImportError("PDF is larger than the 25 MB upload limit.")
    if b"%PDF-" not in data[:1024]:
        raise PDFImportError("The uploaded file does not have a valid PDF header.")

    try:
        reader = PdfReader(BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise PDFImportError("Password-protected PDFs are not supported. Upload an unlocked PDF.")
        page_count = len(reader.pages)
    except PDFImportError:
        raise
    except Exception:
        raise PDFImportError("The PDF could not be opened. It may be damaged or unsupported.") from None

    if page_count < 1:
        raise PDFImportError("The PDF contains no pages.")
    if page_count > MAX_PDF_PAGES:
        raise PDFImportError(f"The PDF has {page_count:,} pages; the limit is {MAX_PDF_PAGES:,}.")

    page_texts: list[str] = []
    pages_with_text = 0
    pages_failed = 0
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            pages_failed += 1
            continue
        if page_text.strip():
            pages_with_text += 1
            page_texts.append(page_text)

    if not page_texts:
        raise PDFImportError(
            "No selectable text was found. Scanned or image-only PDFs need OCR and cannot be imported here yet."
        )

    extracted = "\n".join(page_texts)
    cleaned = normalizer.clean_text(
        extracted, ethiopic_only=True, preserve_punctuation=True, preserve_newlines=True
    )
    tokens = normalizer.tokenize(cleaned)
    token_counts: dict[str, tuple[str, int]] = {}
    for token in tokens:
        if MIN_TOKEN_LENGTH <= len(token) <= MAX_TOKEN_LENGTH:
            current = token_counts.get(token)
            token_counts[token] = (token, (current[1] if current else 0) + 1)
    if not token_counts:
        raise PDFImportError("The PDF had selectable text, but no Amharic/Ethiopic words of 2–40 letters were found.")

    checksum = hashlib.sha256(data).hexdigest()
    source_uri = f"pdf-upload://{checksum}"
    existing_keys = store.lexicon_keys()
    safe_filename = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1][:255] or "uploaded.pdf"
    metadata: dict[str, Any] = {
        "provider": "pdf_upload",
        "filename": safe_filename,
        "sha256": checksum,
        "page_count": page_count,
        "pages_with_text": pages_with_text,
        "pages_failed": pages_failed,
        "source_kind": "uploaded_pdf",
    }
    inserted = store.ingest_document(
        source_uri=source_uri,
        sha256=checksum,
        media_type="application/pdf",
        metadata=metadata,
        token_counts=token_counts,
        cleaned_text=cleaned,
        token_count=sum(frequency for _surface, frequency in token_counts.values()),
        normalization_profile=normalizer.profile_id,
    )
    occurrences = sum(frequency for _surface, frequency in token_counts.values())
    unique_words = len(token_counts)
    return PDFImportResult(
        filename=safe_filename,
        checksum=checksum,
        page_count=page_count,
        pages_with_text=pages_with_text,
        pages_failed=pages_failed,
        token_occurrences=occurrences,
        unique_words=unique_words,
        duplicate_occurrences=max(0, occurrences - unique_words),
        newly_added_words=(sum(1 for word in token_counts if word not in existing_keys) if inserted else 0),
        already_imported=not inserted,
    )
