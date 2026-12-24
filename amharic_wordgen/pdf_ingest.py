"""Bounded text extraction and idempotent Amharic lexicon import for PDFs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import shutil
import subprocess
import time
from typing import Any

import pypdfium2
from pypdf import PdfReader

from .normalization import Normalizer
from .storage import CandidateStore


MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 1_000
MIN_TOKEN_LENGTH = 1
MAX_TOKEN_LENGTH = 40
MAX_OCR_SECONDS = 1_500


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
    ocr_pages: int = 0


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

    safe_filename = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1][:255] or "uploaded.pdf"
    checksum = hashlib.sha256(data).hexdigest()
    source_uri = f"pdf-upload://{checksum}"
    if store.document_exists(source_uri, checksum):
        return PDFImportResult(
            filename=safe_filename, checksum=checksum, page_count=page_count,
            pages_with_text=0, pages_failed=0, token_occurrences=0, unique_words=0,
            duplicate_occurrences=0, newly_added_words=0, already_imported=True,
        )

    page_texts: list[str] = []
    pages_failed = 0
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            pages_failed += 1
            page_text = ""
        page_texts.append(page_text)

    extracted = "\n".join(page_texts)
    ocr_pages = 0
    if not any(MIN_TOKEN_LENGTH <= len(token) <= MAX_TOKEN_LENGTH for token in normalizer.tokenize(extracted)):
        page_texts, ocr_pages, ocr_failures = _extract_with_amharic_ocr(data, page_count)
        pages_failed = ocr_failures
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
        if ocr_pages:
            raise PDFImportError(
                "Amharic OCR ran, but no Ethiopic words were recognized. This PDF may be too faint, rotated, or low-resolution."
            )
        raise PDFImportError("The PDF had no Amharic/Ethiopic words of 1–40 letters after text extraction.")

    pages_with_text = sum(bool(text.strip()) for text in page_texts)
    existing_keys = store.lexicon_keys()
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
        ocr_pages=ocr_pages,
    )


def _extract_with_amharic_ocr(data: bytes, page_count: int) -> tuple[list[str], int, int]:
    """OCR a text layer that does not map to Unicode Ethiopic characters."""
    tesseract = shutil.which("tesseract")
    if not tesseract:
        raise PDFImportError(
            "This PDF has a selectable text layer, but it is not encoded as readable Ethiopic text. "
            "Amharic OCR is unavailable on this service."
        )
    try:
        languages = subprocess.run(
            [tesseract, "--list-langs"], capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.SubprocessError):
        raise PDFImportError("The Amharic OCR engine could not be started.") from None
    if languages.returncode != 0 or "amh" not in languages.stdout.splitlines():
        raise PDFImportError("Amharic OCR is missing its language model on this service.")

    output: list[str] = []
    failed = 0
    started_at = time.monotonic()
    try:
        pdf = pypdfium2.PdfDocument(data)
        for index in range(page_count):
            if time.monotonic() - started_at > MAX_OCR_SECONDS:
                raise PDFImportError(
                    "Amharic OCR exceeded the 25-minute safety limit. Split the PDF into smaller files and retry."
                )
            try:
                rendered = pdf[index].render(scale=2.0).to_pil().convert("L")
                image = BytesIO()
                rendered.save(image, format="PNG", optimize=True)
                recognized = subprocess.run(
                    [tesseract, "stdin", "stdout", "-l", "amh", "--oem", "1", "--psm", "3"],
                    input=image.getvalue(), capture_output=True, timeout=45, check=False,
                )
                if recognized.returncode != 0:
                    failed += 1
                    output.append("")
                else:
                    output.append(recognized.stdout.decode("utf-8", errors="replace"))
            except (OSError, subprocess.SubprocessError, ValueError):
                failed += 1
                output.append("")
    except PDFImportError:
        raise
    except Exception:
        raise PDFImportError("The PDF could not be rendered for Amharic OCR.") from None
    return output, page_count, failed
