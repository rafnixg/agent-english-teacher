"""
infrastructure/files.py - File upload processing utilities.

Handles Streamlit UploadedFile objects: reads bytes, encodes to base64,
detects MIME type, and optionally decodes text content.
"""

from __future__ import annotations

import base64
import io
import mimetypes

from infrastructure.logger import get_logger

_log = get_logger(__name__)


def _extract_pdf_text(bytes_data: bytes) -> str | None:
    """Extract plain text from a PDF using pypdf. Returns None on failure or empty PDF."""
    try:
        import pypdf  # optional dep — only imported when a PDF is uploaded

        reader = pypdf.PdfReader(io.BytesIO(bytes_data))
        pages_text: list[str] = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                pages_text.append(text.strip())
        return "\n\n".join(pages_text) if pages_text else None
    except Exception as exc:  # noqa: BLE001
        _log.warning("PDF text extraction failed: %s", exc)
        return None


def process_uploaded_file(uploaded_file, level: str = "B1 (Intermediate)") -> dict | None:
    """
    Process a Streamlit UploadedFile object for LLM analysis.

    Args:
        uploaded_file: A Streamlit UploadedFile object (or None).
        level: The current CEFR level string (e.g. "B1 (Intermedio)").

    Returns:
        A dict with file metadata and content, or None if uploaded_file is None.
    """
    if uploaded_file is None:
        return None

    bytes_data = uploaded_file.getvalue()
    base64_file = base64.b64encode(bytes_data).decode("utf-8")

    file_type = uploaded_file.type
    if not file_type:
        guessed_type, _ = mimetypes.guess_type(uploaded_file.name)
        file_type = guessed_type or "application/octet-stream"

    is_text_file = file_type.startswith(("text/", "application/json", "application/xml"))
    text_content = None
    if is_text_file:
        try:
            text_content = bytes_data.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text_content = bytes_data.decode("latin-1")
            except Exception:
                pass
    elif file_type == "application/pdf" or uploaded_file.name.lower().endswith(".pdf"):
        extracted = _extract_pdf_text(bytes_data)
        if extracted:
            is_text_file = True
            text_content = extracted

    level_code = level.split()[0]

    _log.info(
        "File processed | name=%s mime=%s is_text=%s size_bytes=%d",
        uploaded_file.name,
        file_type,
        is_text_file,
        len(bytes_data),
    )

    return {
        "name": uploaded_file.name,
        "data": bytes_data,
        "base64": base64_file,
        "type": file_type,
        "is_text_file": is_text_file,
        "text_content": text_content,
        "language_level": level,
        "level_code": level_code,
    }


def get_file_type_description(mime_type: str) -> str:
    """Returns a user-friendly file type description."""
    descriptions = {
        "text/plain": "archivo de texto",
        "text/csv": "hoja de cálculo CSV",
        "text/html": "documento HTML",
        "text/markdown": "documento Markdown",
        "application/pdf": "documento PDF",
        "application/json": "archivo JSON",
        "application/msword": "documento Word",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "documento Word",
        "image/jpeg": "imagen JPEG",
        "image/png": "imagen PNG",
        "image/gif": "imagen GIF",
        "audio/mpeg": "archivo de audio MP3",
        "audio/wav": "archivo de audio WAV",
        "video/mp4": "vídeo MP4",
    }
    if mime_type in descriptions:
        return descriptions[mime_type]
    prefix = mime_type.split("/")[0]
    if prefix in ("text", "application", "image", "audio", "video"):
        return f"archivo {prefix}"
    return "archivo"
