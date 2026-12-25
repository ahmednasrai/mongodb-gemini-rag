import hashlib
import io
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader


class DocumentService:
    """Handles file hashing, text extraction (PDF/DOCX/TXT), and text chunking."""

    @staticmethod
    def compute_hash(file_bytes: bytes) -> str:
        return hashlib.sha256(file_bytes).hexdigest()

    @staticmethod
    def extract_pages(filename: str, file_bytes: bytes) -> list[dict[str, Any]]:
        ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
        pages: list[dict[str, Any]] = []

        if ext == "pdf":
            reader = PdfReader(io.BytesIO(file_bytes))
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append({"page": idx, "text": text})
        elif ext == "docx":
            doc = DocxDocument(io.BytesIO(file_bytes))
            full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            if full_text:
                pages.append({"page": 1, "text": full_text})
        elif ext == "txt":
            text = file_bytes.decode("utf-8", errors="ignore").strip()
            if text:
                pages.append({"page": 1, "text": text})
        else:
            raise ValueError(f"Unsupported file format: .{ext} (allowed: PDF, DOCX, TXT)")

        return pages

    @staticmethod
    def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
        cleaned = " ".join(text.split())
        if len(cleaned) <= chunk_size:
            return [cleaned] if cleaned else []

        chunks: list[str] = []
        start = 0
        step = max(chunk_size - chunk_overlap, 1)

        while start < len(cleaned):
            end = min(start + chunk_size, len(cleaned))
            if end < len(cleaned):
                last_space = cleaned.rfind(" ", start, end)
                if last_space > start + chunk_size // 2:
                    end = last_space

            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= len(cleaned):
                break
            start = max(end - chunk_overlap, start + 1)
            if start >= end:
                start += step

        return chunks
