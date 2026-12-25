from datetime import datetime, timezone
from typing import Any

from src.core.config import settings
from src.services.document_service import DocumentService
from src.services.llm_service import LLMService
from src.services.vector_store import MongoVectorStore


class RAGController:
    """Orchestrates document ingestion, vector retrieval, answer generation, and history."""

    def __init__(self) -> None:
        self.doc_service = DocumentService()
        self.llm_service = LLMService()
        self.vector_store = MongoVectorStore()

    def upload_document(self, filename: str, file_bytes: bytes) -> dict[str, Any]:
        doc_hash = self.doc_service.compute_hash(file_bytes)
        if self.vector_store.has_document_hash(doc_hash):
            return {
                "status": "skipped",
                "source": filename,
                "pages": 0,
                "chunks_added": 0,
                "message": "File is already indexed in MongoDB.",
            }

        pages = self.doc_service.extract_pages(filename, file_bytes)
        if not pages:
            raise ValueError(
                "No extractable text found in the uploaded file (image-only PDFs require OCR)."
            )

        now = datetime.now(timezone.utc)
        records: list[dict[str, Any]] = []
        for page_data in pages:
            chunks = self.doc_service.split_text(
                page_data["text"], settings.chunk_size, settings.chunk_overlap
            )
            for idx, chunk_text in enumerate(chunks):
                records.append(
                    {
                        "source": filename,
                        "page": page_data["page"],
                        "chunk_index": idx,
                        "text": chunk_text,
                        "doc_hash": doc_hash,
                        "created_at": now,
                    }
                )

        vectors = self.llm_service.embed_texts(
            [r["text"] for r in records], task_type="RETRIEVAL_DOCUMENT"
        )
        for record, vector in zip(records, vectors):
            record["embedding"] = vector

        self.vector_store.insert_chunks(records)
        return {
            "status": "indexed",
            "source": filename,
            "pages": len(pages),
            "chunks_added": len(records),
            "message": f"Indexed {len(records)} chunks from {filename}.",
        }

    def ask_question(self, question: str, session_id: str = "default") -> dict[str, Any]:
        query_vector = self.llm_service.embed_texts(
            [question], task_type="RETRIEVAL_QUERY"
        )[0]
        sources = self.vector_store.search_similar(query_vector)
        if not sources:
            return {
                "answer": "No documents are indexed yet. Please upload files first before asking a question.",
                "sources": [],
            }

        answer = self.llm_service.generate_answer(question, sources)
        self.vector_store.save_turn(session_id, question, answer, sources)
        return {"answer": answer, "sources": sources}

    def list_documents(self) -> list[dict[str, Any]]:
        return self.vector_store.list_documents()

    def delete_document(self, source: str) -> int:
        return self.vector_store.delete_document(source)

    def get_history(self, session_id: str = "default") -> list[dict[str, Any]]:
        return self.vector_store.get_history(session_id)

    def clear_history(self, session_id: str = "default") -> int:
        return self.vector_store.clear_history(session_id)
