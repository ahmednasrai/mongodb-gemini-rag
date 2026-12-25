from datetime import datetime, timezone
from typing import Any

import numpy as np
from pymongo import MongoClient

from src.core.config import settings


class MongoVectorStore:
    """Manages document chunks, vector similarity search, and chat history in MongoDB."""

    def __init__(self) -> None:
        self.client: MongoClient[dict[str, Any]] = MongoClient(settings.mongodb_uri)
        self.db = self.client[settings.mongodb_db]
        self.chunks_col = self.db[settings.chunks_collection]
        self.history_col = self.db[settings.history_collection]

        self.chunks_col.create_index("source")
        self.chunks_col.create_index("doc_hash")
        self.history_col.create_index("session_id")

    def has_document_hash(self, doc_hash: str) -> bool:
        return self.chunks_col.count_documents({"doc_hash": doc_hash}, limit=1) > 0

    def insert_chunks(self, records: list[dict[str, Any]]) -> None:
        if records:
            self.chunks_col.insert_many(records)

    def list_documents(self) -> list[dict[str, Any]]:
        pipeline = [
            {
                "$group": {
                    "_id": "$source",
                    "chunks": {"$sum": 1},
                    "pages": {"$addToSet": "$page"},
                    "created_at": {"$max": "$created_at"},
                }
            },
            {"$sort": {"created_at": -1}},
        ]
        return [
            {
                "source": row["_id"],
                "chunks": row["chunks"],
                "pages_count": len(row["pages"]),
            }
            for row in self.chunks_col.aggregate(pipeline)
        ]

    def delete_document(self, source: str) -> int:
        return self.chunks_col.delete_many({"source": source}).deleted_count

    def search_similar(
        self, query_vector: list[float], top_k: int | None = None
    ) -> list[dict[str, Any]]:
        k = top_k or settings.top_k

        if settings.use_atlas_vector_search:
            pipeline = [
                {
                    "$vectorSearch": {
                        "index": settings.vector_index_name,
                        "path": "embedding",
                        "queryVector": query_vector,
                        "numCandidates": max(k * 10, 50),
                        "limit": k,
                    }
                },
                {
                    "$project": {
                        "_id": 0,
                        "source": 1,
                        "page": 1,
                        "text": 1,
                        "score": {"$meta": "vectorSearchScore"},
                    }
                },
            ]
            return list(self.chunks_col.aggregate(pipeline))

        # Local MongoDB fallback: exact cosine similarity via NumPy
        docs = list(
            self.chunks_col.find(
                {}, {"_id": 0, "source": 1, "page": 1, "text": 1, "embedding": 1}
            )
        )
        if not docs:
            return []

        q_vec = np.array(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec) or 1e-10

        scored: list[dict[str, Any]] = []
        for doc in docs:
            d_vec = np.array(doc["embedding"], dtype=np.float32)
            d_norm = np.linalg.norm(d_vec) or 1e-10
            score = float(np.dot(q_vec, d_vec) / (q_norm * d_norm))
            scored.append(
                {
                    "source": doc["source"],
                    "page": doc["page"],
                    "text": doc["text"],
                    "score": round(score, 4),
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:k]

    def save_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        sources: list[dict[str, Any]],
    ) -> None:
        now = datetime.now(timezone.utc)
        self.history_col.insert_many(
            [
                {
                    "session_id": session_id,
                    "role": "user",
                    "content": question,
                    "created_at": now,
                },
                {
                    "session_id": session_id,
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "created_at": now,
                },
            ]
        )

    def get_history(self, session_id: str = "default") -> list[dict[str, Any]]:
        return list(
            self.history_col.find({"session_id": session_id}, {"_id": 0}).sort(
                "created_at", 1
            )
        )

    def clear_history(self, session_id: str = "default") -> int:
        return self.history_col.delete_many({"session_id": session_id}).deleted_count
