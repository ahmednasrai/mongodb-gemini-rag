import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # Gemini API
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    chat_model: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
    embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

    # MongoDB
    mongodb_uri: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    mongodb_db: str = os.getenv("MONGODB_DB", "rag_db")
    chunks_collection: str = os.getenv("MONGODB_CHUNKS_COLLECTION", "documents")
    history_collection: str = os.getenv("MONGODB_HISTORY_COLLECTION", "chat_history")

    # Atlas Vector Search
    use_atlas_vector_search: bool = (
        os.getenv("USE_ATLAS_VECTOR_SEARCH", "false").lower() == "true"
    )
    vector_index_name: str = os.getenv("MONGODB_VECTOR_INDEX", "vector_index")

    # RAG Parameters
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "4"))


settings = Settings()
