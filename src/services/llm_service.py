from google import genai
from google.genai import types

from src.core.config import settings

SYSTEM_PROMPT = """You are a precise Retrieval-Augmented Generation (RAG) assistant.
Your task is to answer the user's question using ONLY the provided document snippets.

Strict rules:
1. Do not invent, assume, or add any information outside the provided snippets.
2. If the answer is not clearly present in the snippets, state plainly: "The requested information is not available in the provided documents." (or its Arabic equivalent if the question is in Arabic: "المعلومة غير متوفرة في المستندات المرفقة.").
3. Always reply in the same language as the user's question (Arabic or English), clearly and concisely.
4. Whenever you use information from a snippet, cite the source filename and page number in brackets, e.g., [document.pdf - p. 2].
"""


class LLMService:
    """Wraps Gemini API for embeddings and grounded answer generation."""

    def __init__(self) -> None:
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to your .env file before running the app."
            )
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def embed_texts(
        self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        embeddings: list[list[float]] = []
        batch_size = 50
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.models.embed_content(
                model=settings.embedding_model,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            for emb in response.embeddings:
                embeddings.append(list(emb.values))
        return embeddings

    def generate_answer(self, question: str, context_chunks: list[dict]) -> str:
        context_blocks = [
            f"--- Snippet {idx} | Source: {c['source']} | Page: {c['page']} ---\n{c['text']}"
            for idx, c in enumerate(context_chunks, start=1)
        ]
        user_prompt = (
            f"Reference snippets:\n{chr(10).join(context_blocks)}\n\n"
            f"User question:\n{question}"
        )
        response = self.client.models.generate_content(
            model=settings.chat_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
        return (response.text or "").strip()
