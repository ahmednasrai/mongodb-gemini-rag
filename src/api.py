from fastapi import FastAPI

from src.routes.api_routes import router

app = FastAPI(
    title="MongoDB Gemini RAG API",
    description="Clean layered RAG API powered by MongoDB and Google Gemini.",
    version="1.0.0",
)

app.include_router(router)
