from functools import lru_cache

from fastapi import APIRouter, File, HTTPException, UploadFile

from src.controllers.rag_controller import RAGController
from src.models.schemas import (
    AskRequest,
    AskResponse,
    DeleteDocumentResponse,
    DocumentsResponse,
    UploadResponse,
)

router = APIRouter()


@lru_cache(maxsize=1)
def get_controller() -> RAGController:
    return RAGController()


@router.get("/health")
def health_check():
    return {"status": "ok"}


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    try:
        content = await file.read()
        return get_controller().upload_document(file.filename or "document.txt", content)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err)) from err


@router.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest):
    try:
        return get_controller().ask_question(
            payload.question, session_id=payload.session_id
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err)) from err


@router.get("/documents", response_model=DocumentsResponse)
def list_documents():
    return {"documents": get_controller().list_documents()}


@router.delete("/documents/{source}", response_model=DeleteDocumentResponse)
def delete_document(source: str):
    deleted = get_controller().delete_document(source)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"status": "deleted", "source": source, "chunks_deleted": deleted}
