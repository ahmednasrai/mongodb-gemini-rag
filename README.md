# MongoDB Gemini RAG

A clean, modular Retrieval-Augmented Generation (RAG) system built with **MongoDB**, **Google Gemini API**, **FastAPI**, **Streamlit**, and **Docker Compose**.

Upload `PDF`, `DOCX`, or `TXT` files, index their embeddings in MongoDB, and ask questions in Arabic or English with page-level source citations to prevent hallucinations.

## Project Structure

```text
mongodb-gemini-rag/
├── src/
│   ├── core/
│   │   └── config.py             # Environment settings loader
│   ├── models/
│   │   └── schemas.py            # Pydantic request/response schemas
│   ├── services/
│   │   ├── document_service.py   # Text extraction, hashing & chunking
│   │   ├── llm_service.py        # Gemini embeddings & answer generation
│   │   └── vector_store.py       # MongoDB storage, vector search & history
│   ├── controllers/
│   │   └── rag_controller.py     # Business logic orchestration
│   ├── routes/
│   │   └── api_routes.py         # FastAPI endpoints
│   ├── api.py                    # FastAPI app entrypoint
│   └── app.py                    # Streamlit RTL chat UI entrypoint
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
├── .dockerignore
└── README.md
```

## Quick Start (Docker Compose)

1. **Create `.env` from the template** and add your `GEMINI_API_KEY`:
   ```bash
   cp .env.example .env
   ```
2. **Start all services** (MongoDB 7 + Streamlit + FastAPI):
   ```bash
   docker compose up --build
   ```
3. **Open the apps:**
   - **Streamlit UI:** `http://localhost:8501`
   - **FastAPI Swagger Docs:** `http://localhost:8000/docs`
   - **MongoDB Compass URI:** `mongodb://localhost:27017`

To stop the containers:
```bash
docker compose down
```

## Local Development (Without Docker)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Run Streamlit UI:
```bash
streamlit run src/app.py
```

Run FastAPI backend:
```bash
uvicorn src.api:app --reload
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check |
| `POST` | `/upload` | Upload and index a `PDF`, `DOCX`, or `TXT` file |
| `POST` | `/ask` | Ask a question and get a cited answer |
| `GET` | `/documents` | List indexed documents and chunk counts |
| `DELETE` | `/documents/{source}` | Delete a document and all its chunks |

## MongoDB Atlas Vector Search (Optional)

By default (`USE_ATLAS_VECTOR_SEARCH=false`), similarity search runs with exact cosine similarity in NumPy over documents stored in local MongoDB.

For production with **MongoDB Atlas**:
1. Set `MONGODB_URI` to your Atlas connection string and `USE_ATLAS_VECTOR_SEARCH=true`.
2. Create a Vector Search Index named `vector_index` on the `documents` collection:
```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 3072,
      "similarity": "cosine"
    }
  ]
}
```
*(Adjust `numDimensions` if you change `GEMINI_EMBEDDING_MODEL`.)*

## Customization

- **Prompt / Domain Persona:** Edit `SYSTEM_PROMPT` in `src/services/llm_service.py`.
- **Chunking & Retrieval Tuning:** Adjust `CHUNK_SIZE`, `CHUNK_OVERLAP`, and `TOP_K` in `.env`.
- **UI Branding:** Update titles and styles in `src/app.py`.
