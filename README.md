# EzeeChatBot

A memory-efficient, production-ready Retrieval-Augmented Generation (RAG) chatbot built with FastAPI, ChromaDB, and Google Gemini.

## Features

- **Isolated Vector Stores:** Complete multi-bot isolation using persistent ChromaDB collections keyed by `bot_id`.
- **Advanced Content Ingestion:** Processes PDFs (PyMuPDF) with OCR fallback (EasyOCR) for scanned documents, and scrapes web pages (BeautifulSoup).
- **Graceful Fallbacks:** Strictly grounded responses — if context isn't found, a safe fallback message is returned.
- **Streamed Responses:** Real-time token-by-token streaming via `StreamingResponse`.
- **Analytics:** Per-session token usage, latency, cost estimation (USD + INR), and fallback tracking.

## Tech Stack

| Layer | Technology | Details |
|---|---|---|
| **API Framework** | FastAPI | Async REST API with streaming support |
| **LLM** | Google Gemini | `gemini-3.1-flash-lite-preview` via Google AI Studio REST API |
| **Embeddings** | Google Gemini | `gemini-embedding-001` via Google AI Studio REST API |
| **Vector Database** | ChromaDB | Persistent local store with cosine similarity (`hnsw:space=cosine`) |
| **Relational Database** | SQLite + SQLAlchemy | Session & chat log persistence |
| **PDF Extraction** | PyMuPDF (`fitz`) | Text extraction with page-level iteration |
| **OCR Fallback** | EasyOCR | For scanned / image-only PDFs (CPU mode) |
| **Web Scraping** | Requests + BeautifulSoup4 | Paragraph-level HTML content extraction |
| **HTTP Client** | httpx | Async streaming HTTP for LLM calls |
| **Environment** | python-dotenv | `.env`-based API key management |
| **Runtime** | Python 3.12 / Uvicorn | ASGI server |

## Project Structure

```
EzeeChatBot/
├── main.py                  # FastAPI app & all API endpoints
├── scripts/                 # All application logic
│   ├── config.py            # Centralised settings (models, prompts, pricing)
│   ├── database.py          # SQLAlchemy engine & session factory
│   ├── models.py            # ORM models (Session, ChatLog)
│   ├── extractor.py         # PDF text extraction + URL scraping
│   ├── chunker.py           # Semantic text chunking
│   ├── vector_db.py         # ChromaDB client + embedding storage
│   └── llm_engine.py        # RAG pipeline + Gemini streaming
├── static/                  # Frontend (HTML, CSS, JS, favicon)
├── chroma_db/               # Persistent vector store (auto-created)
├── ezeechatbot.db           # SQLite database (auto-created)
├── .env                     # API keys (not committed)
└── requirements.txt
```

## Setup

> [!IMPORTANT]
> **Python 3.12 is strictly required.** This project uses syntax and library versions that depend on Python 3.12. Using an older version (3.10, 3.11, etc.) may cause compatibility issues.
> Download Python 3.12 from: https://www.python.org/downloads/release/python-3120/

1. **Clone the repo and enter the directory.**

2. **Create and activate a virtual environment (Python 3.12):**
   ```bash
   # Windows (specify exact version)
   py -3.12 -m venv .venv
   .\.venv\Scripts\activate

   # Linux / Mac
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**

   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY="your-gemini-api-key-here" (URL to get the API key: https://aistudio.google.com/app/api-keys)
   ```

5. **Run the server:**
   ```bash
   python main.py
   # or
   uvicorn main:app
   ```

6. Open `http://127.0.0.1:8000` to use the built-in chat UI, or call the API directly.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the frontend UI |
| `POST` | `/upload` | Ingest a PDF, URL, or raw text |
| `POST` | `/chat` | Stream a RAG response |
| `GET` | `/sessions` | List all sessions |
| `GET` | `/history/{bot_id}` | Full chat history for a session |
| `GET` | `/stats/{bot_id}` | Aggregate analytics for a session |
| `GET` | `/stats/{bot_id}/details` | Per-message analytics |
| `DELETE` | `/chat/{bot_id}` | Delete a session and its vectors |

### Chunking Strategy

Uses a custom sentence-aware chunker with paragraph-level splitting:
- **Chunk size:** 1200 characters — preserves full paragraphs
- **Overlap:** 250 characters — ensures semantic continuity across boundaries
- **Deduplication:** MD5 fingerprint per chunk prevents duplicate storage

### Future Improvements

- **Background task queue** (Celery + Redis) to prevent HTTP timeouts on large PDF ingestion
- **JavaScript-aware web scraping** via Playwright for dynamic SPAs
- **GPU support** for EasyOCR (currently defaults to CPU)
