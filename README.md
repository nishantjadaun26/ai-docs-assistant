# AI Docs & Study Assistant

A full-stack RAG and agentic study assistant that indexes PDF notes into ChromaDB, streams cited answers over Server-Sent Events (SSE), and verifies answer quality with an automated evaluation pipeline.

<!-- Tip: save a screenshot of your chat UI (with tool badges + citations) as docs/demo.png and uncomment:
![Demo](docs/demo.png)
-->

## Architecture

```text
React + Vite UI (SSE Stream & Tool Badges)
        │
        ▼  (Nginx reverse proxy in Docker, proxy_buffering off)
FastAPI Backend (main.py)
  ├── POST /upload-pdf   ──► pypdf chunking (800 chars, 100 overlap)
  │                      ──► gemini-embedding-001 ──► ChromaDB (./chroma_db)
  ├── POST /ask          ──► Vector search + Pydantic CitedAnswer
  ├── POST /summarize    ──► Pydantic StudyCard
  └── POST /chat         ──► Manual tool-calling loop (max 4 steps)
                             ├── search_notes()
                             ├── list_indexed_docs()
                             └── Retry + model fallback (503/429 handling)
```

## Key Engineering Decisions

* **Bounded Agentic Tool Loop:** Disables SDK automatic function calling to enforce a 4-step cap, isolate tool errors without crashing the stream, and emit live `tool_call` / `tool_result` SSE badges to the UI.
* **Resilient LLM Routing:** Retries transient `503`/`429` errors with backoff and falls back automatically across `["gemini-3.5-flash-lite", "gemini-helium"]` before any tokens flush to the client.
* **Cloud Embeddings over Local ONNX:** Configured ChromaDB with `embedding_function=None` and `gemini-embedding-001` to avoid local `tokenizers` incompatibilities on Python 3.14 and improve retrieval quality.
* **Structured Outputs:** Enforces Pydantic JSON schemas (`StudyCard`, `CitedAnswer`, `EvalScore`) for deterministic API responses and LLM-as-a-judge grading.
* **Streaming & Context Hygiene:** Consumes `POST` SSE streams via `fetch` + `ReadableStream` and filters failed turns out of API history to prevent context pollution.
* **Observability & Automated Evals:** Logs per-call model, latency (`ms`), and token usage as structured JSON; `evals.py` scores faithfulness, relevancy, citation coverage, and abstention on unanswerable prompts.

## Eval Benchmarks (Model Routing A/B Test)

Measured across `eval_dataset.json` (3 grounded PDF questions + 1 unanswerable hallucination trap) using `python evals.py`:

| Primary Model | Pass Rate | Faithfulness / Relevancy | Avg Latency | Total Tokens |
| :--- | :---: | :---: | :---: | :---: |
| `gemini-helium` (1 fallback triggered) | 4/4 | 5.0 / 5.0 | 5,174.6 ms | 10,797 |
| `gemini-helium` (peak congestion) | 4/4 | 5.0 / 5.0 | 46,090.5 ms | 12,517 |
| **`gemini-3.5-flash-lite` (primary)** | **4/4** | **5.0 / 5.0** | **1,093.1 ms** | **5,580** |

Switching `gemini-3.5-flash-lite` to primary cut latency by **4.7x–42x** and reduced token consumption by **48%–55%** with no drop in faithfulness or abstention accuracy, while keeping `gemini-helium` as the automatic fallback.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check and indexed chunk count |
| `GET` | `/documents` | List uploaded PDFs and chunk counts |
| `POST` | `/upload-pdf` | Parse, chunk, embed, and upsert a PDF into ChromaDB |
| `POST` | `/ask` | Grounded RAG Q&A returning structured `CitedAnswer` JSON |
| `POST` | `/summarize` | Extract a structured `StudyCard` from raw study notes |
| `POST` | `/chat` | Multi-turn streaming agent chat over SSE (`text/event-stream`) |

## Prerequisites

* **Python 3.11 or 3.12** *(recommended for prebuilt ChromaDB wheels)*
* **Node.js 20.19+ or 22+** *(required by Vite)*
* **Gemini API Key** from [Google AI Studio](https://aistudio.google.com/apikey)
* *(Optional)* **Docker & Docker Compose** for containerized deployment

## Installation & Setup

### 1. Clone the repository
```bash
git clone [https://github.com/nishantjadaun26/ai-docs-assistant.git](https://github.com/nishantjadaun26/ai-docs-assistant.git)
cd ai-docs-assistant
```

### 2. Configure environment variables
Copy the template file and add your Gemini API key:

```bash
# macOS / Linux
cp .env.example .env

# Windows (PowerShell)
Copy-Item .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_actual_api_key_here
CORS_ORIGINS=http://localhost:5173,[http://127.0.0.1:5173](http://127.0.0.1:5173)
```

### 3. Install & run the backend (FastAPI)
```bash
python -m venv .venv

# Activate the virtual environment:
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# macOS / Linux:        source .venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --reload
```
The API will be available at `http://127.0.0.1:8000` (interactive Swagger docs at `/docs`, health check at `/health`).

### 4. Install & run the frontend (React + Vite)
Open a second terminal:
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`, upload a PDF from the sidebar, and start asking questions.

### 5. Run automated evals
Make sure at least one PDF is uploaded and stop local `uvicorn` first so `./chroma_db` is not locked:
```bash
python evals.py
```
Results are printed to the terminal and saved to `eval_results.json`.

## Docker Deployment (Alternative)

Build and run both services together without installing Python or Node locally:
```bash
docker compose up --build
```
* **Frontend (Nginx):** `http://localhost:3000`
* **Backend API / Health:** `http://127.0.0.1:8000/health`

## Known Limitations & Next Steps

* **Text-only PDFs:** Uses `pypdf` text extraction, so scanned image-only PDFs require OCR before indexing.
* **Eval set size & judge bias:** Current eval suite has 4 smoke-test cases and uses the same primary model for both generation and judging; next step is expanding to 25+ multi-PDF questions and pinning a separate judge model.
* **Single-user local persistence:** Uses local ChromaDB without authentication or per-user namespaces.
