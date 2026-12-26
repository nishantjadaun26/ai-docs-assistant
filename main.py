import io
import json
import logging
import os
import time
from typing import Literal

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("ai_docs")

app = FastAPI()

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="study_notes",
    embedding_function=None,
)

FALLBACK_MODELS = [ "gemini-3.5-flash-lite" , "gemini-helium" ]
MAX_AGENT_STEPS = 4

CHAT_SYSTEM_INSTRUCTION = (
    "You are a concise, helpful AI study assistant. "
    "Use `list_indexed_docs` when asked what files or PDFs are available. "
    "Use `search_notes` whenever a question may be answered by the user's uploaded study notes. "
    "Ground your answers in tool results and cite sources inline as [filename - Page N]. "
    "If the indexed notes do not contain the answer, say so clearly."
)


class NoteInput(BaseModel):
    text: str


class StudyCard(BaseModel):
    topic: str = Field(description="Main topic of the text")
    key_points: list[str] = Field(description="3 to 5 concise takeaways")
    quiz_question: str = Field(description="One conceptual test question")
    quiz_answer: str = Field(description="Direct answer to the quiz question")


class QuestionInput(BaseModel):
    question: str


class CitedAnswer(BaseModel):
    answer: str = Field(description="Direct answer based ONLY on the provided context")
    citations: list[str] = Field(
        description="List of source filenames and page numbers used, e.g. 'lecture1.pdf - Page 3'"
    )


class ChatMessage(BaseModel):
    role: Literal["user", "model"]
    text: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


def get_embeddings(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    embeddings = []
    for i in range(0, len(texts), batch_size):
        result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts[i : i + batch_size],
        )
        embeddings.extend(e.values for e in result.embeddings)
    return embeddings


def is_transient_error(err_text: str) -> bool:
    return any(
        code in err_text
        for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")
    )


def extract_usage(obj) -> dict:
    usage = getattr(obj, "usage_metadata", None)
    return {
        "prompt_tokens": getattr(usage, "prompt_token_count", None),
        "output_tokens": getattr(usage, "candidates_token_count", None),
        "total_tokens": getattr(usage, "total_token_count", None),
    }


def generate_structured_with_meta(
    prompt: str,
    schema: type[BaseModel],
) -> tuple[BaseModel, dict]:
    last_error = None
    for model_name in FALLBACK_MODELS:
        for attempt in range(2):
            try:
                start = time.perf_counter()
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                    ),
                )
                latency_ms = round((time.perf_counter() - start) * 1000, 1)
                meta = {
                    "model": model_name,
                    "latency_ms": latency_ms,
                    **extract_usage(response),
                }
                logger.info("generate_structured %s", json.dumps(meta))
                return schema.model_validate_json(response.text), meta
            except Exception as e:
                last_error = e
                transient = is_transient_error(str(e))
                if transient and attempt == 0:
                    time.sleep(1.5)
                    continue
                if transient:
                    break
                raise
    raise last_error


def generate_structured(prompt: str, schema: type[BaseModel]) -> BaseModel:
    result, _ = generate_structured_with_meta(prompt, schema)
    return result


def handle_api_error(e: Exception) -> None:
    err_text = str(e)
    if "503" in err_text or "UNAVAILABLE" in err_text:
        status = 503
    elif "429" in err_text or "RESOURCE_EXHAUSTED" in err_text:
        status = 429
    else:
        status = 500
    raise HTTPException(status_code=status, detail=err_text)


def sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def search_notes(query: str, n_results: int = 3) -> dict:
    """Search the user's indexed PDF study notes by semantic meaning.

    Args:
        query: A focused search query describing what to look up.
        n_results: Number of chunks to retrieve (between 1 and 6).
    """
    total = collection.count()
    if total == 0:
        return {"chunks": [], "note": "No PDFs are indexed yet."}

    k = max(1, min(int(n_results), 6, total))
    query_embedding = get_embeddings([query])[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=k)

    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append(
            {
                "source": meta["source"],
                "page": meta["page"],
                "text": doc,
            }
        )
    return {"chunks": chunks}


def list_indexed_docs() -> dict:
    """List all uploaded PDF filenames currently stored in ChromaDB and their chunk counts."""
    data = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in data.get("metadatas") or []:
        source = meta.get("source", "unknown")
        counts[source] = counts.get(source, 0) + 1

    return {
        "documents": [
            {"filename": name, "chunks": count}
            for name, count in sorted(counts.items())
        ]
    }


TOOLS = [search_notes, list_indexed_docs]
TOOL_MAP = {fn.__name__: fn for fn in TOOLS}


@app.get("/health")
def health_check():
    return {"status": "ok", "indexed_chunks": collection.count()}


@app.get("/documents")
def get_documents():
    return list_indexed_docs()


@app.post("/summarize", response_model=StudyCard)
def summarize_notes(payload: NoteInput):
    prompt = f"Analyze these study notes and extract a structured study card:\n\n{payload.text}"
    try:
        return generate_structured(prompt, StudyCard)
    except Exception as e:
        handle_api_error(e)


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()
    reader = PdfReader(io.BytesIO(contents))

    documents, metadatas, ids = [], [], []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for idx, chunk in enumerate(chunk_text(text)):
            if chunk.strip():
                documents.append(chunk)
                metadatas.append({"source": file.filename, "page": page_num})
                ids.append(f"{file.filename}_p{page_num}_c{idx}")

    if not documents:
        raise HTTPException(status_code=400, detail="Could not extract text from PDF.")

    try:
        start = time.perf_counter()
        embeddings = get_embeddings(documents)
        collection.upsert(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        logger.info(
            "upload_pdf %s",
            json.dumps(
                {
                    "filename": file.filename,
                    "chunks_indexed": len(documents),
                    "latency_ms": latency_ms,
                }
            ),
        )
        return {"filename": file.filename, "chunks_indexed": len(documents)}
    except Exception as e:
        handle_api_error(e)


@app.post("/ask", response_model=CitedAnswer)
def ask_notes(payload: QuestionInput):
    try:
        query_embedding = get_embeddings([payload.question])[0]
        results = collection.query(query_embeddings=[query_embedding], n_results=3)
    except Exception as e:
        handle_api_error(e)

    if not results["documents"] or not results["documents"][0]:
        raise HTTPException(
            status_code=404,
            detail="No documents indexed yet. Upload a PDF first.",
        )

    context_blocks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        context_blocks.append(f"[{meta['source']} - Page {meta['page']}]\n{doc}")

    context = "\n\n".join(context_blocks)
    prompt = (
        "Answer the user's question using ONLY the context below. "
        "If the answer isn't in the context, say you don't have enough information.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {payload.question}"
    )

    try:
        return generate_structured(prompt, CitedAnswer)
    except Exception as e:
        handle_api_error(e)


@app.post("/chat")
def chat_stream(payload: ChatRequest):
    contents = [
        types.Content(role=m.role, parts=[types.Part.from_text(text=m.text)])
        for m in payload.messages
    ]

    config = types.GenerateContentConfig(
        system_instruction=CHAT_SYSTEM_INSTRUCTION,
        tools=TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    def event_stream():
        for step in range(MAX_AGENT_STEPS):
            model_parts = []
            pending_calls = []
            step_emitted = False
            last_error = None
            step_succeeded = False

            for model_name in FALLBACK_MODELS:
                for attempt in range(2):
                    model_parts = []
                    pending_calls = []
                    last_usage = None
                    call_start = time.perf_counter()
                    try:
                        stream = client.models.generate_content_stream(
                            model=model_name,
                            contents=contents,
                            config=config,
                        )
                        for chunk in stream:
                            if getattr(chunk, "usage_metadata", None):
                                last_usage = extract_usage(chunk)
                            if not chunk.candidates:
                                continue
                            candidate_content = chunk.candidates[0].content
                            if not candidate_content or not candidate_content.parts:
                                continue
                            for part in candidate_content.parts:
                                model_parts.append(part)
                                if part.function_call:
                                    pending_calls.append(part.function_call)
                                elif part.text and not getattr(part, "thought", False):
                                    step_emitted = True
                                    yield sse_event({"type": "token", "text": part.text})
                        step_succeeded = True
                        latency_ms = round((time.perf_counter() - call_start) * 1000, 1)
                        logger.info(
                            "chat_step %s",
                            json.dumps(
                                {
                                    "step": step + 1,
                                    "model": model_name,
                                    "latency_ms": latency_ms,
                                    "tool_calls": [fc.name for fc in pending_calls],
                                    **(last_usage or {}),
                                }
                            ),
                        )
                        break
                    except Exception as e:
                        last_error = e
                        transient = is_transient_error(str(e))
                        if not step_emitted and transient and attempt == 0:
                            time.sleep(1.5)
                            continue
                        if not step_emitted and transient:
                            break
                        yield sse_event({"type": "error", "message": str(e)})
                        return
                if step_succeeded:
                    break

            if not step_succeeded:
                yield sse_event({"type": "error", "message": str(last_error)})
                return

            if not pending_calls:
                yield sse_event({"type": "done"})
                return

            contents.append(types.Content(role="model", parts=model_parts))

            response_parts = []
            for fc in pending_calls:
                args = dict(fc.args or {})
                yield sse_event(
                    {"type": "tool_call", "name": fc.name, "args": args}
                )
                try:
                    tool_fn = TOOL_MAP.get(fc.name)
                    if tool_fn is None:
                        tool_output = {"error": f"Unknown tool: {fc.name}"}
                    else:
                        tool_output = tool_fn(**args)
                except Exception as e:
                    tool_output = {"error": str(e)}

                if fc.name == "search_notes":
                    summary = f"Found {len(tool_output.get('chunks', []))} chunks"
                elif fc.name == "list_indexed_docs":
                    summary = f"{len(tool_output.get('documents', []))} indexed PDF(s)"
                else:
                    summary = "Done"

                if "error" in tool_output:
                    summary = f"Error: {tool_output['error']}"

                yield sse_event(
                    {"type": "tool_result", "name": fc.name, "summary": summary}
                )
                response_parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=fc.id,
                            name=fc.name,
                            response=tool_output,
                        )
                    )
                )

            contents.append(types.Content(role="user", parts=response_parts))

        yield sse_event(
            {
                "type": "error",
                "message": f"Stopped after reaching max tool steps ({MAX_AGENT_STEPS}).",
            }
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
