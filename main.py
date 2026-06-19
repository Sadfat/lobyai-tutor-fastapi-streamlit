"""
main.py — FastAPI Backend (API Gateway)
=========================================
Gunda LobyAI | FastAPI + Streamlit LLM Deployment
Author: Abubakar Jibrin Gunda (Sadfat)

Responsibility:
    Define all HTTP routes, request/response schemas, and wire them to the
    model layer (models.py).  No Streamlit or UI code belongs here.

Run:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /              → health check
    GET  /info          → model & persona metadata
    POST /chat          → single-turn inference
    POST /chat/stream   → (future) streaming placeholder
"""

import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from models import generate_response, MODEL_ID, SYSTEM_PROMPT, DEFAULT_MAX_NEW_TOKENS

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# App initialisation
# ─────────────────────────────────────────────
app = FastAPI(
    title="LobyAI Tutor API",
    description=(
        "Production-grade FastAPI service serving TinyLlama-1.1B-Chat "
        "as an AI tutoring assistant. Built by Gunda LobyAI, Kano State, Nigeria."
    ),
    version="1.0.0",
    docs_url="/docs",       # Swagger UI
    redoc_url="/redoc",     # ReDoc UI
)

# Allow Streamlit (running on port 8501) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Payload for POST /chat"""
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User's prompt text (max 2 000 characters)",
        examples=["Explain gradient descent in simple terms."],
    )
    max_new_tokens: Optional[int] = Field(
        default=DEFAULT_MAX_NEW_TOKENS,
        ge=32,
        le=512,
        description="Maximum tokens to generate (32–512)",
    )
    temperature: Optional[float] = Field(
        default=0.7,
        ge=0.1,
        le=1.5,
        description="Sampling temperature (0.1 = deterministic, 1.5 = creative)",
    )


class ChatResponse(BaseModel):
    """Response payload from POST /chat"""
    response: str
    latency_ms: int
    tokens_generated: int
    model: str


class HealthResponse(BaseModel):
    status: str
    service: str


class InfoResponse(BaseModel):
    model_id: str
    persona: str
    version: str


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health-check endpoint.
    Returns 200 OK when the API is reachable.
    Useful for load balancers, Docker health checks, and uptime monitors.
    """
    return HealthResponse(status="ok", service="LobyAI Tutor API")


@app.get("/info", response_model=InfoResponse, tags=["Metadata"])
async def model_info():
    """
    Return metadata about the deployed model and its configured persona.
    Useful for the Streamlit sidebar and for API consumers who need to
    understand the bot's capabilities before sending requests.
    """
    return InfoResponse(
        model_id=MODEL_ID,
        persona=SYSTEM_PROMPT[:120] + "…",  # truncated preview
        version="1.0.0",
    )


@app.post("/chat", response_model=ChatResponse, tags=["Inference"])
async def chat(request: ChatRequest):
    """
    **Single-turn chat inference.**

    Accepts a user message, calls the TinyLlama pipeline, and returns:
    - the assistant's text reply
    - wall-clock latency in milliseconds
    - approximate tokens generated

    **DTA – Technical Phase**: This route is the core API contract between
    the Streamlit frontend and the model backend.  Keeping it stateless
    ensures horizontal scalability when moved to a cloud runtime.
    """
    logger.info("POST /chat | message length=%d | max_new_tokens=%d",
                len(request.message), request.max_new_tokens)

    try:
        result = generate_response(
            user_message=request.message,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
        )
    except Exception as exc:
        logger.error("Inference error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inference error: {str(exc)}")

    return ChatResponse(
        response=result["response"],
        latency_ms=result["latency_ms"],
        tokens_generated=result["tokens_generated"],
        model=MODEL_ID,
    )


@app.post("/chat/stream", tags=["Inference"])
async def chat_stream(request: ChatRequest):
    """
    **Streaming inference placeholder** (Action Phase / future work).

    In production, this route would use FastAPI's StreamingResponse with
    a generator that yields tokens as they are produced by the model.
    This reduces perceived latency on slow CPUs and is the standard
    pattern for cloud-hosted LLM APIs (e.g., OpenAI, Anthropic).

    Implementation steps for the next iteration:
        1. Set `streamer=TextIteratorStreamer(tokenizer)` in the pipeline call
        2. Run pipeline in a background thread (ThreadPoolExecutor)
        3. Yield each token chunk via `StreamingResponse(generator(), media_type="text/event-stream")`
    """
    return JSONResponse(
        status_code=501,
        content={
            "detail": "Streaming not yet implemented. Use POST /chat for single-turn inference.",
            "next_steps": "See docstring for implementation guide.",
        },
    )


# ─────────────────────────────────────────────
# Global exception handler
# ─────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception on %s: %s", request.url, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check server logs for details."},
    )


# ─────────────────────────────────────────────
# Dev entrypoint
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
