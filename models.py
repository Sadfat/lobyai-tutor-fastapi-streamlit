"""
models.py — LLM Pipeline & Text Generation Logic
===================================================
Gunda LobyAI | FastAPI + Streamlit LLM Deployment
Author: Abubakar Jibrin Gunda (Sadfat)

Responsibility:
    Load the TinyLlama-1.1B-Chat model via HuggingFace pipeline and expose a
    single generate_response() function.  All model concerns live here;
    no FastAPI or Streamlit code should appear in this file.

Architecture note (DTA – Discovery):
    Keeping model logic isolated means you can swap TinyLlama for any other
    HuggingFace pipeline (Mistral, Phi-3, Gemma, …) by editing only this file.
"""

import time
import logging
from typing import Optional

from transformers import pipeline, Pipeline

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
MODEL_ID: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Default generation hyper-parameters (can be overridden per request)
DEFAULT_MAX_NEW_TOKENS: int = 256   # Keep short for CPU latency
DEFAULT_TEMPERATURE: float = 0.7
DEFAULT_TOP_P: float = 0.95
DEFAULT_REPETITION_PENALTY: float = 1.15

# ─────────────────────────────────────────────
# System prompt / Bot Persona
# ─────────────────────────────────────────────
SYSTEM_PROMPT: str = (
    "You are LobyAI Tutor, an expert AI assistant specialising in data science, "
    "machine learning, and Python programming. You work for Gunda LobyAI, an AI "
    "automation and data solutions platform based in Kano State, Nigeria. "
    "Your role is to guide learners through concepts in a clear, practical, and "
    "encouraging way — using real-world African business examples where relevant. "
    "Always be concise: if an explanation fits in three sentences, use three sentences. "
    "If code is needed, provide minimal, runnable snippets with a one-line comment "
    "above each block."
)

# ─────────────────────────────────────────────
# Pipeline singleton (loaded once at import time)
# ─────────────────────────────────────────────
_pipe: Optional[Pipeline] = None


def _load_pipeline() -> Pipeline:
    """Load (or return cached) TinyLlama text-generation pipeline."""
    global _pipe
    if _pipe is None:
        logger.info("Loading model: %s  (first call – this may take ~30 s on CPU)", MODEL_ID)
        t0 = time.perf_counter()
        _pipe = pipeline(
            task="text-generation",
            model=MODEL_ID,
            # CPU inference — no device_map needed; omit for portability
            torch_dtype="auto",
        )
        logger.info("Model loaded in %.1f s", time.perf_counter() - t0)
    return _pipe


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def generate_response(
    user_message: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
) -> dict:
    """
    Generate a response to *user_message* using TinyLlama chat format.

    Returns a dict with keys:
        response (str)   — the assistant's reply text
        latency_ms (int) — wall-clock inference time in milliseconds
        tokens_generated (int) — approximate token count of the reply
    """
    if not user_message or not user_message.strip():
        return {"response": "Please provide a non-empty message.", "latency_ms": 0, "tokens_generated": 0}

    pipe = _load_pipeline()

    # TinyLlama uses the ChatML / HuggingFace chat template
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_message.strip()},
    ]

    # Apply the tokenizer's chat template to format the prompt
    tokenizer = pipe.tokenizer
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    logger.info("Generating response for prompt (%d chars)…", len(prompt))
    t0 = time.perf_counter()

    outputs = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        do_sample=True,
    )

    latency_ms = int((time.perf_counter() - t0) * 1000)

    # Strip the prompt prefix from the generated text
    full_text: str = outputs[0]["generated_text"]
    reply: str = full_text[len(prompt):].strip()

    # Rough token estimate (split on whitespace)
    tokens_generated = len(reply.split())

    logger.info("Response generated in %d ms (~%d tokens)", latency_ms, tokens_generated)

    return {
        "response": reply,
        "latency_ms": latency_ms,
        "tokens_generated": tokens_generated,
    }


# ─────────────────────────────────────────────
# Quick smoke-test (run directly: python models.py)
# ─────────────────────────────────────────────
if __name__ == "__main__":
    result = generate_response("What is the difference between supervised and unsupervised learning?")
    print("\n=== LobyAI Tutor Response ===")
    print(result["response"])
    print(f"\nLatency : {result['latency_ms']} ms")
    print(f"Tokens  : {result['tokens_generated']}")
