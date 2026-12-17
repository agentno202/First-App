"""
app/services/embedding_service.py

Converts text to a vector using Ollama (local, free, no API key).

Setup (one time):
  1. Download Ollama from https://ollama.com and install it
  2. Run: ollama pull nomic-embed-text
  3. Ollama starts automatically — runs on http://localhost:11434

nomic-embed-text produces 768-dimension vectors.
Runs entirely on your machine — no internet needed after the first pull.
"""
import logging
import httpx
from tenacity import retry, wait_exponential, stop_after_attempt

from app.core.config import settings
from app.core.cache import get_cached_embedding, set_cached_embedding

logger = logging.getLogger(__name__)

# Single shared async HTTP client — reused across requests (more efficient)
_http_client = httpx.AsyncClient(timeout=30.0)


@retry(
    wait=wait_exponential(min=1, max=10),
    stop=stop_after_attempt(3),
)
async def _call_ollama(text: str) -> list:
    """
    Call Ollama embedding API.
    Retries up to 3 times if Ollama is temporarily unavailable.
    """
    response = await _http_client.post(
        f"{settings.OLLAMA_BASE_URL}/api/embeddings",
        json={
            "model": settings.OLLAMA_EMBED_MODEL,
            "prompt": text,
        },
    )
    response.raise_for_status()
    return response.json()["embedding"]


async def get_embedding(text: str) -> list:
    """
    Return a vector for the given text.

    Checks Layer 1 cache first — if the same text was embedded before,
    returns the stored vector instantly with zero compute cost.
    """
    cached = await get_cached_embedding(text)
    if cached is not None:
        logger.debug("Embedding cache HIT")
        return cached

    vector = await _call_ollama(text)
    await set_cached_embedding(text, vector)
    return vector


async def close() -> None:
    """Close the HTTP client on shutdown."""
    await _http_client.aclose()
