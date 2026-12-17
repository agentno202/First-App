"""
app/core/cache.py

Three-layer in-memory cache. Same logic as Redis — swap the dicts
for redis.asyncio calls when moving to production.

Layer 1 — Embedding cache   : query text  → vector
Layer 2 — Retrieval cache   : trade + sector + vector hash → chunks
Layer 3 — LLM response cache: all inputs combined → generated text
"""
import hashlib
import logging
from typing import Optional

logger = logging.getLogger(__name__)

_embedding_cache: dict = {}
_retrieval_cache: dict = {}
_llm_cache:       dict = {}


def _md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


async def init_cache() -> None:
    logger.info("In-memory cache initialised")

async def close_cache() -> None:
    pass


# ── Layer 1: Embedding ────────────────────────────────────────────────────────
async def get_cached_embedding(text: str) -> Optional[list]:
    return _embedding_cache.get(f"emb:{_md5(text)}")

async def set_cached_embedding(text: str, vector: list) -> None:
    _embedding_cache[f"emb:{_md5(text)}"] = vector


# ── Layer 2: Retrieval ────────────────────────────────────────────────────────
# Key includes vector hash — same trade/sector with different query = different results
async def get_cached_retrieval(trade: str, sector: str, vector: list) -> Optional[list]:
    return _retrieval_cache.get(f"ret:{trade}:{sector}:{_md5(str(vector))}")

async def set_cached_retrieval(trade: str, sector: str, vector: list, chunks: list) -> None:
    _retrieval_cache[f"ret:{trade}:{sector}:{_md5(str(vector))}"] = chunks


# ── Layer 3: LLM response ─────────────────────────────────────────────────────
async def get_cached_llm_response(trade: str, sector: str, query: str, chunk_ids: list) -> Optional[str]:
    raw = f"{trade}:{sector}:{query}:{sorted(chunk_ids)}"
    return _llm_cache.get(f"llm:{_md5(raw)}")

async def set_cached_llm_response(trade: str, sector: str, query: str, chunk_ids: list, response: str) -> None:
    raw = f"{trade}:{sector}:{query}:{sorted(chunk_ids)}"
    _llm_cache[f"llm:{_md5(raw)}"] = response


def get_cache_stats() -> dict:
    return {
        "embedding_entries":    len(_embedding_cache),
        "retrieval_entries":    len(_retrieval_cache),
        "llm_response_entries": len(_llm_cache),
    }
