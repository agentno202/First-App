"""
app/services/retrieval_service.py

Retrieves the most relevant document chunks from ChromaDB.

Steps:
  1. Check Layer 2 retrieval cache
  2. Apply metadata filter (trade + sector) to narrow the pool
  3. Run cosine similarity search against the query vector
  4. Sort by similarity score and return top N chunks

ChromaDB is synchronous — we run it in a thread pool executor
so it does not block the async event loop during inference.
"""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import settings
from app.core.cache import get_cached_retrieval, set_cached_retrieval

logger = logging.getLogger(__name__)

# Thread pool for running ChromaDB (synchronous) without blocking async event loop
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="chromadb")

_chroma_client = chromadb.PersistentClient(
    path=settings.CHROMA_DB_PATH,
    settings=ChromaSettings(anonymized_telemetry=False),
)


def _get_collection():
    return _chroma_client.get_or_create_collection(
        name=settings.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def _query_chromadb(vector: list, trade: str, sector: str, n: int) -> list:
    """
    Synchronous ChromaDB query — runs in thread pool so it doesn't block async code.

    Metadata filter narrows the search to matching trade and sector before
    running vector similarity. This is equivalent to:
      WHERE trade = 'Plumbing' AND sector = 'Healthcare'
      ORDER BY cosine_similarity(vector, query_vector) DESC
      LIMIT n
    """
    collection = _get_collection()
    total = collection.count()
    if total == 0:
        return []

    n = min(n, total)

    # Build metadata filter only if values are meaningful
    where: Optional[dict] = None
    valid_trade  = trade  and trade  != "Unknown"
    valid_sector = sector and sector != "Unknown"

    if valid_trade and valid_sector:
        where = {"$and": [{"trade": {"$eq": trade}}, {"sector": {"$eq": sector}}]}
    elif valid_trade:
        where = {"trade": {"$eq": trade}}
    elif valid_sector:
        where = {"sector": {"$eq": sector}}

    try:
        results = collection.query(
            query_embeddings=[vector],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        # No documents match the filter — search without it
        results = collection.query(
            query_embeddings=[vector],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )

    chunks = []
    if results["documents"] and results["documents"][0]:
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "id":             meta.get("chunk_id", ""),
                "document_name":  meta.get("document_name", ""),
                "document_title": meta.get("document_title", ""),
                "page_number":    meta.get("page_number", ""),
                "total_pages":    meta.get("total_pages", ""),
                "content":        doc,
                "similarity":     round(1 - dist, 4),
            })

    chunks.sort(key=lambda x: x["similarity"], reverse=True)
    return chunks[:settings.RERANK_TOP_N]


async def retrieve_chunks(
    trade: str,
    sector: str,
    vector: list,
) -> List[Dict[str, Any]]:
    """
    Async wrapper around ChromaDB retrieval.

    Uses asyncio.get_event_loop().run_in_executor() to run the
    synchronous ChromaDB call in a thread pool without blocking
    the FastAPI event loop. This is how you safely mix sync
    libraries with async code.

    Why not parallel here:
      Retrieval is a single query — there is nothing to parallelise.
      Parallelism in inference comes from handling multiple concurrent
      HTTP requests, which FastAPI handles automatically via async.
    """
    cached = await get_cached_retrieval(trade, sector, vector)
    if cached is not None:
        logger.debug("Retrieval cache HIT")
        return cached

    loop   = asyncio.get_event_loop()
    chunks = await loop.run_in_executor(
        _executor,
        _query_chromadb,
        vector, trade, sector, settings.RETRIEVAL_TOP_K,
    )

    top_score = chunks[0]["similarity"] if chunks else 0.0
    logger.info(
        "Retrieved %d chunks | top similarity: %.3f | trade=%s sector=%s",
        len(chunks), top_score, trade, sector,
    )

    await set_cached_retrieval(trade, sector, vector, chunks)
    return chunks


def get_collection_stats() -> dict:
    collection = _get_collection()
    return {
        "total_chunks":    collection.count(),
        "collection_name": settings.CHROMA_COLLECTION,
        "db_path":         settings.CHROMA_DB_PATH,
    }
