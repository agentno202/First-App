"""app/api/health.py"""
from fastapi import APIRouter
from app.services.retrieval_service import get_collection_stats
from app.core.cache import get_cache_stats
from monitoring.monitor import get_summary

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/ready")
async def ready():
    db    = get_collection_stats()
    cache = get_cache_stats()
    ready = db["total_chunks"] > 0
    return {
        "status":   "ready" if ready else "no_documents",
        "message":  "Ready" if ready else "Run: python ingestion/pipeline.py",
        "chromadb": db,
        "cache":    cache,
    }


@router.get("/metrics")
async def metrics():
    """Aggregate request stats since startup."""
    return get_summary()
