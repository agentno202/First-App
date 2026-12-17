"""
app/api/sow.py

POST /api/v1/sow/generate        — full response when complete
POST /api/v1/sow/generate/stream — tokens sent as generated (~300ms to first word)
"""
import logging
import uuid
import time

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.models.schemas import GenerateSOWRequest, GenerateSOWResponse, Citation
from app.services.embedding_service import get_embedding
from app.services.retrieval_service import retrieve_chunks
from app.services.llm_service import generate_sow, stream_sow
from monitoring.monitor import RequestMetrics, RequestTimer, record

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/sow/generate", response_model=GenerateSOWResponse)
async def generate_sow_endpoint(request: GenerateSOWRequest):
    """
    Inference pipeline — three sequential steps:

    1. Embed    — convert description to vector (Ollama, local)
    2. Retrieve — find similar chunks in ChromaDB
    3. Generate — build prompt with chunks, call GPT

    Each step checks its cache layer first. A full cache hit
    on all three returns in milliseconds at zero cost.

    FastAPI handles concurrent requests automatically — while one
    request waits for GPT, another can be embedding or retrieving.
    """
    request_id = str(uuid.uuid4())[:8]
    t_start    = time.perf_counter()
    metrics    = RequestMetrics(
        request_id=request_id,
        trade=request.trade,
        sector=request.market_sector,
        endpoint="sow/generate",
    )

    try:
        # Step 1: Embed
        with RequestTimer() as t:
            vector = await get_embedding(request.description)
        metrics.embed_time = t.elapsed

        # Step 2: Retrieve
        with RequestTimer() as t:
            chunks = await retrieve_chunks(
                trade=request.trade,
                sector=request.market_sector,
                vector=vector,
            )
        metrics.retrieve_time  = t.elapsed
        metrics.chunks_used    = len(chunks)
        metrics.top_similarity = chunks[0]["similarity"] if chunks else 0.0

        if not chunks:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"No documents found for trade='{request.trade}', "
                    f"sector='{request.market_sector}'. "
                    "Run: python ingestion/pipeline.py"
                ),
            )

        # Step 3: Generate
        with RequestTimer() as t:
            sow_text, citations_raw, p_tok, c_tok = await generate_sow(
                trade=request.trade,
                sector=request.market_sector,
                description=request.description,
                chunks=chunks,
            )
        metrics.generate_time     = t.elapsed
        metrics.prompt_tokens     = p_tok
        metrics.completion_tokens = c_tok
        metrics.llm_cache_hit     = (p_tok == 0 and c_tok == 0)

    except HTTPException:
        raise
    except Exception as exc:
        metrics.success = False
        metrics.error   = str(exc)
        metrics.total_time = time.perf_counter() - t_start
        record(metrics)
        logger.error("SOW generation failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    metrics.total_time = time.perf_counter() - t_start
    record(metrics)

    return GenerateSOWResponse(
        sow_draft=sow_text,
        citations=[Citation(**c) for c in citations_raw],
        trade=request.trade,
        market_sector=request.market_sector,
        cache_hit=metrics.llm_cache_hit,
        tokens_used=p_tok + c_tok,
    )


@router.post("/sow/generate/stream")
async def stream_sow_endpoint(request: GenerateSOWRequest):
    """
    Streaming generation.
    Tokens reach the client as GPT produces them — first word in ~300ms.
    """
    vector = await get_embedding(request.description)
    chunks = await retrieve_chunks(
        trade=request.trade,
        sector=request.market_sector,
        vector=vector,
    )
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No documents found. Run: python ingestion/pipeline.py",
        )

    async def token_gen():
        async for token in stream_sow(
            trade=request.trade,
            sector=request.market_sector,
            description=request.description,
            chunks=chunks,
        ):
            yield token

    return StreamingResponse(token_gen(), media_type="text/plain")
