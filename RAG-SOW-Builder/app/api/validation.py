"""app/api/validation.py"""
import json
import logging

from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    ValidateSOWRequest, ValidateSOWResponse, ValidationFinding, Citation,
)
from app.services.embedding_service import get_embedding
from app.services.retrieval_service import retrieve_chunks
from app.services.llm_service import validate_sow

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/sow/validate", response_model=ValidateSOWResponse)
async def validate_sow_endpoint(request: ValidateSOWRequest):
    """
    Validation pipeline.

    Embed the SOW text → retrieve reference chunks → GPT checks
    each section in parallel (asyncio.gather in llm_service).
    Returns quality score and per-section findings.
    """
    try:
        vector = await get_embedding(request.sow_text[:500])
        chunks = await retrieve_chunks(
            trade=request.trade,
            sector=request.market_sector,
            vector=vector,
        )
        if not chunks:
            raise HTTPException(
                status_code=404,
                detail="No reference documents found. Run ingestion first.",
            )

        response_text, citations_raw = await validate_sow(
            trade=request.trade,
            sector=request.market_sector,
            sow_text=request.sow_text,
            validation_type=request.validation_type,
            chunks=chunks,
        )

        try:
            clean  = response_text.strip().lstrip("```json").rstrip("```").strip()
            parsed = json.loads(clean)
        except json.JSONDecodeError:
            parsed = {"overall_quality_score": 0.5, "summary": response_text, "findings": []}

        return ValidateSOWResponse(
            overall_quality_score=float(parsed.get("overall_quality_score", 0.5)),
            summary=parsed.get("summary", ""),
            findings=[ValidationFinding(**f) for f in parsed.get("findings", []) if f],
            citations=[Citation(**c) for c in citations_raw],
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Validation failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
