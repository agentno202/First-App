"""app/main.py — FastAPI entry point."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import health_router, sow_router, validation_router
from app.core.cache import init_cache, close_cache
from app.services.embedding_service import close as close_embedding
from app.services.llm_service import close as close_llm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RAG SOW Builder")
    await init_cache()
    yield
    await close_embedding()
    await close_llm()
    await close_cache()
    logger.info("Shutdown complete")


app = FastAPI(
    title="RAG SOW Builder",
    description="Generate and validate Scope of Work documents using local embeddings (Ollama) and GPT.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router,     prefix="/api/v1", tags=["Health"])
app.include_router(sow_router,        prefix="/api/v1", tags=["SOW Generation"])
app.include_router(validation_router, prefix="/api/v1", tags=["SOW Validation"])
