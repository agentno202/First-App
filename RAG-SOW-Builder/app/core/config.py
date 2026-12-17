"""
app/core/config.py

Settings loaded from .env — never hardcode values here.

Embedding : Ollama (free, local, no API key needed)
Generation: OpenAI gpt-4o-mini (requires OPENAI_API_KEY)
Storage   : ChromaDB on local disk
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    # ── Ollama (embeddings — free, local) ─────────────────────────────────────
    # Download Ollama from https://ollama.com then run: ollama pull nomic-embed-text
    OLLAMA_BASE_URL:    str = "http://localhost:11434"
    OLLAMA_EMBED_MODEL: str = "nomic-embed-text"
    OLLAMA_GEN_MODEL:   str = "llama3.2:3b"   # ← NEW

    # ── OpenAI (optional — leave blank to use Ollama for everything)
    OPENAI_API_KEY: str = ""
    GPT_MODEL:      str = "gpt-4o-mini"

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    CHROMA_DB_PATH:    str = "./data/chromadb"
    CHROMA_COLLECTION: str = "sow-documents"

    # ── RAG parameters ────────────────────────────────────────────────────────
    RETRIEVAL_TOP_K: int   = 10     # candidates fetched from ChromaDB
    RERANK_TOP_N:    int   = 5      # chunks passed to GPT after ranking
    CHUNK_SIZE:      int   = 700    # tokens per chunk
    CHUNK_OVERLAP:   int   = 100    # overlap between adjacent chunks

    # ── Generation ────────────────────────────────────────────────────────────
    MAX_TOKENS:  int   = 1500
    TEMPERATURE: float = 0.3        # low = consistent output, high = creative

    # ── Inference parallelism ─────────────────────────────────────────────────
    # Max concurrent requests the inference pipeline handles simultaneously
    # This controls asyncio.gather() concurrency in the serving layer
    MAX_CONCURRENT_REQUESTS: int = 10

    class Config:
        env_file = ".env"


settings = Settings()
