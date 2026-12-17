"""
ingestion/pipeline.py

Ingestion pipeline: PDF files → ChromaDB vector index.

Four steps for each document:
  1. Extract  — PyMuPDF reads text from each page with page numbers
  2. Chunk    — split into 700-token segments with 100-token overlap
  3. Embed    — Ollama nomic-embed-text converts each chunk to a vector
  4. Index    — store chunks and vectors in ChromaDB

Why sequential (not parallel) for ingestion:
  The bottleneck is the embedding model, not CPU or disk.
  Ollama runs one embedding at a time on your local machine.
  Sending multiple requests in parallel to Ollama would just queue them
  on Ollama's side — total time would be the same or worse.
  For 10,000+ documents in production use a job queue (Celery, Azure
  Service Bus) to distribute work across multiple machines, not asyncio.

Usage:
  python ingestion/pipeline.py                      # processes sample_docs/
  python ingestion/pipeline.py --folder /your/pdfs  # custom folder
  python ingestion/pipeline.py --file doc.pdf       # single file
  python ingestion/pipeline.py --stats              # show index stats
  python ingestion/pipeline.py --reset              # clear the index
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Generator

sys.path.insert(0, str(Path(__file__).parent.parent))

import chromadb
import requests
from chromadb.config import Settings as ChromaSettings
from langchain_text_splitters import TokenTextSplitter

from app.core.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

CHUNK_SIZE    = settings.CHUNK_SIZE
CHUNK_OVERLAP = settings.CHUNK_OVERLAP
BATCH_SIZE    = 20   # chunks per Ollama batch call

chroma_client = chromadb.PersistentClient(
    path=settings.CHROMA_DB_PATH,
    settings=ChromaSettings(anonymized_telemetry=False),
)

collection = chroma_client.get_or_create_collection(
    name=settings.CHROMA_COLLECTION,
    metadata={"hnsw:space": "cosine"},
)


# ── Ollama health check ───────────────────────────────────────────────────────

def check_ollama() -> bool:
    """
    Verify Ollama is running and the embedding model is available.
    Called at startup — exits early with a helpful message if not ready.
    """
    try:
        resp = requests.get(f"{settings.OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        model  = settings.OLLAMA_EMBED_MODEL

        # Check for exact match or partial match (e.g. "nomic-embed-text:latest")
        if not any(model in m for m in models):
            print(f"\nOllama is running but model '{model}' is not installed.")
            print(f"Run: ollama pull {model}\n")
            return False

        return True
    except requests.ConnectionError:
        print(f"\nOllama is not running.")
        print("1. Download from https://ollama.com and install")
        print(f"2. Run: ollama pull {settings.OLLAMA_EMBED_MODEL}")
        print("3. Ollama starts automatically after install\n")
        return False
    except Exception as exc:
        print(f"\nOllama check failed: {exc}\n")
        return False


# ── Step 1: Extract ───────────────────────────────────────────────────────────

def _extract_title(doc, pdf_path: str) -> str:
    """
    Extract document title. Three fallbacks in priority order:
      1. PDF metadata title field (set by the author)
      2. First meaningful line of page 1 (often the heading)
      3. Filename (always available)
    """
    meta_title = (doc.metadata or {}).get("title", "").strip()
    if meta_title and len(meta_title) > 3:
        return meta_title

    if doc.page_count > 0:
        lines = [
            l.strip()
            for l in doc[0].get_text("text").split("\n")
            if l.strip()
        ]
        if lines and 5 < len(lines[0]) < 200 and not lines[0].isdigit():
            return lines[0]

    return Path(pdf_path).stem.replace("_", " ")


def extract_text_from_pdf(pdf_path: str) -> dict:
    """
    Read a PDF and return per-page text with page numbers attached.

    Page numbers are stored so every chunk later knows its exact source page.
    This makes citations accurate: "Source: Title, Page 4" not an estimate.

    Filename convention for automatic metadata:
      SOW_[Trade]_[Sector]_[Location]_[Year].pdf
      Files not following this pattern still work — metadata is "Unknown".
    """
    try:
        import fitz
    except ImportError:
        raise ImportError("Run: pip install PyMuPDF")

    doc   = fitz.open(pdf_path)
    title = _extract_title(doc, pdf_path)

    pages = []
    for page in doc:
        text = page.get_text("text").strip()
        if text:
            pages.append({
                "page_number": page.number + 1,  # human-readable (1-indexed)
                "text": text,
            })
    doc.close()

    stem  = Path(pdf_path).stem
    parts = stem.split("_")

    return {
        "document_name":  Path(pdf_path).name,
        "document_title": title,
        "document_path":  str(pdf_path),
        "trade":          parts[1] if len(parts) > 1 else "Unknown",
        "sector":         parts[2] if len(parts) > 2 else "Unknown",
        "location":       parts[3] if len(parts) > 3 else "Unknown",
        "pages":          pages,
        "total_pages":    len(pages),
    }


# ── Step 2: Chunk ─────────────────────────────────────────────────────────────

def create_chunks(document: dict) -> list:
    """
    Split each page's text into token-based chunks.

    Chunked per page (not across the whole document) so every chunk
    has a precise page number. 700 tokens with 100 overlap is a
    proven balance between retrieval precision and context richness.

    Why NOT join all pages first then split:
      If you join pages then split, chunks can span page boundaries
      and you lose accurate page numbers. Splitting per page avoids this.
    """
    splitter = TokenTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    all_chunks = []
    idx = 0

    for page in document["pages"]:
        page_num = page["page_number"]
        for chunk_text in splitter.split_text(page["text"]):
            all_chunks.append({
                "chunk_id":       f"{document['document_name']}__p{page_num}_c{idx}",
                "document_name":  document["document_name"],
                "document_title": document["document_title"],
                "document_path":  document["document_path"],
                "trade":          document["trade"],
                "sector":         document["sector"],
                "location":       document["location"],
                "chunk_text":     chunk_text,
                "chunk_index":    str(idx),
                "page_number":    str(page_num),
                "total_pages":    str(document["total_pages"]),
            })
            idx += 1

    logger.info(
        "  Chunked: %d chunks across %d pages (size=%d overlap=%d)",
        len(all_chunks), document["total_pages"], CHUNK_SIZE, CHUNK_OVERLAP,
    )
    return all_chunks


# ── Step 3: Embed ─────────────────────────────────────────────────────────────

def _batched(items: list, n: int) -> Generator:
    """Yield items in groups of n — avoids holding all embeddings in memory."""
    for i in range(0, len(items), n):
        yield items[i : i + n]


def embed_one(text: str) -> list:
    """Call Ollama for a single text embedding."""
    resp = requests.post(
        f"{settings.OLLAMA_BASE_URL}/api/embeddings",
        json={"model": settings.OLLAMA_EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def create_embeddings(chunks: list) -> list:
    """
    Embed all chunks using Ollama.

    Sequential — Ollama processes one embedding at a time locally.
    Sending parallel requests would queue on Ollama's side anyway.
    Batching here means: process BATCH_SIZE chunks, store them,
    move on — so memory usage stays flat regardless of document count.

    No API rate limits, no cost, no internet required.
    """
    total   = len(chunks)
    embedded = []

    for batch_num, batch in enumerate(_batched(chunks, BATCH_SIZE), 1):
        logger.info(
            "  Embedding batch %d/%d  (%d chunks)...",
            batch_num,
            (total + BATCH_SIZE - 1) // BATCH_SIZE,
            len(batch),
        )
        for chunk in batch:
            chunk["embedding"] = embed_one(chunk["chunk_text"])
            embedded.append(chunk)

    return embedded


# ── Step 4: Index ─────────────────────────────────────────────────────────────

def index_chunks(embedded_chunks: list) -> None:
    """
    Store chunks and vectors in ChromaDB.

    Idempotent — checks existing IDs before inserting.
    Safe to run multiple times on the same documents.
    """
    ids_to_check = [c["chunk_id"] for c in embedded_chunks]
    try:
        existing     = collection.get(ids=ids_to_check)
        existing_ids = set(existing["ids"])
    except Exception:
        existing_ids = set()

    new_chunks = [c for c in embedded_chunks if c["chunk_id"] not in existing_ids]

    if not new_chunks:
        logger.info("  All %d chunks already indexed", len(embedded_chunks))
        return

    collection.add(
        ids        = [c["chunk_id"]   for c in new_chunks],
        embeddings = [c["embedding"]  for c in new_chunks],
        documents  = [c["chunk_text"] for c in new_chunks],
        metadatas  = [{
            "chunk_id":       c["chunk_id"],
            "document_name":  c["document_name"],
            "document_title": c["document_title"],
            "document_path":  c["document_path"],
            "trade":          c["trade"],
            "sector":         c["sector"],
            "location":       c["location"],
            "chunk_index":    c["chunk_index"],
            "page_number":    c["page_number"],
            "total_pages":    c["total_pages"],
        } for c in new_chunks],
    )
    logger.info("  Indexed %d new chunks", len(new_chunks))


# ── Orchestrator ──────────────────────────────────────────────────────────────

def ingest_document(pdf_path: str) -> dict:
    """Run the four-step pipeline for one PDF."""
    logger.info("=" * 55)
    logger.info("Processing: %s", Path(pdf_path).name)

    doc    = extract_text_from_pdf(pdf_path)
    logger.info(
        "  Title: %s | Pages: %d | Trade: %s | Sector: %s",
        doc["document_title"], doc["total_pages"], doc["trade"], doc["sector"],
    )

    chunks = create_chunks(doc)
    if not chunks:
        logger.warning("  No text extracted — skipping")
        return {"file": pdf_path, "status": "skipped", "chunks": 0}

    t0       = time.perf_counter()
    embedded = create_embeddings(chunks)
    elapsed  = time.perf_counter() - t0
    logger.info("  Embedded %d chunks in %.1fs", len(embedded), elapsed)

    index_chunks(embedded)

    return {
        "file":           Path(pdf_path).name,
        "document_title": doc["document_title"],
        "trade":          doc["trade"],
        "sector":         doc["sector"],
        "total_pages":    doc["total_pages"],
        "chunks_created": len(embedded),
        "status":         "success",
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SOW Ingestion Pipeline")
    parser.add_argument("--folder", default="sample_docs")
    parser.add_argument("--file")
    parser.add_argument("--stats",  action="store_true")
    parser.add_argument("--reset",  action="store_true", help="Clear the ChromaDB index")
    args = parser.parse_args()

    if args.stats:
        count = collection.count()
        print(f"\nCollection : {settings.CHROMA_COLLECTION}")
        print(f"Chunks     : {count}")
        print(f"DB path    : {settings.CHROMA_DB_PATH}\n")
        return

    if args.reset:
        chroma_client.delete_collection(settings.CHROMA_COLLECTION)
        chroma_client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        print("Index cleared.")
        return

    # Verify Ollama before doing any work
    if not check_ollama():
        sys.exit(1)

    os.makedirs(settings.CHROMA_DB_PATH, exist_ok=True)
    results = []

    if args.file:
        if not os.path.exists(args.file):
            logger.error("File not found: %s", args.file)
            sys.exit(1)
        results.append(ingest_document(args.file))
    else:
        folder    = Path(args.folder)
        pdf_files = sorted(folder.glob("*.pdf"))

        if not folder.exists():
            logger.error("Folder not found: %s", folder)
            sys.exit(1)
        if not pdf_files:
            logger.error("No PDFs in: %s", folder)
            sys.exit(1)

        logger.info("Found %d PDFs in %s/", len(pdf_files), folder)

        for pdf_path in pdf_files:
            try:
                results.append(ingest_document(str(pdf_path)))
            except Exception as exc:
                logger.error("FAILED: %s — %s: %s", pdf_path.name, type(exc).__name__, exc)
                results.append({
                    "file":       pdf_path.name,
                    "status":     "failed",
                    "error_type": type(exc).__name__,
                    "error":      str(exc),
                })

    success = [r for r in results if r.get("status") == "success"]
    failed  = [r for r in results if r.get("status") == "failed"]

    print("\n" + "=" * 55)
    print("INGESTION COMPLETE")
    print("=" * 55)
    print(f"  Processed : {len(results)}")
    print(f"  Success   : {len(success)}")
    print(f"  Failed    : {len(failed)}")
    print(f"  In DB now : {collection.count()} chunks")
    print("=" * 55)

    if success:
        print("\nIndexed:")
        for r in success:
            print(f"  {r['document_title']}  ({r['chunks_created']} chunks)")

    if failed:
        print("\nFailed:")
        for r in failed:
            print(f"  {r['file']} — {r.get('error_type')}: {r.get('error','')[:100]}")

    if collection.count() > 0:
        print("\nStart the API:")
        print("  uvicorn app.main:app --reload\n")


if __name__ == "__main__":
    main()
