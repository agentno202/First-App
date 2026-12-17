"""
app/services/llm_service.py

Text generation for SOW creation and validation.

Uses Ollama by default (free, local, no API key needed).
Falls back to OpenAI if OPENAI_API_KEY is set in .env.

This means the project works 100% free out of the box:
  Embeddings : Ollama nomic-embed-text
  Generation : Ollama llama3.2:3b (or whichever model you pulled)

To use OpenAI instead, set OPENAI_API_KEY in your .env file.
The rest of the code is identical either way.
"""
import json
import logging
from typing import List, Dict, AsyncGenerator

import httpx
from tenacity import retry, wait_exponential, stop_after_attempt

from app.core.config import settings
from app.core.cache import get_cached_llm_response, set_cached_llm_response

logger = logging.getLogger(__name__)

# Shared async HTTP client for Ollama calls
_http = httpx.AsyncClient(timeout=120.0)  # local LLM can be slow on first token

# ── Prompts ───────────────────────────────────────────────────────────────────

_SOW_GENERATION_PROMPT = """\
You are an expert construction Scope of Work writer.

Write a professional, structured Scope of Work document based ONLY on the \
reference context provided below.

Rules:
- Use ONLY information from the provided context. Never add anything not in the context.
- If context is missing for a section, say so explicitly rather than guessing.
- Structure output with these sections: Scope | Inclusions | Exclusions | Clarifications
- Cite the source for each major point using: [Source: Title, Page N]
- Do not hallucinate specifications, standards, or measurements not in the context.\
"""

_SOW_VALIDATION_PROMPT = """\
You are a quality reviewer for construction Scope of Work documents.

Review the SOW draft and compare it against the reference documents provided.
Return ONLY valid JSON with no markdown fences or extra text outside the JSON.

JSON format:
{
  "overall_quality_score": <float 0.0 to 1.0>,
  "summary": "<one paragraph overview>",
  "findings": [
    {
      "section": "<section name>",
      "finding": "<what is wrong or missing>",
      "severity": "<high or medium or low>",
      "suggestion": "<specific action to fix it>"
    }
  ]
}
# Each validation type focuses GPT on a different dimension of quality.
# The base prompt stays the same — only the focus instruction changes.
_VALIDATION_FOCUS = {
    "completeness": (
        "Focus on: are all required sections present? "
        "Check for Scope, Inclusions, Exclusions, Clarifications, and Assumptions. "
        "Flag any missing sections as high severity."
    ),
    "conciseness": (
        "Focus on: is anything redundant, padded, or unnecessarily repeated? "
        "Flag sentences that say the same thing twice or add no value. "
        "Do not flag missing sections — only flag content that should be removed."
    ),
    "language_quality": (
        "Focus on: is the language clear, specific, and unambiguous? "
        "Flag vague terms like 'as needed', 'appropriate', 'as required' without context. "
        "Flag anything a subcontractor could interpret in more than one way."
    ),
    "gaps": (
        "Focus on: what is missing compared to the reference documents provided? "
        "Compare the SOW draft against the reference context and identify specific "
        "clauses, specifications, or requirements present in reference docs but absent "
        "from the draft. Do not flag general best practices — only gaps vs the reference."
    ),
}\
"""


# ── Generation backend — Ollama or OpenAI ─────────────────────────────────────

def _use_openai() -> bool:
    """Return True if an OpenAI key is configured, False to use Ollama."""
    return bool(settings.OPENAI_API_KEY and settings.OPENAI_API_KEY != "sk-your-key-here")


@retry(wait=wait_exponential(min=2, max=30), stop=stop_after_attempt(3))
async def _generate(system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
    """
    Call either Ollama or OpenAI for text generation.

    Returns (text, prompt_tokens, completion_tokens).
    Tokens are approximate when using Ollama (it does not always return usage).

    Ollama API is compatible with OpenAI's chat format so the structure
    is almost identical — only the URL and model name differ.
    """
    if _use_openai():
        return await _call_openai(system_prompt, user_prompt)
    else:
        return await _call_ollama(system_prompt, user_prompt)


async def _call_ollama(system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
    """Call local Ollama for generation."""
    response = await _http.post(
        f"{settings.OLLAMA_BASE_URL}/api/chat",
        json={
            "model":  settings.OLLAMA_GEN_MODEL,
            "stream": False,
            "options": {
                "temperature": settings.TEMPERATURE,
                "num_predict": settings.MAX_TOKENS,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
        },
    )
    response.raise_for_status()
    data = response.json()
    text = data["message"]["content"]

    # Ollama returns token counts in eval_count / prompt_eval_count
    prompt_tokens     = data.get("prompt_eval_count", 0)
    completion_tokens = data.get("eval_count", 0)
    return text, prompt_tokens, completion_tokens


async def _call_openai(system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
    """Call OpenAI API for generation (used when OPENAI_API_KEY is set)."""
    from openai import AsyncOpenAI
    client   = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    response = await client.chat.completions.create(
        model=settings.GPT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=settings.MAX_TOKENS,
        temperature=settings.TEMPERATURE,
    )
    text              = response.choices[0].message.content or ""
    prompt_tokens     = response.usage.prompt_tokens     if response.usage else 0
    completion_tokens = response.usage.completion_tokens if response.usage else 0
    return text, prompt_tokens, completion_tokens


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_context(chunks: List[Dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        title = chunk.get("document_title") or chunk.get("document_name", "")
        page  = chunk.get("page_number", "")
        label = f"[{i}] Source: {title}, Page {page}" if page else f"[{i}] Source: {title}"
        parts.append(f"{label}\n{chunk['content']}")
    return "\n\n---\n\n".join(parts)


def _make_citations(chunks: List[Dict]) -> List[Dict]:
    return [
        {
            "document_name":  c.get("document_name", ""),
            "document_title": c.get("document_title", ""),
            "page_number":    c.get("page_number", ""),
            "total_pages":    c.get("total_pages", ""),
            "relevance_order": i + 1,
        }
        for i, c in enumerate(chunks)
    ]


# ── Use Case 1: Generate SOW ──────────────────────────────────────────────────

async def generate_sow(
    trade: str,
    sector: str,
    description: str,
    chunks: List[Dict],
) -> tuple[str, List[Dict], int, int]:
    """
    Generate a SOW draft grounded in retrieved chunks.

    Returns (sow_text, citations, prompt_tokens, completion_tokens).
    Tokens are 0 when the response is served from cache.

    Sequential by design — embed must complete before retrieve,
    retrieve must complete before generate. There is no way to
    parallelise these steps because each depends on the previous.
    """
    chunk_ids = [c["id"] for c in chunks]
    cached    = await get_cached_llm_response(trade, sector, description, chunk_ids)
    if cached:
        return cached, _make_citations(chunks), 0, 0

    backend = "OpenAI" if _use_openai() else f"Ollama ({settings.OLLAMA_GEN_MODEL})"
    logger.info("Generating SOW with %s", backend)

    context  = _format_context(chunks)
    user_msg = (
        f"Trade: {trade}\n"
        f"Market Sector: {sector}\n"
        f"Project Description: {description}\n\n"
        f"REFERENCE CONTEXT FROM HISTORICAL SOW DOCUMENTS:\n\n{context}\n\n"
        f"Write the complete Scope of Work document."
    )

    text, p_tok, c_tok = await _generate(_SOW_GENERATION_PROMPT, user_msg)
    await set_cached_llm_response(trade, sector, description, chunk_ids, text)
    return text, _make_citations(chunks), p_tok, c_tok


# ── Use Case 2: Stream SOW ────────────────────────────────────────────────────

async def stream_sow(
    trade: str,
    sector: str,
    description: str,
    chunks: List[Dict],
) -> AsyncGenerator[str, None]:
    """
    Streaming generation — yields tokens as the model produces them.
    First token reaches the client in milliseconds instead of waiting
    for the full response.
    """
    context  = _format_context(chunks)
    user_msg = (
        f"Trade: {trade}\nMarket Sector: {sector}\n"
        f"Description: {description}\n\n"
        f"CONTEXT:\n\n{context}\n\nWrite the Scope of Work."
    )

    if _use_openai():
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        stream = await client.chat.completions.create(
            model=settings.GPT_MODEL,
            messages=[
                {"role": "system", "content": _SOW_GENERATION_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=settings.MAX_TOKENS,
            temperature=settings.TEMPERATURE,
            stream=True,
        )
        async for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                yield token
    else:
        # Ollama streaming
        async with _http.stream(
            "POST",
            f"{settings.OLLAMA_BASE_URL}/api/chat",
            json={
                "model":  settings.OLLAMA_GEN_MODEL,
                "stream": True,
                "options": {"temperature": settings.TEMPERATURE, "num_predict": settings.MAX_TOKENS},
                "messages": [
                    {"role": "system", "content": _SOW_GENERATION_PROMPT},
                    {"role": "user",   "content": user_msg},
                ],
            },
        ) as response:
            async for line in response.aiter_lines():
                if line:
                    try:
                        data  = json.loads(line)
                        token = data.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if data.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue


# ── Use Case 3: Validate SOW ──────────────────────────────────────────────────

async def validate_sow(
    trade: str,
    sector: str,
    sow_text: str,
    validation_type: str,        # ← added
    chunks: List[Dict],
) -> tuple[str, List[Dict]]:
    """
    Validate an existing SOW draft against reference documents.

    validation_type controls what the model focuses on:
      completeness   — are all required sections present?
      conciseness    — is anything redundant or padded?
      language_quality — is the language clear and unambiguous?
      gaps           — what is missing vs the reference documents?
    """
    chunk_ids = [c["id"] for c in chunks]
    cache_key = f"validate:{validation_type}:{sow_text[:80]}"  # ← include type in key

    cached = await get_cached_llm_response(trade, sector, cache_key, chunk_ids)
    if cached:
        return cached, _make_citations(chunks)

    backend = "OpenAI" if _use_openai() else f"Ollama ({settings.OLLAMA_GEN_MODEL})"
    logger.info("Validating SOW with %s | type=%s", backend, validation_type)

    # Get the focus instruction for this validation type
    # Falls back to completeness if an unknown type is passed
    focus = _VALIDATION_FOCUS.get(validation_type, _VALIDATION_FOCUS["completeness"])

    context  = _format_context(chunks)
    user_msg = (
        f"Trade: {trade}\n"
        f"Market Sector: {sector}\n"
        f"Validation focus: {focus}\n\n"   # ← injected here
        f"SOW DRAFT TO VALIDATE:\n\n{sow_text}\n\n"
        f"REFERENCE CONTEXT FROM HISTORICAL DOCUMENTS:\n\n{context}\n\n"
        f"Review the SOW draft with the stated focus. "
        f"Return ONLY valid JSON, no markdown, no extra text."
    )

    text, _, _ = await _generate(_SOW_VALIDATION_PROMPT, user_msg)

    clean = text.strip()
    for fence in ["```json", "```JSON", "```"]:
        if clean.startswith(fence):
            clean = clean[len(fence):]
            break
    clean = clean.rstrip("```").strip()

    try:
        json.loads(clean)
    except json.JSONDecodeError:
        logger.warning("Model returned non-JSON — using plain text as summary")
        clean = json.dumps({
            "overall_quality_score": 0.5,
            "summary": text.strip(),
            "findings": [],
        })

    await set_cached_llm_response(trade, sector, cache_key, chunk_ids, clean)
    return clean, _make_citations(chunks)

async def close() -> None:
    await _http.aclose()