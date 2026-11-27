"""N1: Cloudflare Workers AI (@cf/baai/bge-m3) vector encoding with L2 normalization & LRU cache."""

from __future__ import annotations

from collections import OrderedDict
from typing import List, NamedTuple, Optional
import numpy as np
import requests

from config import EMBEDDING_MODEL_NAME, setup_logging
from config.settings import CF_ACCOUNT_ID, CF_API_TOKEN, CF_WORKER_URL, INTERNAL_API_KEY

logger = setup_logging("N1.embedder")

_CACHE_MAX_SIZE = 2048
_EMBED_CACHE: "OrderedDict[str, List[float]]" = OrderedDict()


class CloudflareModelProxy(NamedTuple):
    model: str
    device: str


def get_model() -> Optional[CloudflareModelProxy]:
    """Return a lightweight proxy indicating Cloudflare Workers AI availability."""
    import os
    cf_worker = os.getenv("CF_WORKER_URL", CF_WORKER_URL).strip()
    cf_acc = os.getenv("CF_ACCOUNT_ID", CF_ACCOUNT_ID).strip()
    cf_tok = os.getenv("CF_API_TOKEN", CF_API_TOKEN).strip()

    if cf_worker or (cf_acc and cf_tok):
        return CloudflareModelProxy(
            model=EMBEDDING_MODEL_NAME,
            device="cloudflare-workers-ai",
        )
    logger.warning("N1 — Cloudflare Workers AI credentials (CF_WORKER_URL or CF_ACCOUNT_ID + CF_API_TOKEN) not configured yet.")
    return None


def _normalize_l2(vec: List[float]) -> List[float]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


def _call_cloudflare_bge_m3(texts: List[str]) -> List[List[float]]:
    """Call Cloudflare Workers AI (@cf/baai/bge-m3) either via deployed CF_WORKER_URL or direct REST API."""
    import os
    cf_worker = os.getenv("CF_WORKER_URL", CF_WORKER_URL).strip()
    cf_acc = os.getenv("CF_ACCOUNT_ID", CF_ACCOUNT_ID).strip()
    cf_tok = os.getenv("CF_API_TOKEN", CF_API_TOKEN).strip()
    internal_key = os.getenv("INTERNAL_API_KEY", INTERNAL_API_KEY).strip()

    model_id = EMBEDDING_MODEL_NAME if EMBEDDING_MODEL_NAME.startswith("@cf/") else "@cf/baai/bge-m3"

    if cf_worker:
        url = cf_worker
        headers = {"Content-Type": "application/json"}
        if internal_key:
            headers["X-Internal-Key"] = internal_key
        if cf_tok:
            headers["Authorization"] = f"Bearer {cf_tok}"
    elif cf_acc and cf_tok:
        url = f"https://api.cloudflare.com/client/v4/accounts/{cf_acc}/ai/run/{model_id}"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cf_tok}",
        }
    else:
        raise RuntimeError(
            "Missing Cloudflare Workers AI configuration. Set either CF_WORKER_URL or (CF_ACCOUNT_ID and CF_API_TOKEN) in .env"
        )

    # Cloudflare @cf/baai/bge-m3 accepts up to 100 strings per batch call
    BATCH_LIMIT = 64
    all_vectors: List[List[float]] = []

    for start in range(0, len(texts), BATCH_LIMIT):
        chunk = texts[start : start + BATCH_LIMIT]
        resp = requests.post(url, json={"text": chunk}, headers=headers, timeout=30)
        if resp.status_code != 200:
            logger.error("N1 — Cloudflare Workers AI error %s: %s", resp.status_code, resp.text[:400])
            raise RuntimeError(f"Cloudflare Workers AI HTTP {resp.status_code}: {resp.text[:300]}")

        body = resp.json()
        # Handle both direct Cloudflare API {"result": {"data": [...]}} and Worker {"data": [...]}
        result_obj = body.get("result", body) if isinstance(body, dict) else {}
        vectors = result_obj.get("data") if isinstance(result_obj, dict) else None

        if not vectors or len(vectors) != len(chunk):
            logger.error("N1 — Unexpected response shape from Cloudflare Workers AI: %s", str(body)[:400])
            raise RuntimeError("Invalid vector batch returned from Cloudflare Workers AI")

        for v in vectors:
            all_vectors.append(_normalize_l2(v))

    return all_vectors


def embed_strings(strings: List[str]) -> List[Optional[List[float]]]:
    """
    Converts strings into L2-normalized 1024-dim vectors using Cloudflare Workers AI (@cf/baai/bge-m3).
    Returns None for empty strings. Uses an in-memory LRU cache to avoid redundant network calls.
    """
    if not strings:
        return []

    output: List[Optional[List[float]]] = [None] * len(strings)
    missing_indices: List[int] = []
    missing_texts: List[str] = []

    # 1. Check LRU cache first
    for i, raw in enumerate(strings):
        if not raw or not raw.strip():
            continue
        cleaned = raw.strip()
        cached_vec = _EMBED_CACHE.get(cleaned)
        if cached_vec is not None:
            _EMBED_CACHE.move_to_end(cleaned)
            output[i] = cached_vec
        else:
            missing_indices.append(i)
            missing_texts.append(cleaned)

    if not missing_texts:
        logger.info("N1 — Cache Hit for all %d non-empty strings (0 Cloudflare calls)", sum(1 for x in output if x is not None))
        return output

    # 2. Deduplicate missing texts within the same batch
    unique_missing = list(dict.fromkeys(missing_texts))
    logger.info("N1 — Calling Cloudflare Workers AI (%s) for %d unique strings...", EMBEDDING_MODEL_NAME, len(unique_missing))

    fetched_vectors = _call_cloudflare_bge_m3(unique_missing)
    fetched_map = dict(zip(unique_missing, fetched_vectors))

    # 3. Populate cache & output
    for text_key, vec in fetched_map.items():
        _EMBED_CACHE[text_key] = vec
        if len(_EMBED_CACHE) > _CACHE_MAX_SIZE:
            _EMBED_CACHE.popitem(last=False)

    for idx, text_key in zip(missing_indices, missing_texts):
        output[idx] = fetched_map[text_key]

    return output
