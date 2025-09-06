# ragkit/vision.py
from __future__ import annotations

import base64
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Any, Iterable, Optional

from .config import settings
from .logging_utils import jlog

# ---------- config ----------

# Where we persist image summaries so we don't redo work each run
_CACHE_DIR = Path(settings.data_dir) / "_image_summaries_cache"
_CACHE_FILE = _CACHE_DIR / "img_summaries.json"

# Prompt used for every image
PROMPT = (
    "Describe this image succinctly. "
    "If it contains a chart or table, include: type, axes/units, key labels, and the main trend or delta. "
    "If it is a slide or figure, capture the headline, any visible metrics, and the takeaway. "
    "Avoid speculation; stick to what is visible."
)

# Model to use for image summaries
_VISION_MODEL = getattr(settings, "vision_model", None) or getattr(settings, "llm", None) or "gpt-4o-mini"

# Max attempts per API call when rate-limited or transient failure
_MAX_RETRIES = 6

# ---------- cache helpers ----------

def _load_cache() -> Dict[str, Dict[str, Any]]:
    """Load existing cache mapping key -> summary record."""
    try:
        if _CACHE_FILE.exists():
            with _CACHE_FILE.open("r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
    except Exception as e:
        jlog("image_cache_load_error", err=str(e))
    return {}

def _save_cache(cache: Dict[str, Dict[str, Any]]) -> None:
    """Windows-safe atomic write with retries."""
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _CACHE_DIR / "img_summaries.tmp"
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        # Try atomically replacing the target with a couple retries for Windows AV locks
        for attempt in range(3):
            try:
                os.replace(tmp, _CACHE_FILE)
                return
            except PermissionError:
                time.sleep(0.15 * (attempt + 1))
        # last resort: remove then replace
        try:
            if _CACHE_FILE.exists():
                _CACHE_FILE.unlink()
            os.replace(tmp, _CACHE_FILE)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    except Exception as e:
        jlog("image_cache_save_error", err=str(e))

def _cache_key(rec: Dict[str, Any]) -> str:
    """
    Stable key so the same page in the same file is recognized across runs,
    even if the rasterized image filename changes.
    """
    sf = rec.get("source_file")
    page = rec.get("page")
    if sf is not None and page is not None:
        return f"{sf}#{page}"
    # Fallback to absolute path
    return str(Path(rec.get("path", "")).resolve())

# ---------- openai client ----------

def _get_openai_client():
    # Uses the official OpenAI SDK (v1.x). API key can come from env.
    try:
        from openai import OpenAI  # type: ignore
    except Exception as e:
        raise RuntimeError("openai package not installed") from e
    return OpenAI()

def _encode_image_as_data_url(path: str) -> str:
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    # best-effort: detect simple extension
    ext = Path(path).suffix.lower().lstrip(".")
    mime = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
        "gif": "image/gif",
        "bmp": "image/bmp",
        "tiff": "image/tiff",
    }.get(ext, "application/octet-stream")
    return f"data:{mime};base64,{b64}"

def _call_openai_vision(file_path: str, prompt: str, model: str) -> str:
    """
    Calls OpenAI Chat Completions with a multimodal message:
    proper role/content + image_url with a data: URL (base64).
    Includes backoff for 429 / transient errors.
    """
    client = _get_openai_client()
    data_url = _encode_image_as_data_url(file_path)

    # Build the message in the format the API expects
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
    }]

    delay = 0.25
    for attempt in range(_MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            # naive classification for rate limits / transient issues
            msg = str(e).lower()
            if "rate limit" in msg or "429" in msg or "timeout" in msg or "temporarily" in msg:
                jlog("image_summary_retry", path=file_path, attempt=attempt + 1, err=str(e))
                time.sleep(delay + random.random() * 0.2)
                delay = min(delay * 2, 4.0)
                continue
            # hard failure
            raise

# ---------- main batching ----------

def batch_summarize_images(
    image_records: Iterable[Dict[str, Any]],
    prompt: Optional[str] = None,
    model: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Given a list of image records (with at least 'path', 'source_file', 'page'),
    return a list of dicts containing path, summary, and metadata.
    Skips images that are already cached using a stable cache key.
    """
    records = list(image_records)
    total = len(records)
    if total == 0:
        jlog("image_summaries_done", processed=0, total=0, cached=0)
        return []

    _prompt = prompt or PROMPT
    _model = model or _VISION_MODEL

    cache = _load_cache()
    out: List[Dict[str, Any]] = []

    processed = 0
    cached = 0

    for i, rec in enumerate(records, start=1):
        # ensure fields present
        path = rec.get("path")
        if not path or not os.path.exists(path):
            jlog("image_missing", path=str(path))
            continue

        key = _cache_key(rec)
        if key in cache:
            cached += 1
            summary = cache[key].get("summary", "") or ""
            out.append({
                **rec,
                "summary": summary,
            })
            continue

        # progress print (safe; keeps your prior UX)
        try:
            print(f"[{i}/{total}] Summarizing: {Path(path).name}")
        except Exception:
            pass

        try:
            summary_text = _call_openai_vision(path, _prompt, _model)
            processed += 1

            record = {
                **rec,
                "summary": summary_text,
            }
            out.append(record)

            # write-through cache entry
            cache[key] = {
                "summary": summary_text,
                "path": rec.get("path"),
                "source_file": rec.get("source_file"),
                "page": rec.get("page"),
                "page_or_index": rec.get("page_or_index"),
                "category": rec.get("category"),
                "width": rec.get("width"),
                "height": rec.get("height"),
            }

            # Persist every N items to avoid large loss on interruption
            if processed % 8 == 0:
                _save_cache(cache)

        except Exception as e:
            jlog("image_summary_error", path=path, err=str(e))
            # keep going

    # final save
    _save_cache(cache)
    jlog("image_summaries_done", processed=processed, total=total, cached=cached)
    return out
