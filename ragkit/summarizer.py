# ragkit/summarizer.py
import os, json, base64, time, threading, concurrent.futures
from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from .config import settings
from .logging_utils import jlog
from .retry_utils import safe_llm_invoke

def _one_image_summary_b64(image_path: str, vision: ChatOpenAI) -> str:
    try:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        return f"Could not open image: {e}"

    content = [
        {"type": "text", "text": "Describe this image in detail. If a chart, include axes and overall trend; if a diagram, explain what it shows."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]
    try:
        resp = safe_llm_invoke(vision, [HumanMessage(content=content)])
        return getattr(resp, "content", str(resp))
    except Exception as e:
        return f"Could not summarize this image: {e}"

def cached_summarize_image(img_doc: Dict[str, Any], vision: ChatOpenAI) -> str:
    h = img_doc.get("hash")
    if not h:
        from hashlib import sha1
        h = sha1(img_doc.get("path","").encode("utf-8")).hexdigest()
    cache_file = os.path.join(settings.cache_dir, f"{h}.json")

    if os.path.exists(cache_file):
        try:
            return json.loads(open(cache_file, "r", encoding="utf-8").read())["summary"]
        except Exception:
            pass

    summary = _one_image_summary_b64(img_doc["path"], vision)
    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump({"summary": summary}, f, ensure_ascii=False)
    except Exception:
        pass
    return summary

def summarize_images_with_progress(image_docs: List[Dict[str,Any]]) -> List[str]:
    """Return list of summaries aligned to image_docs ('' for any skipped)."""
    n_total = len(image_docs)
    if n_total == 0:
        return []

    # Apply optional cap (memory/cost guardrail)
    cap = settings.max_images_to_summarize
    to_process = list(range(n_total)) if cap is None else list(range(min(cap, n_total)))

    vision = ChatOpenAI(
        model=settings.model_vision,
        temperature=0,
        max_tokens=1024,
        max_retries=settings.llm_max_retries,
        timeout=settings.llm_timeout_sec,
    )

    qps = max(0.1, float(settings.vision_qps))
    sem = threading.Semaphore(settings.vision_workers)

    def job(idx: int):
        with sem:
            time.sleep(1.0 / qps)  # crude QPS throttle
            img = image_docs[idx]
            print(f"[{len(done)+1}/{len(to_process)}] Summarizing: {os.path.basename(img['path'])}")
            s = cached_summarize_image(img, vision)
            return idx, s

    out = [""] * n_total
    done = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=settings.vision_workers) as ex:
        futures = [ex.submit(job, i) for i in to_process]
        for fut in concurrent.futures.as_completed(futures):
            try:
                idx, summary = fut.result()
                out[idx] = summary
                done.append(idx)
            except Exception as e:
                jlog("vision_error", err=str(e))

    jlog("image_summaries_done", processed=len(done), total=n_total, capped=len(to_process) < n_total)
    return out
