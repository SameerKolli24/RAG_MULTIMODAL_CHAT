# ragkit/ingest.py
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple, Dict, Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings
from .logging_utils import jlog

__all__ = ["load_and_split_documents"]

# ---------- helpers ----------

def _iter_source_files(data_dir: str):
    exts = {".pdf", ".pptx", ".xlsx"}  # case-insensitive
    for p in sorted(Path(data_dir).iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            yield p

_IMAGE_TOKENS = ("image", "figure", "graphic", "diagram", "picture", "plot", "chart")

def _meta_to_dict(meta: Any) -> Dict[str, Any]:
    """Normalize Unstructured's ElementMetadata (or anything) to a plain dict."""
    if meta is None:
        return {}
    try:
        if hasattr(meta, "to_dict"):
            return dict(meta.to_dict() or {})
        if isinstance(meta, dict):
            return dict(meta)
        # last resort: try __dict__
        return dict(getattr(meta, "__dict__", {}) or {})
    except Exception:
        return {}

def _is_image_like_from_meta(meta: Dict[str, Any]) -> bool:
    cat = (meta.get("category") or meta.get("type") or "").lower()
    return any(tok in cat for tok in _IMAGE_TOKENS) or bool(meta.get("image_path"))

def _materialize_image_from_meta(meta: Dict[str, Any], out_dir: str, idx: int) -> Dict[str, Any] | None:
    """
    Create an image record if unstructured provided a saved image path or raw bytes.
    (With strategy='fast', this is rarely populated; we mostly rely on raster fallback.)
    """
    os.makedirs(out_dir, exist_ok=True)

    src_file = meta.get("source_file")
    page = meta.get("page")
    img_path = meta.get("image_path")

    if img_path and os.path.exists(img_path):
        return {
            "source_file": src_file,
            "page": page,
            "page_or_index": page if isinstance(page, int) else idx,
            "path": img_path,
            "width": meta.get("image_width"),
            "height": meta.get("image_height"),
            "category": meta.get("category") or "image",
        }

    # Some pipelines might stash raw bytes; if so, write them
    raw = meta.get("image_bytes")
    if raw:
        fname = f"{Path(src_file).stem}_p{page or 0}.png"
        out = Path(out_dir) / fname
        try:
            with open(out, "wb") as f:
                f.write(raw if isinstance(raw, (bytes, bytearray)) else raw.encode("latin1"))
            return {
                "source_file": src_file,
                "page": page,
                "page_or_index": page if isinstance(page, int) else idx,
                "path": str(out),
                "width": meta.get("image_width"),
                "height": meta.get("image_height"),
                "category": meta.get("category") or "image",
            }
        except Exception as e:
            jlog("image_write_error", file=src_file, err=str(e))
    return None

def _rasterize_pdf_pages(pdf_path: str, out_dir: str, dpi: int = 150) -> List[dict]:
    """
    Fallback: render each page to PNG (works for vector-only PDFs).
    Requires PyMuPDF (fitz). Activated when needed.
    """
    try:
        import fitz  # PyMuPDF
    except Exception:
        jlog("raster_fallback_unavailable", file=os.path.basename(pdf_path))
        return []

    os.makedirs(out_dir, exist_ok=True)
    docs = []
    with fitz.open(pdf_path) as doc:
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        for i, page in enumerate(doc):
            pix = page.get_pixmap(matrix=mat, alpha=False)
            # Deterministic filename for cache stability between runs:
            fname = f"{Path(pdf_path).stem}_p{i}.png"
            out = Path(out_dir) / fname
            pix.save(str(out))
            docs.append({
                "source_file": os.path.basename(pdf_path),
                "page": i,
                "page_or_index": i,
                "path": str(out),
                "width": pix.width,
                "height": pix.height,
                "category": "rasterized_page",
            })
    jlog("raster_fallback_done", file=os.path.basename(pdf_path), pages=len(docs), dpi=dpi)
    return docs

def _partition_pdf_fast(pdf_path: str):
    """Use Unstructured with strategy='fast' to avoid HF model downloads."""
    try:
        from unstructured.partition.pdf import partition_pdf
    except Exception:
        return []
    try:
        elements = partition_pdf(
            filename=pdf_path,
            strategy="fast",               # <— cheap pipeline, no yolo_x layout model
            infer_table_structure=False,
            include_page_breaks=False,
            languages=list(getattr(settings, "unstructured_langs", []) or []),
            extract_images_in_pdf=False,   # we'll rasterize pages separately
        )
        return elements or []
    except Exception as e:
        jlog("unstructured_pdf_error", file=os.path.basename(pdf_path), err=str(e))
        return []

# ---------- main ----------

def load_and_split_documents() -> Tuple[List[Document], List[dict]]:
    files = list(_iter_source_files(settings.data_dir))
    jlog("ingest_files", files=[p.name for p in files])

    text_docs: List[Document] = []
    image_docs: List[dict] = []

    # 1) Load PDFs via Unstructured 'fast' to get text elements
    all_elements = []
    for p in files:
        if p.suffix.lower() == ".pdf":
            els = _partition_pdf_fast(str(p))
            for el in els:
                md = _meta_to_dict(getattr(el, "metadata", None))
                # normalize filename + page
                md["source_file"] = p.name
                page_num = md.get("page_number", md.get("page"))
                md["page"] = page_num if isinstance(page_num, int) else None
                # stash our merged dict without mutating Element.metadata
                setattr(el, "_rag_md", md)
            all_elements.extend(els)
        else:
            # TODO: add PPTX/XLSX if needed with appropriate partitioners
            pass

    # 2) Separate text & any image-like elements Unstructured might have emitted
    for el in all_elements:
        md = getattr(el, "_rag_md", _meta_to_dict(getattr(el, "metadata", None)))
        if _is_image_like_from_meta(md):
            rec = _materialize_image_from_meta(md, out_dir=settings.img_dir, idx=len(image_docs))
            if rec:
                # size filter
                w = rec.get("width") or 0
                h = rec.get("height") or 0
                if not w or not h or (w * h) >= int(settings.min_pixels):
                    image_docs.append(rec)
        else:
            content = str(el).strip()
            if content:
                text_docs.append(Document(page_content=content, metadata=md))

    # 3) Raster fallback: ensure page images exist (for figures/visual QA)
    counts_by_file: Dict[str, int] = {}
    for rec in image_docs:
        counts_by_file[rec["source_file"]] = counts_by_file.get(rec["source_file"], 0) + 1

    for p in files:
        if p.suffix.lower() != ".pdf":
            continue
        name = p.name
        if counts_by_file.get(name, 0) == 0 and getattr(settings, "enable_ocr", True):
            jlog("raster_fallback_start", file=name)
            rasters = _rasterize_pdf_pages(str(p), settings.img_dir, dpi=int(os.getenv("RASTER_DPI", "150")))
            for r in rasters:
                w = r.get("width") or 0
                h = r.get("height") or 0
                if not w or not h or (w * h) >= int(settings.min_pixels):
                    image_docs.append(r)

    # 4) Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    text_chunks = splitter.split_documents(text_docs)

    jlog("ingest_done", text_chunks=len(text_chunks), images=len(image_docs), loader="new")
    return text_chunks, image_docs
