# ragkit/indexer.py
import os, uuid, shutil
from typing import List, Tuple
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.storage import InMemoryStore
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain_core.documents import Document

from .config import settings
from .logging_utils import jlog

def _batched(iterable, batch_size: int):
    batch = []
    for x in iterable:
        batch.append(x)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

def build_or_load_faiss_incremental(
    text_chunks: List[Document],
    embeddings: OpenAIEmbeddings,
    rebuild: bool = False,
) -> FAISS:
    if rebuild and os.path.exists(settings.index_dir):
        shutil.rmtree(settings.index_dir, ignore_errors=True)

    if os.path.exists(settings.index_dir) and not rebuild:
        try:
            return FAISS.load_local(settings.index_dir, embeddings, allow_dangerous_deserialization=True)
        except Exception:
            pass

    batch_size = max(8, int(settings.embed_batch_size))
    chunks_iter = iter(text_chunks)
    first_batch = []
    try:
        for _ in range(batch_size):
            first_batch.append(next(chunks_iter))
    except StopIteration:
        pass

    vs = FAISS.from_documents(first_batch, embeddings) if first_batch else FAISS.from_documents([], embeddings)

    added = len(first_batch)
    for batch in _batched(chunks_iter, batch_size):
        vs.add_documents(batch)
        added += len(batch)
        jlog("faiss_added_batch", total=added)

    vs.save_local(settings.index_dir)
    jlog("faiss_build_done", total=added)
    return vs

def create_multi_vector_retriever(
    text_chunks: List[Document],
    image_docs: list[dict],
    image_summaries: list[str],
    rebuild: bool = False,
) -> Tuple[MultiVectorRetriever, FAISS]:
    id_key = settings.id_key
    parent_store = InMemoryStore()

    for d in text_chunks:
        d.metadata[id_key] = str(uuid.uuid4())

    embeddings = OpenAIEmbeddings(
        model=settings.model_embed,
        max_retries=settings.embed_max_retries,
        request_timeout=settings.embed_timeout_sec,
    )

    vectorstore = build_or_load_faiss_incremental(text_chunks, embeddings, rebuild=rebuild)
    parent_store.mset([(d.metadata[id_key], d) for d in text_chunks])

    # ⤵️ fold OCR into image summaries (improves caption recall)
    # Create summary Documents for images (OCR folded in)
    summary_docs: List[Document] = []
    for img, summ in zip(image_docs, image_summaries):
        if not summ:
            continue
        ocr = (img.get("ocr_text") or "").strip()
        content = summ if not ocr else f"{summ}\n\n[OCR]\n{ocr}"
        doc = Document(page_content=content, metadata={**img, "is_image_summary": True})
        doc.metadata[id_key] = str(uuid.uuid4())
        summary_docs.append(doc)

    # ✅ Only add summaries to FAISS when we rebuild (manifest changed or --rebuild-index)
    if rebuild and summary_docs:
        parent_store.mset([(d.metadata[id_key], d) for d in summary_docs])
        batch_size = max(8, int(settings.embed_batch_size))
        added = 0
        for batch in _batched(summary_docs, batch_size):
            vectorstore.add_documents(batch)
            added += len(batch)
        vectorstore.save_local(settings.index_dir)
        jlog("faiss_add_image_summaries", total=added)
    else:
        # still put into docstore so parents resolve (they were already embedded previously)
        if summary_docs:
            parent_store.mset([(d.metadata[id_key], d) for d in summary_docs])

    retriever = MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=parent_store,
        id_key=id_key,
        search_kwargs={"k": settings.top_k_dense},
    )
    jlog("index_ready", dense_k=settings.top_k_dense, bm25_k=settings.top_k_bm25,
         parents=len(text_chunks)+len(summary_docs))
    return retriever, vectorstoreexit
