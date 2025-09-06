# ragkit/app_runtime.py
import argparse
import os
import time
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain.storage import InMemoryStore
from langchain_community.retrievers import BM25Retriever

from .config import settings
from .logging_utils import jlog
from .ingest import load_and_split_documents
from .vision import batch_summarize_images
from .retrieval import rrf_fused_retrieve


# ---------- helpers ----------

def _format_docs_for_prompt(docs: List[Document]) -> str:
    out = []
    for d in docs:
        meta = d.metadata or {}
        src = os.path.basename(meta.get("source_file", "")) if meta.get("source_file") else ""
        page = meta.get("page")
        p_or_i = meta.get("page_or_index", page)
        if meta.get("is_image_summary"):
            out.append(
                f"--- Image Summary (file: {src}, page/index: {p_or_i}) ---\n{d.page_content}"
            )
        else:
            out.append(
                f"--- Text Chunk (file: {src}, page: {page}) ---\n{d.page_content}"
            )
    return "\n".join(out)


def _as_image_summary_docs(items: List[object]) -> List[Document]:
    """
    Coerce the results from vision.batch_summarize_images (which return dicts)
    into LangChain Documents suitable for indexing.
    """
    docs: List[Document] = []
    for it in items:
        if isinstance(it, Document):
            # ensure the flag is set so formatter recognizes it
            it.metadata = (it.metadata or {})
            it.metadata["is_image_summary"] = True
            docs.append(it)
            continue

        if isinstance(it, dict):
            content = str(
                it.get("summary")
                or it.get("caption")
                or it.get("text")
                or ""
            ).strip()
            if not content:
                continue
            md = {
                "source_file": it.get("source_file"),
                "page": it.get("page"),
                "page_or_index": it.get("page_or_index"),
                "is_image_summary": True,
            }
            docs.append(Document(page_content=content, metadata=md))
    return docs


def _build_indices(
    text_chunks: List[Document],
    image_summary_docs: List[Document],
) -> Tuple[MultiVectorRetriever, BM25Retriever]:
    """
    Build FAISS + MultiVectorRetriever + BM25 over parents.
    Works even if one source is empty.
    """
    embed_model = getattr(settings, "embedding_model", "text-embedding-3-large")
    embeddings = OpenAIEmbeddings(model=embed_model)

    id_key = settings.id_key
    store = InMemoryStore()

    # assign stable ids
    import uuid

    def _attach_id(doc: Document):
        if doc.metadata is None:
            doc.metadata = {}
        if id_key not in doc.metadata:
            doc.metadata[id_key] = str(uuid.uuid4())
        return doc

    text_parents = [_attach_id(d) for d in text_chunks]
    img_parents = [_attach_id(d) for d in image_summary_docs]
    parents = text_parents + img_parents

    if not parents:
        raise RuntimeError("No documents were ingested (text and image summaries are empty).")

    # vectorstore
    if text_parents:
        vectorstore = FAISS.from_documents(text_parents, embeddings)
        if img_parents:
            vectorstore.add_documents(img_parents)
    else:
        vectorstore = FAISS.from_documents(img_parents, embeddings)

    # multi-vector retriever backed by parent docstore
    retriever = MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=store,
        id_key=id_key,
    )
    retriever.docstore.mset([(d.metadata[id_key], d) for d in parents])

    # BM25 over parents
    t0 = time.time()
    bm25 = BM25Retriever.from_documents(parents)
    jlog("timing", name="bm25", seconds=round(time.time() - t0, 3))

    jlog(
        "index_ready",
        dense_k=settings.top_k_dense,
        bm25_k=settings.top_k_bm25,
        parents=len(parents),
    )
    return retriever, bm25


def _answer(
    question: str,
    mvretriever: MultiVectorRetriever,
    bm25: BM25Retriever,
    model_name: str | None = None,
) -> str:
    """Retrieve with RRF, format context, answer with ChatOpenAI."""
    t0 = time.time()
    parents = rrf_fused_retrieve(question, mvretriever, bm25)
    ctx = _format_docs_for_prompt(parents)

    qa_model = model_name or getattr(settings, "qa_model", "gpt-4o-mini")
    llm = ChatOpenAI(model=qa_model, temperature=0)

    prompt = f"""
You are an expert assistant for question-answering tasks.
Answer the question based *only* on the provided context. If it is not there, say so.

CONTEXT:
{ctx}

QUESTION:
{question}

ANSWER:
""".strip()

    resp = llm.invoke(prompt)
    jlog("timing", name="qa", seconds=round(time.time() - t0, 3))
    return getattr(resp, "content", "").strip()


def _debug_dump(query: str, mvretriever: MultiVectorRetriever, bm25: BM25Retriever, k: int = 6):
    """Simple dense/BM25 dump for a one-shot debug."""
    print(f"[debug] query: {query}")
    try:
        dense = mvretriever.vectorstore.similarity_search_with_score(
            query, k=settings.top_k_dense
        )
    except Exception:
        dense = [
            (d, None)
            for d in mvretriever.vectorstore.similarity_search(
                query, k=settings.top_k_dense
            )
        ]

    print("\n[DENSE] top hits")
    for d, score in dense[:k]:
        meta = d.metadata or {}
        print(f" - {meta.get('source_file','?')} p{meta.get('page')}  score={score if score is not None else 'NA'}")

    kw = bm25.get_relevant_documents(query)[: settings.top_k_bm25]
    print("\n[BM25] top hits")
    for d in kw[:k]:
        meta = d.metadata or {}
        print(f" - {meta.get('source_file','?')} p{meta.get('page')}  score=NA")


# ---------- CLI ----------

def run_cli():
    parser = argparse.ArgumentParser(description="Multimodal RAG runtime")
    parser.add_argument("--port", type=int, default=8000, help="(optional) metrics port to log")
    parser.add_argument(
        "--debug-retrieval",
        type=str,
        default=None,
        help='Run a single retrieval debug for a query, then exit. Example: --debug-retrieval "What is mechanised convergence?"',
    )
    args = parser.parse_args()

    jlog("metrics_started", port=args.port)

    # 1) Ingest
    t0 = time.time()
    text_chunks, image_recs = load_and_split_documents()
    jlog("timing", name="ingest", seconds=round(time.time() - t0, 3))

    # 2) Summarize images (cached inside vision module)
    t1 = time.time()
    image_summaries_raw = batch_summarize_images(image_records=image_recs)
    image_summaries = _as_image_summary_docs(image_summaries_raw)  # <-- adapt dicts → Documents
    jlog("timing", name="summaries", seconds=round(time.time() - t1, 3))

    # 3) Build indices
    t2 = time.time()
    mvretriever, bm25 = _build_indices(text_chunks, image_summaries)
    jlog("timing", name="index", seconds=round(time.time() - t2, 3))

    # Debug one-off and exit
    if args.debug_retrieval:
        _debug_dump(args.debug_retrieval, mvretriever, bm25)
        return

    # 4) Interactive QA loop
    print("\nYour Multimodal RAG Assistant is ready! Type 'exit' to quit.")
    while True:
        try:
            user_query = input("Ask a question about your documents: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_query:
            continue
        if user_query.lower() in {"exit", "quit", "q"}:
            break

        try:
            answer = _answer(
                user_query,
                mvretriever,
                bm25,
                model_name=getattr(settings, "qa_model", "gpt-4o-mini"),
            )
            print("\nAssistant:\n", answer)
            print("-" * 80)
        except Exception as e:
            print(f"\nAssistant error: {e}\n")
            print("-" * 80)


if __name__ == "__main__":
    run_cli()
