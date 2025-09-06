# ragkit/retrieval.py
import os
from collections import defaultdict
from typing import List, Iterable, Tuple
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from .config import settings
from .logging_utils import jlog


#KEYWORDS = ("synthetic data", "differential privacy", "echo chamber", "model collapse")
KEYWORD_BONUS = 1.15  # 15% bump if chunk contains any keyword

def build_bm25(text_chunks: List[Document]) -> BM25Retriever:
    bm25 = BM25Retriever.from_documents(text_chunks)
    bm25.k = settings.top_k_bm25
    return bm25

def _doc_key(d: Document):
    m = d.metadata or {}
    return m.get(settings.id_key) or (m.get("source_file"), m.get("page"), (d.page_content or "")[:80])

def _bm25_query(bm25: BM25Retriever, query: str, k: int) -> List[Document]:
    """Use new .invoke API; fallback to .get_relevant_documents for older versions."""
    try:
        docs = bm25.invoke(query)
        return docs[:k]
    except Exception:
        # Deprecated path (kept to avoid crashes on older installs)
        return bm25.get_relevant_documents(query)[:k]

def rrf_fused_retrieve(query: str, mvretriever, bm25: BM25Retriever) -> List[Document]:
    """
    Hybrid retrieval with RRF (dense + BM25) plus:
      - data-driven term bonus from the query itself (phrases/bigrams/unigrams)
      - image-summary bonus when the query asks for visuals
      - header→neighbor expansion: if a header-like chunk is retrieved, also pull 1–2 nearby body chunks
    """
    import re
    from collections import defaultdict

    # ----- helpers -----
    STOP = {
        "the","a","an","and","or","but","if","then","than","for","to","of","in","on","at","by","from","with",
        "about","as","into","like","through","after","over","between","out","against","during","without","before",
        "under","around","among","is","are","was","were","be","been","being","it","its","this","that","these",
        "those","we","you","they","he","she","them","his","her","their","our","my","your","me","i",
    }

    def _extract_terms(q: str) -> list[str]:
        ql = q.lower()
        quoted = [m.group(1) or m.group(2) for m in re.finditer(r'"([^"]+)"|\'([^\']+)\'', ql)]
        tokens = re.findall(r"[a-z0-9%\.<>_=+\-/]+", ql)
        hyphen_phrases = [t.replace("-", " ") for t in tokens if "-" in t and len(t) > 2]
        uni = []
        for t in tokens:
            tt = t.strip("-_/")
            if not tt or tt in STOP:
                continue
            if len(tt) >= 3 or any(ch in tt for ch in "%<>="):
                uni.append(tt)
        bigrams = [" ".join(pair) for pair in zip(uni, uni[1:]) if all(pair)]
        seen, terms = set(), []
        for lst in (quoted + hyphen_phrases, bigrams, uni):
            for t in lst:
                t = t.strip()
                if t and t not in seen:
                    seen.add(t); terms.append(t)
        return terms

    def _term_bonus(text: str, terms: list[str]) -> float:
        if not terms or not text:
            return 1.0
        tl = text.lower()
        score = 0.0
        for t in terms:
            if t in tl:
                score += (2.0 if " " in t else 1.0)  # phrases weigh 2x
        return 1.0 + min(score * 0.04, 0.30)  # cap at +30%

    def _is_header_like(doc) -> bool:
        txt = (doc.page_content or "").strip()
        if not txt:
            return False
        # very short, title-cased/all-caps → likely a header
        words = re.findall(r"[A-Za-z][A-Za-z'-]*", txt)
        if len(txt) <= 80 and len(words) <= 10 and words:
            tc = sum(1 for w in words if w[0].isupper())
            ac = sum(1 for w in words if w.isupper())
            if tc / len(words) >= 0.6 or ac / len(words) >= 0.6:
                return True
        cat = (doc.metadata or {}).get("category", "").lower()
        return ("header" in cat) or ("title" in cat) or ("section" in cat)

    def _same_file(d1, d2) -> bool:
        return (d1.metadata or {}).get("source_file") == (d2.metadata or {}).get("source_file")

    def _near_page(d, cand, delta=1) -> bool:
        p = (d.metadata or {}).get("page"); cp = (cand.metadata or {}).get("page")
        return isinstance(p, int) and isinstance(cp, int) and abs(cp - p) <= delta

    # ----- main retrieval -----
    dense = mvretriever.vectorstore.similarity_search(query, k=settings.top_k_dense)
    kw_docs = _bm25_query(bm25, query, settings.top_k_bm25)

    scores = defaultdict(float); pools: dict = {}
    for i, d in enumerate(dense):
        k = _doc_key(d); scores[k] += 1.0 / (settings.rrf_k + i + 1); pools[k] = d
    for i, d in enumerate(kw_docs):
        k = _doc_key(d); scores[k] += 1.0 / (settings.rrf_k + i + 1); pools[k] = pools.get(k, d)

    # query-term bonus (generalized)
    TERMS = _extract_terms(query)
    for key, doc in pools.items():
        scores[key] *= _term_bonus(doc.page_content or "", TERMS)

    # image intent bonus
    if any(t in query.lower() for t in ("figure","chart","graph","plot","diagram","slide","table","caption","image","panel","map")):
        IMAGE_BONUS = 1.10
        for key, doc in pools.items():
            if (doc.metadata or {}).get("is_image_summary"):
                scores[key] *= IMAGE_BONUS

    # order by fused score
    ordered = [pools[k] for k, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

    # map children → parents, with header→neighbor expansion
    parents, seen = [], set()
    for d in ordered:
        pid = (d.metadata or {}).get(settings.id_key)
        parent = mvretriever.docstore.mget([pid])[0] if pid else None
        p = parent or d
        key = _doc_key(p)
        if key in seen:
            continue
        seen.add(key); parents.append(p)

        # If this looks like a header, try to add up to 2 nearby body chunks (same file, ±1 page)
        if _is_header_like(p):
            added = 0
            for cand in ordered:
                if added >= 2:
                    break
                if cand is d:
                    continue
                qid = (cand.metadata or {}).get(settings.id_key)
                qparent = mvretriever.docstore.mget([qid])[0] if qid else None
                q = qparent or cand
                qkey = _doc_key(q)
                if qkey in seen:
                    continue
                if _same_file(p, q) and _near_page(p, q, delta=1) and not _is_header_like(q):
                    seen.add(qkey); parents.append(q); added += 1

        if len(parents) >= settings.max_parents:
            break

    jlog("retrieve", dense=len(dense), bm25=len(kw_docs), parents=len(parents))
    return parents




def debug_retrieval(query: str, mvretriever, bm25: BM25Retriever, k_dense: int = 6, k_bm25: int = 6) -> None:
    try:
        dense_scored: Iterable[Tuple[Document, float]] = mvretriever.vectorstore.similarity_search_with_score(query, k=k_dense)
    except Exception:
        dense = mvretriever.vectorstore.similarity_search(query, k=k_dense)
        dense_scored = [(d, float("nan")) for d in dense]

    kw_docs = _bm25_query(bm25, query, k_bm25)

    print("\n[DENSE] top hits")
    for d, score in dense_scored:
        m = d.metadata or {}
        print(f" - {os.path.basename(m.get('source_file','') or '')} p{m.get('page')}  score={score if score==score else 'NA'}")

    print("\n[BM25] top hits")
    for d in kw_docs:
        m = d.metadata or {}
        print(f" - {os.path.basename(m.get('source_file','') or '')} p{m.get('page')}  score={m.get('score','NA')}")
