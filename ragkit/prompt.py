# ragkit/prompt.py
import os
from typing import List
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

def format_retrieved_docs(docs: List[Document]) -> str:
    lines = []
    for doc in docs:
        meta = doc.metadata or {}
        src = os.path.basename(meta.get("source_file","") or "")
        if meta.get("is_image_summary"):
            page = meta.get("page_or_index","NA")
            lines.append(f"--- Image Summary (file: {src}, page/index: {page}) ---")
        else:
            page = meta.get("page","NA")
            lines.append(f"--- Text Chunk (file: {src}, page: {page}) ---")
        lines.append((doc.page_content or "").strip())
    return "\n".join(lines)

def make_prompt():
    return ChatPromptTemplate.from_template(
        """You are an expert assistant for question-answering tasks.
Answer the question based *only* on the following context (text chunks + image summaries).
Cite file names and page/index where helpful. If the context does not contain the answer, say so clearly.

CONTEXT:
{context}

QUESTION:
{question}

FINAL ANSWER:"""
    )
