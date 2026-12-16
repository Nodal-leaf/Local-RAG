from pathlib import Path
import tempfile

import chromadb
import fitz
import ocrmypdf
import ollama
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

EMBED_MODEL = "bge-m3"
GEN_MODEL = "qwen3:1.7b"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CHUNK_WORDS = 300
OVERLAP = 50

_col = chromadb.PersistentClient(path="./db").get_or_create_collection(
    "docs", metadata={"embed_model": EMBED_MODEL}
)
if _col.metadata["embed_model"] != EMBED_MODEL:
    raise SystemExit("Embedding model changed. Re-ingest all PDFs or restore the original model.")

_reranker = CrossEncoder(RERANK_MODEL)


def read_pages(path: Path) -> list[str]:
    with fitz.open(path) as doc:
        return [page.get_text() for page in doc]


def read_pdf(path: Path) -> list[str]:
    pages = read_pages(path)
    if sum(len(p.strip()) for p in pages) >= 100:
        return pages
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ocr.pdf"
        ocrmypdf.ocr(path, out, language="eng", skip_text=True)
        return read_pages(out)


def chunk_pages(pages: list[str]) -> list[tuple[int, str]]:
    chunks = []
    for page_no, text in enumerate(pages, start=1):
        words = text.split()
        for start in range(0, len(words), CHUNK_WORDS - OVERLAP):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            chunks.append((page_no, piece))
    return chunks


def delete(name: str) -> None:
    _col.delete(where={"pdf": name})


def ingest(path: Path) -> int:
    delete(path.name)
    chunks = chunk_pages(read_pdf(path))
    if not chunks:
        raise ValueError(f"No text found in {path.name}")
    vectors = ollama.embed(model=EMBED_MODEL, input=[c for _, c in chunks])["embeddings"]
    _col.add(
        ids=[f"{path.name}:{i}" for i in range(len(chunks))],
        documents=[c for _, c in chunks],
        embeddings=vectors,
        metadatas=[{"pdf": path.name, "page": p} for p, _ in chunks],
    )
    return len(chunks)


def list_pdfs() -> list[str]:
    return sorted({m["pdf"] for m in _col.get(include=["metadatas"])["metadatas"]})


def search(question: str, pdfs: list[str], top_k: int = 20, keep: int = 4) -> list[tuple[str, dict]]:
    where = {"pdf": {"$in": pdfs}}
    everything = _col.get(where=where, include=["documents", "metadatas"])
    if not everything["ids"]:
        return []
    ids, docs, metas = everything["ids"], everything["documents"], everything["metadatas"]
    lookup = {i: (d, m) for i, d, m in zip(ids, docs, metas)}

    qvec = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]
    vector_ids = _col.query(
        query_embeddings=[qvec], n_results=min(top_k, len(ids)), where=where
    )["ids"][0]

    bm25 = BM25Okapi([d.lower().split() for d in docs])
    scores = bm25.get_scores(question.lower().split())
    keyword_ids = [ids[i] for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]]

    candidates = list(set(vector_ids) | set(keyword_ids))
    rerank_scores = _reranker.predict([(question, lookup[i][0]) for i in candidates])
    best = sorted(zip(rerank_scores, candidates), reverse=True)[:keep]
    return [lookup[i] for _, i in best]


def answer(question: str, pdfs: list[str]) -> tuple[str, list[dict]]:
    if not pdfs:
        return "Select at least one PDF.", []
    hits = search(question, pdfs)
    if not hits:
        return "No text found in the selected PDFs.", []
    context = "\n\n".join(f"[{m['pdf']} p.{m['page']}]\n{d}" for d, m in hits)
    prompt = (
        "Answer using only the context. Cite sources like [file p.N]. "
        "If the context lacks the answer, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    reply = ollama.chat(model=GEN_MODEL, messages=[{"role": "user", "content": prompt}])
    chunks = [{"text": text, "pdf": metadata["pdf"], "page": metadata["page"]}
              for text, metadata in hits]
    return reply["message"]["content"], chunks
