"""
Stage 5 — Persistent CV index with ChromaDB (Workflow 2)
=======================================================
Indexing once and querying many times: every CV is enriched, embedded with
Azure OpenAI and stored in a local, persistent ChromaDB collection.
Each JD is then a query against that collection; the top-K CVs go to GPT.
CVs already in the collection (same filename + content hash) are not re-embedded.
"""

import hashlib
import os
import time
from typing import List

from stages.common import (AzureConfig, AzureToolkit, Doc, ProgressFn, StageInfo,
                           StageParam, StageResult, _noop_progress, analysis_row,
                           analyze_pair, enrich_cv_text, extract_cv_metadata)

CHROMA_DIR = os.path.join("data", "chroma_cv_index")
COLLECTION = "cv_index"

INFO = StageInfo(
    number=5,
    key="chromadb",
    name="Persistent CV index — ChromaDB",
    origin="Workflow 2: ChromaDB (persistent)",
    summary="Index all CVs once into a local persistent ChromaDB collection, then query it with "
            "each JD. Re-runs reuse the stored embeddings.",
    flow=["Upload CVs + JDs", "GPT metadata + enrich CVs", "Embed new CVs only",
          "Upsert into ChromaDB (on disk)", "Query collection with each JD",
          "GPT rubric analysis of top-K CVs"],
    improves="Index survives restarts; CVs are embedded once; metadata stored alongside vectors.",
    limitations="Local disk only — can't be shared across servers or users; no hybrid keyword + "
                "vector search; no managed scaling.",
    params=[
        StageParam("top_k", "CVs returned per JD", 5, "int", 1, 50),
        StageParam("reset", "Clear the collection before indexing", False, "bool"),
    ],
    tech=["Azure OpenAI GPT", "Azure OpenAI embeddings", "ChromaDB (persistent)"],
)


def _doc_id(doc: Doc) -> str:
    return hashlib.sha1((doc.name + "\0" + doc.text).encode("utf-8")).hexdigest()


def run(cfg: AzureConfig, cvs: List[Doc], jds: List[Doc], params: dict,
        progress: ProgressFn = _noop_progress) -> StageResult:
    import chromadb

    t0 = time.time()
    tk = AzureToolkit(cfg)
    top_k = int(params.get("top_k", 5))

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if params.get("reset"):
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    # Only embed CVs that are not stored yet
    ids = [_doc_id(c) for c in cvs]
    existing = set(col.get(ids=ids)["ids"]) if ids else set()
    new = [(i, c) for i, c in zip(ids, cvs) if i not in existing]

    for n, (doc_id, cv) in enumerate(new):
        progress(0.05 + 0.4 * n / max(1, len(new)), f"Indexing {cv.name}")
        meta = extract_cv_metadata(tk, cv.text)
        enriched = enrich_cv_text(cv.text, meta)
        col.upsert(ids=[doc_id], embeddings=tk.embed([enriched]).tolist(), documents=[enriched],
                   metadatas=[{"filename": cv.name, "candidate_name": meta["candidate_name"],
                               "experience_years": meta["experience_years"],
                               "qualification": meta["qualification"],
                               "skills": ", ".join(meta["skills"])[:2000]}])

    k = min(top_k, col.count())
    rows = []
    for jn, jd in enumerate(jds):
        progress(0.5 + 0.5 * jn / max(1, len(jds)), f"Querying with {jd.name}")
        res = col.query(query_embeddings=tk.embed([jd.text]).tolist(), n_results=k,
                        include=["documents", "metadatas", "distances"])
        for rank, (doc, meta, dist) in enumerate(
                zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), 1):
            analysis = analyze_pair(tk, doc, jd.text)
            if analysis["candidate_name"] == "Unknown":
                analysis["candidate_name"] = meta.get("candidate_name", "Unknown")
            rows.append(analysis_row(meta.get("filename", "?"), jd.name, analysis, rank,
                                     1.0 - float(dist),
                                     Experience_Years=meta.get("experience_years")))

    progress(1.0, "Done")
    return StageResult(
        rows=rows, elapsed_s=time.time() - t0, api_calls=dict(tk.calls),
        notes=[f"ChromaDB collection '{COLLECTION}' at {CHROMA_DIR}: {col.count()} CVs stored "
               f"({len(new)} newly embedded, {len(existing)} reused)."])
