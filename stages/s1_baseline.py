"""
Stage 1 — Baseline multi-map (multimap.py)
==========================================
The reference script handed over at the start of the internship:
embed every CV and every JD with Azure OpenAI, then build the full
CV × JD cosine-similarity map. No LLM reasoning, no scores beyond similarity.
"""

import time
from typing import List

import pandas as pd

from stages.common import (AzureConfig, AzureToolkit, Doc, ProgressFn, StageInfo,
                           StageParam, StageResult, _noop_progress, cosine_matrix)

INFO = StageInfo(
    number=1,
    key="baseline",
    name="Baseline embedding multi-map",
    origin="multimap.py (reference script provided at the start of the internship)",
    summary="Embed raw CV and JD text with Azure OpenAI and rank by cosine similarity. "
            "Produces the full CV × JD similarity map.",
    flow=["Upload CVs + JDs", "Extract text (PDF/DOCX)", "Azure OpenAI embeddings",
          "Cosine similarity matrix", "Best JD per CV"],
    improves="Starting point: replaces manual reading with a semantic similarity number.",
    limitations="Ada-002 similarities cluster in a narrow 0.70–0.90 band, so ranking is noisy; "
                "no explanation, verdict, skills or experience check.",
    params=[StageParam("top_n", "JDs to keep per CV", 3, "int", 1, 10)],
    tech=["Azure OpenAI embeddings", "NumPy cosine similarity"],
)


def run(cfg: AzureConfig, cvs: List[Doc], jds: List[Doc], params: dict,
        progress: ProgressFn = _noop_progress) -> StageResult:
    t0 = time.time()
    tk = AzureToolkit(cfg)
    top_n = int(params.get("top_n", 3))

    progress(0.1, f"Embedding {len(cvs)} CVs…")
    cv_vecs = tk.embed([d.text for d in cvs])
    progress(0.5, f"Embedding {len(jds)} JDs…")
    jd_vecs = tk.embed([d.text for d in jds])

    progress(0.85, "Computing similarity map…")
    sim = cosine_matrix(cv_vecs, jd_vecs)

    rows = []
    for i, cv in enumerate(cvs):
        order = sim[i].argsort()[::-1][:top_n]
        for rank, j in enumerate(order, 1):
            rows.append({
                "CV": cv.name,
                "JD": jds[j].name,
                "Rank": rank,
                "Similarity_%": round(float(sim[i, j]) * 100, 1),
            })

    matrix = pd.DataFrame((sim * 100).round(1), index=[c.name for c in cvs],
                          columns=[j.name for j in jds])
    spread = float(sim.max() - sim.min()) * 100 if sim.size else 0.0
    progress(1.0, "Done")
    return StageResult(
        rows=rows,
        notes=[f"Similarity spread across all pairs: {spread:.1f} points — "
               "a narrow spread is why Stage 2 adds GPT analysis."],
        extra_tables={"CV × JD similarity map (%)": matrix},
        elapsed_s=time.time() - t0,
        api_calls=dict(tk.calls),
    )
