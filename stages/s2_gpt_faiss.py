"""
Stage 2 — GPT-enriched analysis with in-memory FAISS (CV_to_JD_final_updated.py)
================================================================================
Workflow 1 from the internship review: upload many CVs + one JD.
Each CV is enriched with GPT-extracted metadata (name, experience,
qualification, skills, KRA), embedded, indexed in an in-memory FAISS index,
retrieved with the JD as the query, and analysed by GPT using the
rubric prompt (confidence score, verdict, insights, matching / missing skills).
"""

import time
from typing import List

import faiss

from stages.common import (AzureConfig, AzureToolkit, Doc, ProgressFn, StageInfo,
                           StageParam, StageResult, _noop_progress, analysis_row,
                           analyze_pair, enrich_cv_text, extract_cv_metadata,
                           l2_normalize)

INFO = StageInfo(
    number=2,
    key="gpt_faiss",
    name="GPT analysis + in-memory FAISS",
    origin="CV_to_JD_final_updated.py + prompt_tweaking.py (Workflow 1: FAISS in-memory)",
    summary="One JD against a batch of CVs. GPT enriches each CV with structured metadata, "
            "FAISS ranks the CVs for the JD, and GPT writes a scored, rubric-based verdict.",
    flow=["Upload CVs + 1 JD", "GPT metadata extraction (name, exp, qualification, skills, KRA)",
          "Enrich + embed CVs", "FAISS IndexFlatIP (in-memory)", "Query with JD",
          "GPT rubric analysis per CV", "Scores, verdicts, skill gaps → CSV/Excel"],
    improves="Adds explainability: confidence score, verdict badge, key hireable insights, "
             "matching and missing skills.",
    limitations="Whole CV is sent to GPT in one shot — long CVs get truncated; index lives in "
                "memory only; one JD at a time.",
    mode="cvs_vs_one_jd",
    params=[StageParam("top_k", "CVs to analyse per JD", 10, "int", 1, 50,
                       help="FAISS returns the top-K CVs; only these are sent to GPT.")],
    tech=["Azure OpenAI GPT", "Azure OpenAI embeddings", "FAISS (in-memory)"],
)


def run(cfg: AzureConfig, cvs: List[Doc], jds: List[Doc], params: dict,
        progress: ProgressFn = _noop_progress) -> StageResult:
    t0 = time.time()
    tk = AzureToolkit(cfg)
    top_k = min(int(params.get("top_k", 10)), len(cvs))

    # 1. Enrich CVs with GPT metadata
    metas = []
    for i, cv in enumerate(cvs):
        progress(0.05 + 0.35 * i / len(cvs), f"Extracting metadata: {cv.name}")
        metas.append(extract_cv_metadata(tk, cv.text))

    # 2. Embed + FAISS
    progress(0.42, "Embedding enriched CVs and building FAISS index…")
    vecs = l2_normalize(tk.embed([enrich_cv_text(c.text, m) for c, m in zip(cvs, metas)]))
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    rows = []
    n_pairs = max(1, top_k * len(jds))
    done = 0
    for jd in jds:
        q = l2_normalize(tk.embed([jd.text]))
        scores, ids = index.search(q, top_k)
        for rank, (s, idx) in enumerate(zip(scores[0], ids[0]), 1):
            if idx < 0:
                continue
            cv, meta = cvs[idx], metas[idx]
            progress(0.5 + 0.5 * done / n_pairs, f"GPT analysis: {cv.name} → {jd.name}")
            analysis = analyze_pair(tk, enrich_cv_text(cv.text, meta), jd.text)
            if analysis["candidate_name"] == "Unknown":
                analysis["candidate_name"] = meta["candidate_name"]
            rows.append(analysis_row(
                cv.name, jd.name, analysis, rank, float(s),
                Experience_Years=meta["experience_years"],
                Qualification=meta["qualification"],
            ))
            done += 1

    progress(1.0, "Done")
    return StageResult(rows=rows, elapsed_s=time.time() - t0, api_calls=dict(tk.calls),
                       notes=[f"FAISS index held {index.ntotal} CVs in memory "
                              "(lost when the app restarts)."])
