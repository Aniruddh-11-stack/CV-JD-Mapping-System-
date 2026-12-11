"""
Stage 3 — Chunked processing for large documents (CV_to_JD_final_chunked.py)
===========================================================================
Long CVs were being truncated in Stage 2. Here every CV is split into
overlapping chunks, all chunks go into one FAISS index, and for each JD the
most relevant chunks of each CV are retrieved, analysed one by one by GPT
("batch analyse each CV chunk") and then consolidated into a single verdict.
"""

import time
from collections import defaultdict
from typing import List

import faiss

from stages.common import (AzureConfig, AzureToolkit, Doc, ProgressFn, StageInfo,
                           StageParam, StageResult, _noop_progress, analysis_row,
                           l2_normalize, normalise_analysis, to_list)

INFO = StageInfo(
    number=3,
    key="chunked",
    name="Chunked CV analysis",
    origin="CV_to_JD_final_chunked.py",
    summary="Splits each CV into overlapping chunks, retrieves the chunks most relevant to the JD, "
            "analyses each chunk with GPT and consolidates the findings into one report.",
    flow=["Upload CVs + 1 JD", "Split CVs into overlapping chunks", "Embed chunks → FAISS",
          "Retrieve top chunks per CV for the JD", "GPT analysis per chunk",
          "GPT consolidation → one verdict per CV"],
    improves="Handles long, multi-page CVs without truncation; evidence is pulled from the most "
             "relevant sections only.",
    limitations="Many more GPT calls per CV (cost/latency); still in-memory and one JD at a time; "
                "doesn't answer 'which role suits this candidate best?'.",
    mode="cvs_vs_one_jd",
    params=[
        StageParam("chunk_size", "Chunk size (characters)", 1500, "int", 300, 6000),
        StageParam("chunk_overlap", "Chunk overlap (characters)", 200, "int", 0, 1000),
        StageParam("chunks_per_cv", "Chunks analysed per CV", 3, "int", 1, 8),
    ],
    tech=["Azure OpenAI GPT", "Azure OpenAI embeddings", "FAISS (chunk index)"],
)

CHUNK_PROMPT = """You are screening ONE SECTION of a candidate's CV against a job description.
Report only what this section shows. Return JSON:
{{
  "evidence": ["concrete facts from this section relevant to the JD"],
  "matching_skills": ["..."],
  "gaps_noticed": ["requirements this section does not cover"],
  "section_relevance": <0-100>
}}

JOB DESCRIPTION:
\"\"\"{jd}\"\"\"

CV SECTION {n}/{total}:
\"\"\"{chunk}\"\"\""""

CONSOLIDATE_PROMPT = """Combine the section-level findings below into one evaluation of the candidate.

SCORING RUBRIC:
- 85–100: "Highly Suitable"
- 70–84:  "Potentially Hireable"
- 50–69:  "Partially Suitable — Significant Gaps"
- 0–49:   "Not a Recommended Fit"

Return JSON with keys: candidate_name, confidence_score, final_verdict,
key_hireable_insights (≤5), match_summary (2-3 sentences), matching_skills, missing_skills.

Candidate CV header (first lines): \"\"\"{header}\"\"\"

JOB DESCRIPTION:
\"\"\"{jd}\"\"\"

SECTION FINDINGS:
{findings}"""


def split_text(text: str, size: int, overlap: int) -> List[str]:
    """Paragraph-aware splitter (same idea as RecursiveCharacterTextSplitter)."""
    overlap = min(overlap, size // 2)
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:                       # very long paragraph
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(p[:size])
            p = p[size - overlap:]
        if len(cur) + len(p) + 1 > size and cur:
            chunks.append(cur)
            cur = cur[-overlap:] if overlap else ""
        cur = (cur + "\n" + p).strip()
    if cur:
        chunks.append(cur)
    return chunks or [text[:size]]


def run(cfg: AzureConfig, cvs: List[Doc], jds: List[Doc], params: dict,
        progress: ProgressFn = _noop_progress) -> StageResult:
    t0 = time.time()
    tk = AzureToolkit(cfg)
    size = int(params.get("chunk_size", 1500))
    overlap = int(params.get("chunk_overlap", 200))
    per_cv = int(params.get("chunks_per_cv", 3))

    progress(0.05, "Chunking CVs…")
    chunk_texts, owners = [], []
    for ci, cv in enumerate(cvs):
        for ch in split_text(cv.text, size, overlap):
            chunk_texts.append(ch)
            owners.append(ci)

    progress(0.15, f"Embedding {len(chunk_texts)} chunks…")
    vecs = l2_normalize(tk.embed(chunk_texts))
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    rows = []
    total_steps = max(1, len(jds) * len(cvs))
    step = 0
    for jd in jds:
        q = l2_normalize(tk.embed([jd.text]))
        scores, ids = index.search(q, len(chunk_texts))
        by_cv = defaultdict(list)          # cv index -> [(score, chunk idx)]
        for s, idx in zip(scores[0], ids[0]):
            if idx >= 0 and len(by_cv[owners[idx]]) < per_cv:
                by_cv[owners[idx]].append((float(s), int(idx)))

        ranked = sorted(by_cv.items(), key=lambda kv: -max(s for s, _ in kv[1]))
        for rank, (ci, hits) in enumerate(ranked, 1):
            cv = cvs[ci]
            progress(0.25 + 0.75 * step / total_steps, f"Analysing chunks: {cv.name} → {jd.name}")
            findings = []
            for n, (_, idx) in enumerate(hits, 1):
                f = tk.chat_json("You are a meticulous HR screener. Reply with JSON only.",
                                 CHUNK_PROMPT.format(jd=jd.text[:6000], chunk=chunk_texts[idx],
                                                     n=n, total=len(hits)), 700)
                findings.append(
                    f"Section {n} (relevance {f.get('section_relevance', '?')}): "
                    f"evidence={to_list(f.get('evidence'))}; "
                    f"skills={to_list(f.get('matching_skills'))}; "
                    f"gaps={to_list(f.get('gaps_noticed'))}")
            final = normalise_analysis(tk.chat_json(
                "You are a seasoned HR hiring manager. Reply with JSON only.",
                CONSOLIDATE_PROMPT.format(header=cv.text[:400], jd=jd.text[:6000],
                                          findings="\n".join(findings))))
            best_sim = max(s for s, _ in hits)
            rows.append(analysis_row(cv.name, jd.name, final, rank, best_sim,
                                     Chunks_Analysed=len(hits),
                                     Total_Chunks=owners.count(ci)))
            step += 1

    progress(1.0, "Done")
    return StageResult(rows=rows, elapsed_s=time.time() - t0, api_calls=dict(tk.calls),
                       notes=[f"{len(cvs)} CVs → {len(chunk_texts)} chunks "
                              f"(size {size}, overlap {overlap})."])
