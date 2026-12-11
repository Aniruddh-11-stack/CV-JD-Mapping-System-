"""
Stage 4 — CV → Top-N JDs with weighted confidence (CV_to_top_3_JD.py + confidence_score.py)
==========================================================================================
Flips the question from "who fits this JD?" to "which roles fit this candidate?".
Many CVs × many JDs: embed everything, pick each CV's top-N JDs by cosine
similarity, compute the weighted confidence score from confidence_score.py
(cosine 50% + skill match 30% + experience 20%), then ask GPT to explain each
match. Exports a structured Excel report.
"""

import time
from typing import List

from stages.common import (AzureConfig, AzureToolkit, Doc, ProgressFn, StageInfo,
                           StageParam, StageResult, _noop_progress, analysis_row,
                           analyze_pair, cosine_matrix, enrich_cv_text,
                           extract_cv_metadata, extract_jd_metadata, skill_overlap,
                           verdict_for)

INFO = StageInfo(
    number=4,
    key="top_n_confidence",
    name="CV → Top-N JDs + weighted confidence score",
    origin="CV_to_top_3_JD.py + confidence_score.py",
    summary="Many CVs × many JDs. For each CV, find its top-N JDs by cosine similarity, score them "
            "with the weighted formula (cosine 50% · skills 30% · experience 20%) and have GPT "
            "explain why the CV fits each role.",
    flow=["Upload CVs + JDs", "GPT metadata for CVs and JDs", "Embed all documents",
          "Cosine similarity → top-N JDs per CV", "Weighted confidence score",
          "GPT explanation per match", "Excel export"],
    improves="Multi-role mapping, a transparent and reproducible score that doesn't depend only "
             "on GPT, explicit skill and experience checks.",
    limitations="Index is rebuilt on every run (nothing persisted); everything is compared with "
                "everything, which doesn't scale to hundreds of CVs.",
    params=[
        StageParam("top_n", "JDs per CV", 3, "int", 1, 10),
        StageParam("w_cos", "Weight: cosine similarity", 0.5, "float", 0.0, 1.0),
        StageParam("w_skill", "Weight: skill match", 0.3, "float", 0.0, 1.0),
        StageParam("w_exp", "Weight: experience", 0.2, "float", 0.0, 1.0),
        StageParam("gpt_explain", "GPT explanation for each match", True, "bool"),
    ],
    tech=["Azure OpenAI GPT", "Azure OpenAI embeddings", "Weighted scoring", "Excel export"],
)


def confidence_score(cos: float, skill_ratio: float, cand_exp: float, req_exp: float,
                     w_cos: float, w_skill: float, w_exp: float) -> float:
    """confidence_score.py: weighted sum, each component in 0–1, result 0–100."""
    exp_ratio = 1.0 if req_exp <= 0 else min(cand_exp / req_exp, 1.0)
    total_w = (w_cos + w_skill + w_exp) or 1.0
    return round(100 * (w_cos * cos + w_skill * skill_ratio + w_exp * exp_ratio) / total_w, 1)


def run(cfg: AzureConfig, cvs: List[Doc], jds: List[Doc], params: dict,
        progress: ProgressFn = _noop_progress) -> StageResult:
    t0 = time.time()
    tk = AzureToolkit(cfg)
    top_n = min(int(params.get("top_n", 3)), len(jds))
    w_cos, w_skill, w_exp = (float(params.get(k, d)) for k, d in
                             (("w_cos", 0.5), ("w_skill", 0.3), ("w_exp", 0.2)))
    explain = bool(params.get("gpt_explain", True))

    n_meta = len(cvs) + len(jds)
    cv_meta, jd_meta = [], []
    for i, cv in enumerate(cvs):
        progress(0.3 * i / n_meta, f"CV metadata: {cv.name}")
        cv_meta.append(extract_cv_metadata(tk, cv.text))
    for i, jd in enumerate(jds):
        progress(0.3 * (len(cvs) + i) / n_meta, f"JD metadata: {jd.name}")
        jd_meta.append(extract_jd_metadata(tk, jd.text))

    progress(0.32, "Embedding CVs and JDs…")
    cv_vecs = tk.embed([enrich_cv_text(c.text, m) for c, m in zip(cvs, cv_meta)])
    jd_vecs = tk.embed([j.text for j in jds])
    sim = cosine_matrix(cv_vecs, jd_vecs)

    rows = []
    total = max(1, len(cvs) * top_n)
    step = 0
    for i, cv in enumerate(cvs):
        cm = cv_meta[i]
        # rank by weighted score among the top candidates by cosine
        scored = []
        for j in range(len(jds)):
            jm = jd_meta[j]
            matched, missing, ratio = skill_overlap(cm["skills"], jm["required_skills"])
            score = confidence_score(float(sim[i, j]), ratio, cm["experience_years"],
                                     jm["min_experience_years"], w_cos, w_skill, w_exp)
            scored.append((score, j, matched, missing, ratio))
        scored.sort(key=lambda x: -x[0])

        for rank, (score, j, matched, missing, ratio) in enumerate(scored[:top_n], 1):
            jd, jm = jds[j], jd_meta[j]
            progress(0.4 + 0.6 * step / total, f"Explaining: {cv.name} → {jd.name}")
            if explain:
                extra = (f"Pre-computed weighted confidence score: {score} "
                         f"(cosine {sim[i, j]:.2f}, skill match {ratio:.0%}, candidate "
                         f"{cm['experience_years']} yrs vs required {jm['min_experience_years']} yrs). "
                         "Use it as the confidence_score unless the CV clearly contradicts it.")
                analysis = analyze_pair(tk, cv.text, jd.text, extra)
                analysis["confidence_score"] = int(round(score))
                analysis["final_verdict"] = verdict_for(score)
            else:
                analysis = {"candidate_name": cm["candidate_name"], "confidence_score": int(round(score)),
                            "final_verdict": verdict_for(score), "matching_skills": matched,
                            "missing_skills": missing}
            if analysis.get("candidate_name") in (None, "", "Unknown"):
                analysis["candidate_name"] = cm["candidate_name"]
            rows.append(analysis_row(
                cv.name, jm["job_title"] or jd.name, analysis, rank, float(sim[i, j]),
                JD_File=jd.name,
                Skill_Match_pct=round(ratio * 100, 1),
                Candidate_Exp=cm["experience_years"],
                Required_Exp=jm["min_experience_years"],
            ))
            step += 1

    progress(1.0, "Done")
    return StageResult(rows=rows, elapsed_s=time.time() - t0, api_calls=dict(tk.calls),
                       notes=[f"Weights used: cosine {w_cos}, skills {w_skill}, experience {w_exp}."])
