"""
Stage 7 — v2 LangGraph multi-agent pipeline (final architecture)
================================================================
The production system already in this repo (agents/, graph/, utils/):

    JD Analyzer Agent → FAISS JD index (local + Azure Blob)
    START → parse_cv → retrieve_matches → score_matches → generate_reports → END

This module only adapts the user's Azure credentials into config.settings and
calls the existing v2 code — the v2 logic itself is unchanged.
"""

import os
import time
from typing import List

from stages.common import (AzureConfig, AzureToolkit, Doc, ProgressFn, StageInfo,
                           StageParam, StageResult, _noop_progress)

INDEX_PATH = os.path.join("data", "stage7_faiss_jd_index")

INFO = StageInfo(
    number=7,
    key="langgraph_v2",
    name="v2 LangGraph multi-agent system (final)",
    origin="CV-JD Mapping System v2 — agents/, graph/workflow.py",
    summary="Typed LangGraph state machine with dedicated agents for CV parsing, retrieval, "
            "4-factor scoring and GPT reporting, over a FAISS JD index persisted locally and "
            "to Azure Blob Storage.",
    flow=["JD Analyzer Agent: parse + enrich JDs", "FAISS JD index (local + Azure Blob)",
          "CV Parser Agent", "Matching Agent: retrieve 25 → experience filter",
          "Scoring Agent: semantic 40% · skills 30% · experience 20% · education 10%",
          "Report Agent: GPT rubric report", "AnalysisReport (Pydantic) → Excel / API"],
    improves="Each step is an isolated, testable agent with typed state and error short-circuit; "
             "4-factor scoring; JD index persisted to the cloud; same pipeline served by FastAPI "
             "and Streamlit.",
    limitations="Final stage.",
    params=[
        StageParam("top_k", "JDs per CV", 3, "int", 1, 10),
        StageParam("upload_to_blob", "Save the JD index to Azure Blob Storage", False, "bool",
                   help="Needs the Blob connection string in the sidebar."),
    ],
    tech=["LangGraph", "Azure OpenAI GPT", "Azure OpenAI embeddings", "FAISS",
          "Azure Blob Storage", "Pydantic v2"],
)


def apply_config(cfg: AzureConfig, embedding_dim: int) -> None:
    """Point the v2 settings singleton at the user's Azure resources."""
    from config.settings import settings

    settings.llm_provider = "azure_openai"
    settings.use_local_embeddings = False
    settings.azure_openai_endpoint = cfg.endpoint
    settings.azure_openai_key = cfg.api_key
    settings.azure_openai_deployment = cfg.chat_deployment
    settings.azure_openai_embedding_deployment = cfg.embedding_deployment
    settings.azure_openai_api_version = cfg.api_version
    settings.azure_openai_embedding_api_version = cfg.embedding_api_version or cfg.api_version
    settings.ssl_cert_path = cfg.ssl_cert_path or None
    settings.azure_storage_connection_string = cfg.storage_connection_string or None
    settings.azure_storage_container = cfg.storage_container or "cv-jd-index"
    settings.faiss_index_path = INDEX_PATH
    settings.faiss_index_dim = embedding_dim
    settings.gpt_temperature = cfg.temperature
    settings.gpt_max_tokens = cfg.max_tokens


def run(cfg: AzureConfig, cvs: List[Doc], jds: List[Doc], params: dict,
        progress: ProgressFn = _noop_progress) -> StageResult:
    t0 = time.time()

    # Probe the embedding deployment so the FAISS dim always matches it
    tk = AzureToolkit(cfg)
    dim = int(tk.embed(["dimension probe"]).shape[1])
    apply_config(cfg, dim)

    from agents.jd_analyzer_agent import index_jd_files
    from config.settings import get_embeddings_client
    from graph.workflow import run_batch_pipeline
    from utils.vector_store import FAISSJDIndex

    embeddings = get_embeddings_client()
    index = FAISSJDIndex(dim=dim)
    upload = bool(params.get("upload_to_blob")) and bool(cfg.storage_connection_string)

    progress(0.05, "JD Analyzer Agent: indexing JDs…")
    index_jd_files(
        jds, index, embeddings_client=embeddings, upload_to_blob=upload,
        progress_callback=lambda i, n, msg: progress(0.05 + 0.3 * i / max(1, n), msg),
    )

    progress(0.35, "Running LangGraph pipeline per CV…")
    reports = run_batch_pipeline(
        [{"cv_text": c.text, "cv_filename": c.name} for c in cvs],
        faiss_index=index, embeddings_client=embeddings,
        top_k=int(params.get("top_k", 3)),
        progress_callback=lambda i, n, name: progress(0.35 + 0.65 * i / max(1, n),
                                                      f"parse → retrieve → score → report: {name}"),
    )

    rows = []
    rank_by_cv = {}
    for r in reports:
        rank_by_cv[r.cv_filename] = rank_by_cv.get(r.cv_filename, 0) + 1
        sb = r.scoring_breakdown
        rows.append({
            "CV": r.cv_filename,
            "Candidate": r.candidate_name,
            "JD": r.jd_title or r.jd_filename,
            "Rank": rank_by_cv[r.cv_filename],
            "Similarity_%": round(sb.semantic_similarity * 100, 1) if sb else None,
            "Confidence_Score": r.confidence_score,
            "Final_Verdict": r.final_verdict,
            "Match_Summary": r.match_summary,
            "Key_Hireable_Insights": "; ".join(r.key_hireable_insights),
            "Matching_Skills": ", ".join(r.matching_skills),
            "Missing_Skills": ", ".join(r.missing_skills),
            "JD_File": r.jd_filename,
            "Weighted_Score": sb.weighted_confidence_score if sb else None,
            "Skill_Match_pct": round(sb.skill_match_ratio * 100, 1) if sb else None,
            "Experience_Match_pct": round(sb.experience_match_ratio * 100, 1) if sb else None,
            "Education_Match_pct": round(sb.education_match * 100, 1) if sb else None,
        })

    notes = [f"FAISS JD index: {index.index.ntotal} JDs, saved to {INDEX_PATH}"
             + (" and Azure Blob Storage." if upload else ".")]
    if params.get("upload_to_blob") and not upload:
        notes.append("Blob upload skipped — no storage connection string was given.")
    progress(1.0, "Done")
    # v2 agents use their own OpenAI clients, so call counts aren't tracked here
    return StageResult(rows=rows, notes=notes, elapsed_s=time.time() - t0, api_calls={})
