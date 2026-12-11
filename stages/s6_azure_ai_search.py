"""
Stage 6 — Cloud retrieval with Azure AI Search (Workflow 3)
===========================================================
The production-ready retrieval pipeline: CVs are indexed in an Azure AI Search
index with a vector field (HNSW) plus searchable text, skills and experience
fields. Each JD runs a *hybrid* query (keyword + vector, fused by the service),
optionally filtered by minimum experience, and the top-K CVs go to GPT.
"""

import hashlib
import time
from typing import List

from stages.common import (AzureConfig, AzureToolkit, Doc, ProgressFn, StageInfo,
                           StageParam, StageResult, _noop_progress, analysis_row,
                           analyze_pair, enrich_cv_text, extract_cv_metadata,
                           extract_jd_metadata)

INFO = StageInfo(
    number=6,
    key="azure_ai_search",
    name="Cloud retrieval — Azure AI Search (hybrid)",
    origin="Workflow 3: Azure AI Search (production-ready)",
    summary="CVs live in a managed Azure AI Search index. Each JD runs a hybrid keyword + vector "
            "query with an optional experience filter, and GPT analyses the top-K results.",
    flow=["Upload CVs + JDs", "GPT metadata + enrich CVs", "Create/update Azure AI Search index",
          "Upload CV documents + vectors", "Hybrid query per JD (BM25 + vector, RRF)",
          "Experience filter", "GPT rubric analysis of top-K CVs"],
    improves="Managed, shared, scalable cloud index; hybrid search catches exact skill keywords "
             "that pure vectors miss; server-side filtering.",
    limitations="Pipeline logic is still one long script — hard to test, retry or extend step "
                "by step; scoring is GPT-only.",
    requires=["openai", "search"],
    params=[
        StageParam("top_k", "CVs returned per JD", 5, "int", 1, 50),
        StageParam("exp_filter", "Filter by JD minimum experience", False, "bool",
                   help="Drops CVs with less than (JD minimum − 2) years."),
        StageParam("recreate", "Recreate the index before uploading", False, "bool"),
    ],
    tech=["Azure OpenAI GPT", "Azure OpenAI embeddings", "Azure AI Search (hybrid, HNSW)"],
)


def _ensure_index(index_client, name: str, dim: int, recreate: bool):
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration, SearchableField, SearchField, SearchFieldDataType,
        SearchIndex, SimpleField, VectorSearch, VectorSearchProfile)

    existing = [n for n in index_client.list_index_names()]
    if name in existing and recreate:
        index_client.delete_index(name)
    elif name in existing:
        return

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(name="filename", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="candidate_name", type=SearchFieldDataType.String),
        SearchableField(name="qualification", type=SearchFieldDataType.String),
        SearchableField(name="skills", type=SearchFieldDataType.String),
        SimpleField(name="experience_years", type=SearchFieldDataType.Double,
                    filterable=True, sortable=True),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SearchField(name="embedding",
                    type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                    searchable=True, vector_search_dimensions=dim,
                    vector_search_profile_name="cv-hnsw-profile"),
    ]
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="cv-hnsw")],
        profiles=[VectorSearchProfile(name="cv-hnsw-profile", algorithm_configuration_name="cv-hnsw")],
    )
    index_client.create_index(SearchIndex(name=name, fields=fields, vector_search=vector_search))


def run(cfg: AzureConfig, cvs: List[Doc], jds: List[Doc], params: dict,
        progress: ProgressFn = _noop_progress) -> StageResult:
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.models import VectorizedQuery

    t0 = time.time()
    tk = AzureToolkit(cfg)
    top_k = int(params.get("top_k", 5))
    cred = AzureKeyCredential(cfg.search_key)

    progress(0.02, "Preparing CVs…")
    docs = []
    for n, cv in enumerate(cvs):
        progress(0.02 + 0.4 * n / len(cvs), f"Metadata + embedding: {cv.name}")
        meta = extract_cv_metadata(tk, cv.text)
        enriched = enrich_cv_text(cv.text, meta)
        docs.append({
            "id": hashlib.sha1(cv.name.encode("utf-8")).hexdigest(),
            "filename": cv.name,
            "candidate_name": meta["candidate_name"],
            "qualification": meta["qualification"],
            "skills": ", ".join(meta["skills"]),
            "experience_years": float(meta["experience_years"]),
            "content": enriched[:30000],
            "embedding": tk.embed([enriched])[0].tolist(),
        })

    progress(0.45, f"Creating / updating index '{cfg.search_index}'…")
    index_client = SearchIndexClient(cfg.search_endpoint, cred)
    _ensure_index(index_client, cfg.search_index, len(docs[0]["embedding"]),
                  bool(params.get("recreate")))
    search = SearchClient(cfg.search_endpoint, cfg.search_index, cred)
    search.merge_or_upload_documents(docs)
    time.sleep(2)   # give the service a moment to make new docs searchable

    rows = []
    for jn, jd in enumerate(jds):
        progress(0.5 + 0.5 * jn / max(1, len(jds)), f"Hybrid search with {jd.name}")
        jm = extract_jd_metadata(tk, jd.text)
        keywords = " ".join([jm["job_title"]] + jm["required_skills"][:15]) or jd.text[:500]
        flt = None
        if params.get("exp_filter") and jm["min_experience_years"] > 0:
            flt = f"experience_years ge {max(0.0, jm['min_experience_years'] - 2)}"
        results = search.search(
            search_text=keywords,
            vector_queries=[VectorizedQuery(vector=tk.embed([jd.text])[0].tolist(),
                                            k_nearest_neighbors=top_k, fields="embedding")],
            filter=flt, top=top_k,
            select=["filename", "candidate_name", "experience_years", "content"],
        )
        for rank, r in enumerate(results, 1):
            analysis = analyze_pair(tk, r["content"], jd.text)
            if analysis["candidate_name"] == "Unknown":
                analysis["candidate_name"] = r.get("candidate_name") or "Unknown"
            rows.append(analysis_row(r["filename"], jm["job_title"] or jd.name, analysis, rank,
                                     None, JD_File=jd.name,
                                     Search_Score=round(r["@search.score"], 4),
                                     Experience_Years=r.get("experience_years")))

    progress(1.0, "Done")
    return StageResult(rows=rows, elapsed_s=time.time() - t0, api_calls=dict(tk.calls),
                       notes=[f"Azure AI Search index '{cfg.search_index}' now holds "
                              f"{search.get_document_count()} CVs. Search_Score is the hybrid "
                              "(RRF) score, not a cosine percentage."])
