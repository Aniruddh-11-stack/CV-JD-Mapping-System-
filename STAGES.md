# CV ↔ JD Mapping: the R&D journey, stage by stage

This system was not designed in one go. During the GenAI internship at UltraTech's
Digital Cell it went through **seven architectures**. Each one fixed a concrete
problem with the one before, and each new design brought its own trade-off,
which then led to the next stage.

Every stage is rebuilt here as runnable code. You can **pick any stage, plug in your
own Azure credentials and endpoints, and build it** on your own CVs and JDs. The
stages can also be run side by side and compared.

```bash
pip install -r requirements.txt
streamlit run stage_launcher.py                 # UI  → http://localhost:8501
python run_stage.py --list                      # CLI: list the stages
python run_stage.py --stage 4 --samples --out results/stage4.xlsx
```

> The stages were rebuilt from the internship review deck and the v2 code. They follow
> the documented design of each R&D script (`multimap.py`, `CV_to_JD_final_updated.py`,
> `CV_to_JD_final_chunked.py`, `CV_to_top_3_JD.py`, `confidence_score.py`,
> `prompt_tweaking.py`, and the FAISS, ChromaDB and Azure AI Search workflows). They are
> not byte-for-byte copies of the original scripts.

![R&D Stage Launcher](docs/screenshots/01_stage_picker.png)

---

## Contents

1. [The evolution at a glance](#the-evolution-at-a-glance)
2. [Stage 1: Baseline embedding multi-map](#stage-1--baseline-embedding-multi-map)
3. [Stage 2: GPT analysis + in-memory FAISS](#stage-2--gpt-analysis--in-memory-faiss)
4. [Stage 3: Chunked CV analysis](#stage-3--chunked-cv-analysis)
5. [Stage 4: CV → Top-N JDs + weighted confidence](#stage-4--cv--top-n-jds--weighted-confidence-score)
6. [Stage 5: Persistent CV index with ChromaDB](#stage-5--persistent-cv-index-with-chromadb)
7. [Stage 6: Cloud retrieval with Azure AI Search](#stage-6--cloud-retrieval-with-azure-ai-search)
8. [Stage 7: v2 LangGraph multi-agent system (final)](#stage-7--v2-langgraph-multi-agent-system-final)
9. [Side-by-side comparison](#side-by-side-comparison)
10. [Azure credentials and endpoints](#azure-credentials-and-endpoints)
11. [How the launcher works](#how-the-launcher-works)
12. [Testing without Azure](#testing-without-azure)

---

## The evolution at a glance

```mermaid
flowchart LR
    S1["<b>1 · Baseline</b><br/>embeddings +<br/>cosine map"]
    S2["<b>2 · GPT + FAISS</b><br/>enrich · rank ·<br/>rubric verdict"]
    S3["<b>3 · Chunked</b><br/>chunk · retrieve ·<br/>consolidate"]
    S4["<b>4 · Top-N + score</b><br/>CV→JDs, weighted<br/>confidence"]
    S5["<b>5 · ChromaDB</b><br/>persistent<br/>local index"]
    S6["<b>6 · Azure AI Search</b><br/>managed hybrid<br/>retrieval"]
    S7["<b>7 · LangGraph v2</b><br/>multi-agent,<br/>4-factor scoring"]

    S1 -- "scores not<br/>explainable" --> S2
    S2 -- "long CVs<br/>truncated" --> S3
    S3 -- "one JD only,<br/>GPT-only score" --> S4
    S4 -- "nothing<br/>persisted" --> S5
    S5 -- "local disk,<br/>no hybrid" --> S6
    S6 -- "monolithic,<br/>hard to extend" --> S7
```

Each arrow is labelled with the limitation that forced the next stage.

| # | Stage | Question it answers | Retrieval | Scoring | Persistence |
|---|---|---|---|---|---|
| 1 | Baseline multi-map | "How similar is each CV to each JD?" | brute-force cosine | cosine only | none |
| 2 | GPT + FAISS | "Who fits this JD, and why?" | FAISS (memory) | GPT rubric | none |
| 3 | Chunked | "…even for 6-page CVs?" | FAISS over chunks | GPT per chunk → consolidated | none |
| 4 | Top-N + confidence | "Which roles fit this candidate?" | cosine, all × all | **50% cosine + 30% skills + 20% exp** | none |
| 5 | ChromaDB | "…without re-embedding every run?" | Chroma HNSW | GPT rubric | local disk |
| 6 | Azure AI Search | "…shared, at scale, with keywords?" | **hybrid BM25 + vector** | GPT rubric | Azure (managed) |
| 7 | LangGraph v2 | "…as a maintainable product?" | FAISS + exp filter | **40/30/20/10 four-factor** + GPT | local + Azure Blob |

---

## Stage 1: Baseline embedding multi-map

**Reproduces:** `multimap.py`, the reference script handed over at the start of the internship.
**Azure needs:** OpenAI embedding deployment · **Code:** [`stages/s1_baseline.py`](stages/s1_baseline.py)

### Pipeline

```mermaid
flowchart LR
    A[CVs + JDs<br/>PDF / DOCX] --> B[Text extraction<br/>PyMuPDF · mammoth · OCR]
    B --> C[Azure OpenAI<br/>embeddings]
    C --> D["Cosine similarity<br/>matrix (CV × JD)"]
    D --> E[Top-N JDs per CV]
```

1. **Extract** raw text from every CV and JD.
2. **Embed** each whole document with `text-embedding-ada-002`, giving one 1536-dim vector per document.
3. **Compare** every CV with every JD by cosine similarity to build the full *multi-map*.
4. **Rank** the JDs for each CV by similarity.

![Stage 1 results: CV × JD similarity map](docs/screenshots/05_stage1_similarity_map.png)

### Pros
- Very simple: two embedding calls and some linear algebra.
- Fast and cheap, with no LLM generation cost.
- Gives a sensible first ranking that is far better than keyword grep.

### Cons
- **Scores aren't explainable.** "0.83" says nothing about *why* a CV matches.
- **Ada-002 similarities cluster in a narrow band** (most pairs land around 0.70–0.90), so
  the gap between a good and a mediocre fit is tiny and rankings are noisy.
- There's no notion of skills, years of experience or education, only "the texts read alike".
- There's no verdict an HR user can act on.

### ➜ Why we moved on
Recruiters needed a **reason** and a **decision**, not a similarity number. The next
stage brings in GPT to read the CV against the JD and return a structured, explainable verdict.

---

## Stage 2: GPT analysis + in-memory FAISS

**Reproduces:** `CV_to_JD_final_updated.py` + `prompt_tweaking.py` (*Workflow 1: FAISS in-memory*)
**Azure needs:** OpenAI chat + embeddings · **Code:** [`stages/s2_gpt_faiss.py`](stages/s2_gpt_faiss.py)

### Pipeline

```mermaid
flowchart LR
    A[Batch of CVs] --> B["GPT metadata extraction<br/>name · exp · qualification<br/>skills · KRA"]
    B --> C[Enrich CV text<br/>with metadata header]
    C --> D[Embed] --> E[(FAISS IndexFlatIP<br/>in memory)]
    J[One JD] --> Q[Embed JD] --> E
    E --> F[Top-K CVs]
    F --> G["GPT rubric analysis<br/>(prompt_tweaking.py)"]
    G --> H["Confidence · Verdict · Insights<br/>Matching / Missing skills → CSV"]
```

1. **GPT metadata extraction** pulls Candidate Name, Experience, Qualification, Skillsets and KRA from each CV.
2. **Enrichment** puts that structured header at the top of the CV text, so the embedding
   focuses on what matters instead of formatting noise.
3. **FAISS** (`IndexFlatIP` over L2-normalised vectors, which is cosine) indexes the CVs in memory.
4. The **JD is the query**. FAISS returns the top-K CVs.
5. A **rubric prompt**, iterated in `prompt_tweaking.py`, scores each CV against the JD as JSON:

   | Score | Verdict |
   |---|---|
   | 85–100 | Highly Suitable |
   | 70–84 | Potentially Hireable |
   | 50–69 | Partially Suitable — Significant Gaps |
   | 0–49 | Not a Recommended Fit |

### Pros
- **Explainable output**: confidence score, verdict badge, key hireable insights, matching
  and missing skills. This was what the business actually wanted.
- Metadata enrichment noticeably improves retrieval quality over raw-text embeddings.
- FAISS keeps GPT cost down: only the top-K CVs are analysed.
- JSON output drops straight into CSV/Excel reports.

### Cons
- **Long CVs get truncated.** The whole CV goes into one prompt, and multi-page CVs lose content
  (often the most recent projects or certifications at the end).
- The **index lives in memory** and is rebuilt on every run, then lost on restart.
- It handles **one JD at a time**.
- The score comes **only from GPT**, which is hard to audit and can drift between runs.

### ➜ Why we moved on
Real CVs from the HR pipeline were often 4–8 pages. Truncation meant evidence was
silently dropped, so the next stage processes CVs in **chunks**.

---

## Stage 3: Chunked CV analysis

**Reproduces:** `CV_to_JD_final_chunked.py`
**Azure needs:** OpenAI chat + embeddings · **Code:** [`stages/s3_chunked.py`](stages/s3_chunked.py)

### Pipeline

```mermaid
flowchart LR
    A[CVs] --> B["Split into overlapping chunks<br/>(1500 chars, 200 overlap)"]
    B --> C[Embed chunks] --> D[(FAISS chunk index)]
    J[JD] --> Q[Embed JD] --> D
    D --> E[Top chunks per CV]
    E --> F1[GPT: chunk 1 findings]
    E --> F2[GPT: chunk 2 findings]
    E --> F3[GPT: chunk n findings]
    F1 & F2 & F3 --> G[GPT consolidation<br/>→ one verdict per CV]
```

1. **Split** each CV into overlapping, paragraph-aware chunks. The overlap stops a sentence
   being cut in half at a boundary.
2. **Embed** all chunks into one FAISS index, tagging each chunk with its parent CV.
3. **Retrieve** the chunks most relevant to the JD, per CV.
4. **Batch analyse** each chunk with GPT to get evidence, matched skills and gaps for that section.
5. **Consolidate** the chunk findings into one rubric verdict per CV.

### Pros
- **No truncation**: every part of a long CV can be considered.
- Retrieval works at **section level**, so GPT reads the most relevant parts first.
- The section-level evidence makes the final summary more concrete.

### Cons
- **Many more GPT calls** (chunks × CVs + consolidation), so cost and latency go up sharply.
- It still handles **one JD at a time** and keeps the index **in memory**.
- The score is still **GPT-only**, with no deterministic part to audit.
- It answers "who fits this JD?" but not the recruiter's other question:
  *"which of our open roles suits this candidate best?"*

### ➜ Why we moved on
HR had many open positions at once and wanted each candidate routed to their best
roles. They also wanted a score they could **explain and reproduce** without trusting
GPT alone. That led to **CV → Top-N JDs** with a **weighted confidence formula**.

---

## Stage 4: CV → Top-N JDs + weighted confidence score

**Reproduces:** `CV_to_top_3_JD.py` + `confidence_score.py`
**Azure needs:** OpenAI chat + embeddings · **Code:** [`stages/s4_top_n_confidence.py`](stages/s4_top_n_confidence.py)

### Pipeline

```mermaid
flowchart LR
    CV[Many CVs] --> MC[GPT CV metadata]
    JD[Many JDs] --> MJ[GPT JD requirements]
    MC --> E1[Embed CVs]
    MJ --> E2[Embed JDs]
    E1 & E2 --> S["Cosine matrix<br/>CV × JD"]
    MC & MJ --> K["Skill overlap<br/>+ experience ratio"]
    S & K --> W["Weighted confidence<br/>0.5·cos + 0.3·skills + 0.2·exp"]
    W --> T[Top-N JDs per CV]
    T --> G[GPT: why this CV fits this JD]
    G --> X[Excel report]
```

1. **GPT extracts structure from both sides**: candidate skills and years for CVs; required
   skills, minimum experience and education for JDs.
2. **Cosine similarity** is computed for every CV × JD pair.
3. **Skill match** uses fuzzy matching (exact, substring or ≥60% token overlap) between the
   candidate's skills and the JD's required skills.
4. **Experience ratio** is `min(candidate_years / required_years, 1)`.
5. **Weighted confidence** (from `confidence_score.py`):

   ```
   confidence = 100 × (0.50 · cosine + 0.30 · skill_match + 0.20 · experience_ratio)
   ```
   The weights can be tuned in the launcher.
6. The **top-N JDs per CV** go to GPT, which explains the fit. It is given the computed score
   as an anchor, so the verdict matches the formula.
7. Results are exported to **Excel**.

![Stage 4 in the launcher](docs/screenshots/02_stage4_architecture.png)

![Stage 4 results](docs/screenshots/03_stage4_results.png)

### Pros
- **Multi-role routing**: each candidate is mapped to their best 3 roles, which is how
  recruiters actually work.
- A **transparent, reproducible score**: every point can be traced to cosine, skills or experience.
- GPT's job narrows to *explaining*, not *deciding*, which reduces drift.
- Explicit experience and skill checks catch "sounds right but under-qualified" candidates.

### Cons
- **Nothing is persisted.** Every run re-extracts and re-embeds every CV and JD.
- **Everything is compared with everything** (N × M), which doesn't scale to hundreds of CVs.
- Education isn't part of the score yet.

### ➜ Why we moved on
Each new batch of CVs paid the full extraction and embedding cost again. We needed to
**index once and query many times**, which meant a persistent vector store.

---

## Stage 5: Persistent CV index with ChromaDB

**Reproduces:** *Workflow 2: ChromaDB (persistent)*
**Azure needs:** OpenAI chat + embeddings · **Code:** [`stages/s5_chromadb.py`](stages/s5_chromadb.py)

### Pipeline

```mermaid
flowchart LR
    subgraph Index["Index once"]
        A[CVs] --> H{"Already in<br/>collection?<br/>(content hash)"}
        H -- no --> B[GPT metadata + enrich] --> C[Embed] --> D[(ChromaDB<br/>on disk)]
        H -- yes --> D
    end
    subgraph Query["Query many times"]
        J[Each JD] --> Q[Embed JD] --> D
        D --> K[Top-K CVs + metadata] --> G[GPT rubric analysis]
    end
```

1. Each CV gets a **content-hash ID**. CVs already in the collection are **not re-embedded**.
2. New CVs are enriched and embedded, then **upserted** with metadata (name, experience,
   qualification, skills) into a ChromaDB collection on disk (`data/chroma_cv_index`).
3. Each JD **queries** the collection (HNSW, cosine) and gets back the top-K CVs with their metadata.
4. GPT writes the rubric analysis for those CVs.

### Pros
- **Survives restarts**: the CV bank grows over time.
- **Incremental**: only new CVs cost embedding and metadata calls. Re-runs are much cheaper.
- Metadata is **stored with the vectors**, so filters and display need no re-parsing.
- ChromaDB uses HNSW, which scales far better than brute-force comparison.

### Cons
- **Local disk only**: the index can't be shared between servers, users or deployments.
- **Pure vector search**: an exact skill keyword in the JD (e.g. "OHSAS 18001", "SAP PP")
  can be missed if the embedding doesn't weight it.
- There's no managed backup, security or scaling, which isn't acceptable for HR data in production.

### ➜ Why we moved on
For a production HR tool the index had to be **shared, secure and managed**, and
retrieval had to respect **exact keywords** as well as meaning. That pointed to
**Azure AI Search** with hybrid retrieval.

---

## Stage 6: Cloud retrieval with Azure AI Search

**Reproduces:** *Workflow 3: Azure AI Search (production-ready)*
**Azure needs:** OpenAI chat + embeddings **and Azure AI Search** · **Code:** [`stages/s6_azure_ai_search.py`](stages/s6_azure_ai_search.py)

### Pipeline

```mermaid
flowchart LR
    A[CVs] --> B[GPT metadata + enrich] --> C[Embed]
    C --> I[("Azure AI Search index<br/>text · skills · experience<br/>vector field (HNSW)")]
    J[JD] --> M["GPT JD requirements<br/>title · skills · min exp"]
    M --> KW[Keyword query<br/>title + required skills]
    J --> V[JD vector]
    KW & V --> HY{"Hybrid search<br/>BM25 + vector<br/>fused with RRF"}
    I --> HY
    HY --> F["Filter: experience ≥ min − 2"]
    F --> G[GPT rubric analysis]
```

1. The stage **creates the index** if it's missing. It has searchable text fields, a filterable
   `experience_years` field and a vector field with an HNSW profile.
2. CVs are uploaded with their **enriched text and vectors** (`merge_or_upload`, so re-runs update them).
3. For each JD, GPT extracts the title and required skills, which form the **keyword half** of the query.
4. A **hybrid query** runs BM25 keyword search and vector search together. Azure fuses them
   with Reciprocal Rank Fusion.
5. An optional **server-side filter** drops candidates far below the JD's minimum experience.
6. GPT writes the rubric analysis for the top-K results.

### Pros
- **Managed and shared**: one index serves every user and deployment, with Azure security and backup.
- **Hybrid retrieval** catches exact skill and certification keywords *and* semantic matches.
- **Server-side filtering** on structured fields (experience) before anything reaches GPT.
- It scales to large CV banks without changing the code.

### Cons
- The pipeline is still **one long script**: extraction, retrieval, scoring and reporting are
  tangled together, which makes it hard to test, retry or change one step.
- Scoring is **GPT-only again**. The transparent weighted formula from Stage 4 isn't in this flow.
- There's an extra paid Azure service to provision and manage.

### ➜ Why we moved on
The *retrieval* was now production-grade, but the *application* wasn't: every
improvement meant editing a monolith. The final step was to restructure the system into
**independent agents** with **typed state**, bringing back the transparent scoring and
adding education.

---

## Stage 7: v2 LangGraph multi-agent system (final)

**Reproduces:** the v2 system in this repo: [`agents/`](agents), [`graph/workflow.py`](graph/workflow.py)
**Azure needs:** OpenAI chat + embeddings, plus optional **Blob Storage** · **Code:** [`stages/s7_langgraph.py`](stages/s7_langgraph.py)

### Pipeline

```mermaid
flowchart LR
    subgraph Indexing["JD indexing (once)"]
        JD[JDs] --> JA["JD Analyzer Agent<br/>GPT → ParsedJD"]
        JA --> EN[Enrich + embed]
        EN --> FX[("FAISS JD index")]
        FX -. persist .-> BL[("Azure Blob<br/>Storage")]
    end

    subgraph Graph["LangGraph StateGraph (per CV)"]
        S((START)) --> P["parse_cv<br/>CV Parser Agent"]
        P --> R["retrieve_matches<br/>Matching Agent<br/>top-25 → exp filter"]
        R --> SC["score_matches<br/>Scoring Agent<br/>40/30/20/10"]
        SC --> RP["generate_reports<br/>Report Agent<br/>GPT rubric"]
        RP --> E((END))
    end

    FX --> R
    RP --> OUT["AnalysisReport (Pydantic)<br/>→ Streamlit · FastAPI · Excel"]
```

| Agent / node | Responsibility |
|---|---|
| **JD Analyzer Agent** | GPT parses each JD into `ParsedJD` (title, required and nice-to-have skills, min experience, education, responsibilities), enriches it and indexes it in FAISS. The index is saved locally and optionally to Azure Blob. |
| **`parse_cv`** | GPT parses the CV into `ParsedCV` and enriches the text for embedding. |
| **`retrieve_matches`** | FAISS retrieves the top 25 JDs, then an **experience filter** removes roles the candidate is clearly not senior enough for. |
| **`score_matches`** | A deterministic **four-factor score**: semantic 40% · skills 30% · experience 20% · education 10%. |
| **`generate_reports`** | GPT writes the rubric report, anchored to the computed scores, as typed `AnalysisReport` objects. |

`CVJDState` (Pydantic) flows through the graph. If any node sets `state.error`, the rest
are **short-circuited** cleanly instead of crashing.

### Pros
- **Separation of concerns**: each agent can be tested, swapped or improved on its own.
- **Typed state** (Pydantic v2) catches malformed LLM output at the boundary.
- **Graceful failure**: error short-circuiting, and one bad JD doesn't sink a batch.
- The **transparent score is back and richer** (four factors, now with education), and GPT explains it.
- **Persisted index** (local + Azure Blob), so it survives restarts and can be shared via Blob.
- **One pipeline, many front-ends**: the same graph powers Streamlit and the FastAPI REST API.
- Provider-agnostic config (Azure OpenAI, OpenAI, Groq, Gemini) and Docker-ready.

### Cons and next steps
- Retrieval is FAISS again. Plugging Stage 6's **Azure AI Search hybrid retriever** into
  `retrieve_matches` would combine the best retrieval with the best application structure.
- The nodes run sequentially. Batches could be parallelised with LangGraph's map-reduce (`Send`).
- There's no human-in-the-loop yet. A recruiter feedback node could calibrate the weights.

---

## Side-by-side comparison

| | 1 Baseline | 2 GPT+FAISS | 3 Chunked | 4 Top-N | 5 ChromaDB | 6 AI Search | 7 LangGraph |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Explainable verdict | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Handles long CVs | ⚠️ | ❌ | ✅ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| Many JDs at once | ✅ | ❌ | ❌ | ✅ | ✅ | ✅ | ✅ |
| Transparent formula score | ❌ | ❌ | ❌ | ✅ 3-factor | ❌ | ❌ | ✅ 4-factor |
| Persistent index | ❌ | ❌ | ❌ | ❌ | ✅ local | ✅ cloud | ✅ local + Blob |
| Keyword + vector (hybrid) | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ |
| Modular / testable | ⚠️ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |
| GPT calls per CV × JD | 0 | ~1–2 | chunks + 1 | ~1 | ~1 | ~1 | ~1 |
| Relative cost | 💲 | 💲💲 | 💲💲💲💲 | 💲💲 | 💲 (re-runs) | 💲💲 + service | 💲💲 |

The launcher's **📊 Compare stages** tab builds this kind of table from real runs on your
own documents: average confidence, GPT and embedding calls, run time, and each CV's
rank-1 match under every stage.

![Compare stages tab](docs/screenshots/06_compare_stages.png)

---

## Azure credentials and endpoints

Enter credentials in the launcher sidebar. They are kept **in the browser session only
and never written to disk**. Alternatively, put them in `.env` to pre-fill the sidebar and
to use the CLI.

| Setting | Env var | Needed by |
|---|---|---|
| Azure OpenAI endpoint | `AZURE_OPENAI_ENDPOINT` | all |
| API key | `AZURE_OPENAI_KEY` | all |
| Chat deployment (e.g. `gpt-4.1-mini`) | `AZURE_OPENAI_DEPLOYMENT` | 2–7 |
| Embedding deployment (e.g. `text-embedding-ada-002`) | `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | all |
| API versions | `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_EMBEDDING_API_VERSION` | all |
| AI Search endpoint / admin key / index | `AZURE_SEARCH_ENDPOINT`, `AZURE_SEARCH_KEY`, `AZURE_SEARCH_INDEX` | 6 |
| Blob connection string / container | `AZURE_STORAGE_CONNECTION_STRING`, `AZURE_STORAGE_CONTAINER` | 7 (optional) |
| Corporate SSL certificate | `SSL_CERT_PATH` | optional |

- Use **🔌 Test Azure OpenAI connection** in the sidebar before a run. It pings both deployments.
- See [AZURE_SETUP.md](AZURE_SETUP.md) to create the OpenAI and Storage resources.
- For Stage 6, create an **Azure AI Search** service (Basic tier or above for vector search)
  and copy its URL and an **admin** key. The stage creates the index itself.
- Stage 7 checks the embedding dimension of your deployment, so `text-embedding-3-small`
  and `-3-large` work as well as ada-002.

---

## How the launcher works

```mermaid
flowchart LR
    UI["stage_launcher.py<br/>(Streamlit)"] --> CFG[AzureConfig<br/>from sidebar / .env]
    CLI["run_stage.py<br/>(command line)"] --> CFG
    CFG --> REG["stages/__init__.py<br/>STAGES registry"]
    REG --> S1[s1_baseline] & S2[s2_gpt_faiss] & S3[s3_chunked] & S4[s4_top_n_confidence] & S5[s5_chromadb] & S6[s6_azure_ai_search] & S7[s7_langgraph → v2 agents]
    S1 & S2 & S3 & S4 & S5 & S6 & S7 --> COM["stages/common.py<br/>AzureToolkit · prompts · scoring"]
    COM --> RES[StageResult<br/>→ table · cards · CSV / Excel · compare]
```

Every stage module exposes the same contract:

```python
INFO: StageInfo                     # name, origin, flow, pros/cons, required services, params
def run(cfg, cvs, jds, params, progress) -> StageResult
```

Every stage returns the same core columns (CV, Candidate, JD, Rank, Similarity_%,
Confidence_Score, Final_Verdict, Match_Summary, Key_Hireable_Insights, Matching_Skills,
Missing_Skills), so results are directly comparable.

**Adding a stage:** create `stages/sN_name.py` with an `INFO` and a `run()`, then add it to
`STAGES` in `stages/__init__.py`. The UI and the CLI pick it up automatically.

### The launcher in pictures

| | |
|---|---|
| **1. Choose a stage**: the architecture card shows the pipeline, what it improved and its limitation. ![](docs/screenshots/01_stage_picker.png) | **2. Configure and build**: stage parameters, upload CVs/JDs or use the samples, then 🚀 Build & run. ![](docs/screenshots/02_stage4_architecture.png) |
| **3. Results table**: confidence bars, verdicts, similarity, skill overlap, CSV/Excel. ![](docs/screenshots/03_stage4_results.png) | **4. Detailed analysis**: verdict badge, summary, insights, matching vs missing skills. ![](docs/screenshots/04_detailed_analysis.png) |
| **5. Compare stages**: the same documents through several architectures. ![](docs/screenshots/06_compare_stages.png) | **6. Architecture journey**: every stage's flow, improvement and limitation on one page. ![](docs/screenshots/07_architecture_journey.png) |

> 📸 Screenshots show a demo run on the sample CVs/JDs in `data/test_docs`, against the offline mock in `tests/mock_azure_openai.py` (hence the `127.0.0.1` endpoint). With real Azure OpenAI the layout is identical; the scores and summaries come from GPT.

To retake these screenshots (e.g. with real Azure results), start the launcher and run
`python tests/capture_screenshots.py docs/screenshots` (needs `selenium` and Chrome).

---

## Testing without Azure

`tests/mock_azure_openai.py` is a small local stand-in for the Azure OpenAI REST API. Its
embeddings are hashed bag-of-words vectors, and its chat replies are canned JSON:

```bash
python tests/mock_azure_openai.py        # serves http://127.0.0.1:8765
# use endpoint http://127.0.0.1:8765 with any key, in the UI or via env vars
python run_stage.py --stage 7 --samples
```

Its scores are meaningless. It only checks that a stage builds and runs end to end.
Stage 6 needs a real Azure AI Search service.
