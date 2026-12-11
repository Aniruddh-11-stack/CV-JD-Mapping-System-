"""
Shared building blocks for every R&D stage
==========================================
Each stage of the CV ↔ JD Mapping R&D (UltraTech Digital Cell internship)
is rebuilt on top of the same small toolkit so that the stages differ only in
*architecture*, not in plumbing:

    AzureConfig   — credentials + endpoints the user supplies (UI or env vars)
    AzureToolkit  — Azure OpenAI chat (JSON mode) + embeddings, with retries
    Doc           — a CV or JD: filename + extracted text
    StageInfo     — what a stage is, where it came from, what it needs
    StageResult   — rows (one per CV↔JD pair) + notes, rendered by the launcher

Credentials are held in memory only. Nothing here writes keys to disk.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]


def _noop_progress(_: float, __: str) -> None:
    pass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AzureConfig:
    """Everything a stage may need to talk to Azure."""

    # Azure OpenAI (required by every stage)
    endpoint: str = ""
    api_key: str = ""
    chat_deployment: str = "gpt-4.1-mini"
    embedding_deployment: str = "text-embedding-ada-002"
    api_version: str = "2024-12-01-preview"
    embedding_api_version: str = "2024-02-01"

    # Azure AI Search (Stage 6 only)
    search_endpoint: str = ""
    search_key: str = ""
    search_index: str = "cv-jd-cv-index"

    # Azure Blob Storage (optional — Stage 7 index persistence)
    storage_connection_string: str = ""
    storage_container: str = "cv-jd-index"

    # Corporate SSL cert (optional — e.g. UltraTech network)
    ssl_cert_path: str = ""

    temperature: float = 0.2
    max_tokens: int = 2000

    @classmethod
    def from_env(cls) -> "AzureConfig":
        """Pre-fill from environment / .env (same variable names as v2)."""
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass

        def env(name: str, default: str = "") -> str:
            val = os.getenv(name, default) or default
            # Ignore the placeholder values shipped in .env.example
            return "" if val.startswith("<") else val

        return cls(
            endpoint=env("AZURE_OPENAI_ENDPOINT"),
            api_key=env("AZURE_OPENAI_KEY"),
            chat_deployment=env("AZURE_OPENAI_DEPLOYMENT", cls.chat_deployment),
            embedding_deployment=env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", cls.embedding_deployment),
            api_version=env("AZURE_OPENAI_API_VERSION", cls.api_version),
            embedding_api_version=env("AZURE_OPENAI_EMBEDDING_API_VERSION", cls.embedding_api_version),
            search_endpoint=env("AZURE_SEARCH_ENDPOINT"),
            search_key=env("AZURE_SEARCH_KEY"),
            search_index=env("AZURE_SEARCH_INDEX", cls.search_index),
            storage_connection_string=env("AZURE_STORAGE_CONNECTION_STRING"),
            storage_container=env("AZURE_STORAGE_CONTAINER", cls.storage_container),
            ssl_cert_path=env("SSL_CERT_PATH"),
        )

    def missing(self, requires: Sequence[str]) -> List[str]:
        """Return human labels of required services that are not configured."""
        problems = []
        if "openai" in requires:
            if not self.endpoint:
                problems.append("Azure OpenAI endpoint")
            if not self.api_key:
                problems.append("Azure OpenAI API key")
            if not self.chat_deployment:
                problems.append("Chat deployment name")
            if not self.embedding_deployment:
                problems.append("Embedding deployment name")
        if "search" in requires:
            if not self.search_endpoint:
                problems.append("Azure AI Search endpoint")
            if not self.search_key:
                problems.append("Azure AI Search admin key")
            if not self.search_index:
                problems.append("Azure AI Search index name")
        return problems


# ---------------------------------------------------------------------------
# Azure OpenAI toolkit
# ---------------------------------------------------------------------------

class AzureToolkit:
    """Thin wrapper over the Azure OpenAI SDK used by every stage."""

    EMBED_BATCH = 16
    EMBED_MAX_CHARS = 24_000   # ~6k tokens, safely under the 8,191 token limit

    def __init__(self, cfg: AzureConfig):
        from openai import AzureOpenAI

        self.cfg = cfg
        http_client = None
        if cfg.ssl_cert_path and os.path.exists(cfg.ssl_cert_path):
            import httpx
            http_client = httpx.Client(verify=cfg.ssl_cert_path,
                                       timeout=httpx.Timeout(60.0, connect=15.0))

        self.chat_client = AzureOpenAI(
            azure_endpoint=cfg.endpoint,
            api_key=cfg.api_key,
            api_version=cfg.api_version,
            http_client=http_client,
            max_retries=3,
        )
        self.embed_client = AzureOpenAI(
            azure_endpoint=cfg.endpoint,
            api_key=cfg.api_key,
            api_version=cfg.embedding_api_version or cfg.api_version,
            http_client=http_client,
            max_retries=3,
        )
        self.calls = {"chat": 0, "embed": 0}

    # ---- chat ------------------------------------------------------------
    def chat_json(self, system: str, user: str, max_tokens: Optional[int] = None) -> dict:
        """Call the chat deployment and parse a JSON object from the reply."""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        kwargs = dict(
            model=self.cfg.chat_deployment,
            messages=messages,
            temperature=self.cfg.temperature,
            max_tokens=max_tokens or self.cfg.max_tokens,
        )
        self.calls["chat"] += 1
        try:
            resp = self.chat_client.chat.completions.create(
                response_format={"type": "json_object"}, **kwargs)
        except Exception as e:  # older deployments may not support JSON mode
            if "response_format" not in str(e):
                raise
            resp = self.chat_client.chat.completions.create(**kwargs)
        return safe_json(resp.choices[0].message.content or "")

    # ---- embeddings ------------------------------------------------------
    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts in batches. Returns float32 array (n, dim)."""
        cleaned = [(t or " ").replace("\n", " ")[: self.EMBED_MAX_CHARS] for t in texts]
        out: List[List[float]] = []
        for i in range(0, len(cleaned), self.EMBED_BATCH):
            batch = cleaned[i: i + self.EMBED_BATCH]
            for attempt in range(4):
                try:
                    resp = self.embed_client.embeddings.create(
                        model=self.cfg.embedding_deployment, input=batch)
                    out.extend(d.embedding for d in resp.data)
                    self.calls["embed"] += 1
                    break
                except Exception as e:
                    if attempt == 3:
                        raise
                    wait = 2 ** attempt
                    logger.warning("Embedding batch failed (%s) — retry in %ss", e, wait)
                    time.sleep(wait)
        return np.asarray(out, dtype="float32")

    def test_connection(self) -> Dict[str, str]:
        """Ping both deployments. Returns {'chat': msg, 'embeddings': msg}."""
        result = {}
        try:
            r = self.chat_client.chat.completions.create(
                model=self.cfg.chat_deployment,
                messages=[{"role": "user", "content": "Reply with OK"}],
                max_tokens=5)
            result["chat"] = f"OK — {self.cfg.chat_deployment} replied '{r.choices[0].message.content}'"
        except Exception as e:
            result["chat"] = f"FAILED — {e}"
        try:
            v = self.embed(["connection test"])
            result["embeddings"] = f"OK — {self.cfg.embedding_deployment} ({v.shape[1]}-dim)"
        except Exception as e:
            result["embeddings"] = f"FAILED — {e}"
        return result


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

@dataclass
class Doc:
    name: str
    text: str
    data: bytes = b""

    @classmethod
    def from_bytes(cls, name: str, data: bytes) -> "Doc":
        from utils.text_extraction import extract_text_from_bytes
        text = extract_text_from_bytes(data, name) or ""
        return cls(name=name, text=text.strip(), data=data)

    @classmethod
    def from_path(cls, path: str) -> "Doc":
        with open(path, "rb") as f:
            return cls.from_bytes(os.path.basename(path), f.read())

    # Lets v2 code (which expects Streamlit UploadedFile) consume a Doc
    def getvalue(self) -> bytes:
        return self.data or self.text.encode("utf-8")


# ---------------------------------------------------------------------------
# Stage contract
# ---------------------------------------------------------------------------

@dataclass
class StageParam:
    key: str
    label: str
    default: object
    kind: str = "int"            # int | float | bool | choice
    min: Optional[float] = None
    max: Optional[float] = None
    choices: Optional[List[str]] = None
    help: str = ""


@dataclass
class StageInfo:
    number: int
    key: str
    name: str
    origin: str                   # the original R&D script(s) it reproduces
    summary: str
    flow: List[str]               # pipeline steps, shown as a flow diagram
    improves: str                 # what it fixed vs the previous stage
    limitations: str              # what pushed the next stage
    requires: List[str] = field(default_factory=lambda: ["openai"])
    mode: str = "cvs_vs_jds"      # cvs_vs_one_jd | cvs_vs_jds
    params: List[StageParam] = field(default_factory=list)
    tech: List[str] = field(default_factory=list)


@dataclass
class StageResult:
    rows: List[dict]
    notes: List[str] = field(default_factory=list)
    extra_tables: Dict[str, "object"] = field(default_factory=dict)  # name -> DataFrame
    elapsed_s: float = 0.0
    api_calls: Dict[str, int] = field(default_factory=dict)


# Standard column names every stage fills (where it can)
COLS = [
    "CV", "Candidate", "JD", "Rank", "Similarity_%", "Confidence_Score",
    "Final_Verdict", "Match_Summary", "Key_Hireable_Insights",
    "Matching_Skills", "Missing_Skills",
]


# ---------------------------------------------------------------------------
# Prompts shared by stages 2–6 (evolved from prompt_tweaking.py)
# ---------------------------------------------------------------------------

VERDICTS = [
    "Highly Suitable",
    "Potentially Hireable",
    "Partially Suitable — Significant Gaps",
    "Not a Recommended Fit",
]

CV_METADATA_SYSTEM = (
    "You extract structured facts from a candidate CV. Reply with JSON only."
)
CV_METADATA_PROMPT = """Extract these fields from the CV below and return a JSON object:
{{
  "candidate_name": "<full name or 'Unknown'>",
  "current_title": "<latest job title>",
  "experience_years": <total professional experience as a number>,
  "qualification": "<highest degree and field>",
  "skills": ["skill", ...],
  "kra": ["key result area / accountability", ...]
}}

CV:
\"\"\"{cv}\"\"\""""

JD_METADATA_SYSTEM = "You extract structured requirements from a job description. Reply with JSON only."
JD_METADATA_PROMPT = """Extract these fields from the job description below and return a JSON object:
{{
  "job_title": "<title>",
  "min_experience_years": <number, 0 if not stated>,
  "required_education": "<degree requirement or ''>",
  "required_skills": ["skill", ...],
  "key_responsibilities": ["...", ...]
}}

Job description:
\"\"\"{jd}\"\"\""""

ANALYSIS_SYSTEM = (
    "You are a seasoned HR hiring manager at a large manufacturing and engineering "
    "conglomerate. You evaluate CVs against job descriptions meticulously and reply with JSON only."
)
ANALYSIS_PROMPT = """Evaluate the candidate CV against the job description.

SCORING RUBRIC (use exactly these thresholds):
- 85–100: "Highly Suitable"
- 70–84:  "Potentially Hireable"
- 50–69:  "Partially Suitable — Significant Gaps"
- 0–49:   "Not a Recommended Fit"
{extra}
Return a JSON object with exactly these keys:
{{
  "candidate_name": "<name>",
  "confidence_score": <integer 0-100>,
  "final_verdict": "<one of the four verdicts, verbatim>",
  "key_hireable_insights": ["up to 5 specific strengths"],
  "match_summary": "<2-3 sentences on fit, gaps and recommendation>",
  "matching_skills": ["..."],
  "missing_skills": ["..."]
}}

JOB DESCRIPTION:
\"\"\"{jd}\"\"\"

CANDIDATE CV:
\"\"\"{cv}\"\"\""""


def analyze_pair(tk: AzureToolkit, cv_text: str, jd_text: str, extra: str = "") -> dict:
    """GPT rubric analysis of one CV against one JD (normalised output)."""
    raw = tk.chat_json(
        ANALYSIS_SYSTEM,
        ANALYSIS_PROMPT.format(cv=cv_text[:12000], jd=jd_text[:8000],
                               extra=("\n" + extra + "\n") if extra else ""),
    )
    return normalise_analysis(raw)


def normalise_analysis(raw: dict) -> dict:
    score = clamp_int(raw.get("confidence_score", 0))
    verdict = str(raw.get("final_verdict", "")).strip()
    if verdict not in VERDICTS:
        verdict = verdict_for(score)
    return {
        "candidate_name": str(raw.get("candidate_name") or "Unknown"),
        "confidence_score": score,
        "final_verdict": verdict,
        "key_hireable_insights": to_list(raw.get("key_hireable_insights")),
        "match_summary": str(raw.get("match_summary") or ""),
        "matching_skills": to_list(raw.get("matching_skills")),
        "missing_skills": to_list(raw.get("missing_skills")),
    }


def extract_cv_metadata(tk: AzureToolkit, cv_text: str) -> dict:
    raw = tk.chat_json(CV_METADATA_SYSTEM, CV_METADATA_PROMPT.format(cv=cv_text[:12000]), 800)
    return {
        "candidate_name": str(raw.get("candidate_name") or "Unknown"),
        "current_title": str(raw.get("current_title") or ""),
        "experience_years": to_float(raw.get("experience_years")),
        "qualification": str(raw.get("qualification") or ""),
        "skills": to_list(raw.get("skills")),
        "kra": to_list(raw.get("kra")),
    }


def extract_jd_metadata(tk: AzureToolkit, jd_text: str) -> dict:
    raw = tk.chat_json(JD_METADATA_SYSTEM, JD_METADATA_PROMPT.format(jd=jd_text[:8000]), 800)
    return {
        "job_title": str(raw.get("job_title") or ""),
        "min_experience_years": to_float(raw.get("min_experience_years")),
        "required_education": str(raw.get("required_education") or ""),
        "required_skills": to_list(raw.get("required_skills")),
        "key_responsibilities": to_list(raw.get("key_responsibilities")),
    }


def enrich_cv_text(cv_text: str, meta: dict) -> str:
    """Prepend a structured header so the embedding focuses on what matters."""
    header = (
        f"Candidate: {meta.get('candidate_name', '')}\n"
        f"Title: {meta.get('current_title', '')}\n"
        f"Experience: {meta.get('experience_years', 0)} years\n"
        f"Qualification: {meta.get('qualification', '')}\n"
        f"Skills: {', '.join(meta.get('skills', []))}\n"
        f"KRA: {'; '.join(meta.get('kra', [])[:6])}\n\n"
    )
    return header + cv_text


def analysis_row(cv: str, jd: str, analysis: dict, rank: int = 1,
                 similarity: Optional[float] = None, **extra) -> dict:
    row = {
        "CV": cv,
        "Candidate": analysis.get("candidate_name", "Unknown"),
        "JD": jd,
        "Rank": rank,
        "Similarity_%": round(similarity * 100, 1) if similarity is not None else None,
        "Confidence_Score": analysis.get("confidence_score"),
        "Final_Verdict": analysis.get("final_verdict"),
        "Match_Summary": analysis.get("match_summary", ""),
        "Key_Hireable_Insights": "; ".join(analysis.get("key_hireable_insights", [])),
        "Matching_Skills": ", ".join(analysis.get("matching_skills", [])),
        "Missing_Skills": ", ".join(analysis.get("missing_skills", [])),
    }
    row.update(extra)
    return row


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype="float32")
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return v / norms


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return l2_normalize(a) @ l2_normalize(b).T


def verdict_for(score: float) -> str:
    if score >= 85:
        return VERDICTS[0]
    if score >= 70:
        return VERDICTS[1]
    if score >= 50:
        return VERDICTS[2]
    return VERDICTS[3]


def safe_json(raw: str) -> dict:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    logger.warning("Could not parse JSON from model output: %.200s", raw)
    return {}


def to_list(v) -> List[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [s.strip() for s in re.split(r"[,;\n]", v) if s.strip()]
    if isinstance(v, (list, tuple)):
        return [str(s).strip() for s in v if str(s).strip()]
    return [str(v)]


def to_float(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"\d+(?:\.\d+)?", str(v or ""))
    return float(m.group(0)) if m else 0.0


def clamp_int(v, lo: int = 0, hi: int = 100) -> int:
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except (TypeError, ValueError):
        return lo


def norm_skill(s: str) -> str:
    return re.sub(r"[^a-z0-9+#]+", " ", s.lower()).strip()


def skill_overlap(candidate: List[str], required: List[str]):
    """Fuzzy skill match: exact, substring or ≥60% token overlap."""
    cand = [norm_skill(s) for s in candidate if s]
    matched, missing = [], []
    for req in required:
        r = norm_skill(req)
        if not r:
            continue
        r_tokens = set(r.split())
        hit = False
        for c in cand:
            if r == c or r in c or c in r:
                hit = True
                break
            c_tokens = set(c.split())
            if r_tokens and len(r_tokens & c_tokens) / len(r_tokens) >= 0.6:
                hit = True
                break
        (matched if hit else missing).append(req)
    ratio = len(matched) / len(required) if required else 0.5
    return matched, missing, ratio
