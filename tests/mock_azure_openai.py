"""
Local mock of the Azure OpenAI REST API — for testing the stages offline.

    python tests/mock_azure_openai.py          # serves http://127.0.0.1:8765

Then point a stage at endpoint http://127.0.0.1:8765 with any API key.

Embeddings are hashed bag-of-words vectors, so texts with shared vocabulary
really are closer. Chat replies are built with simple heuristics: candidate
name, job title, years of experience and a fixed skill vocabulary are read
from the prompt, and the score comes from JD-skill coverage. The output is
plausible enough for demos and screenshots, but it is NOT a real evaluation.
Tests only.
"""

import hashlib
import json
import re

import numpy as np
import uvicorn
from fastapi import FastAPI, Request

DIM = 1536
app = FastAPI()

SKILLS = [
    "python", "sql", "machine learning", "deep learning", "nlp", "llm", "tensorflow",
    "pytorch", "scikit-learn", "statistics", "forecasting", "time-series", "power bi",
    "tableau", "excel", "dax", "etl", "data modelling", "azure", "azure ml", "aws", "gcp",
    "docker", "kubernetes", "aks", "mlops", "mlflow", "ci/cd", "spark", "databricks",
    "airflow", "fastapi", "git", "a/b testing", "data visualisation", "stakeholder management",
    "computer vision", "langchain", "feature engineering", "model serving", "terraform",
]


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def _embed(text):
    if isinstance(text, list):          # LangChain sends token-id arrays
        text = " ".join(f"t{t}" for t in text)
    v = np.zeros(DIM, dtype="float32")
    for tok in re.findall(r"[a-z0-9+#]+", text.lower()):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    n = np.linalg.norm(v)
    return (v / n if n else v).tolist()


@app.post("/openai/deployments/{deployment}/embeddings")
async def embeddings(deployment: str, request: Request):
    body = await request.json()
    inp = body["input"]
    inp = [inp] if isinstance(inp, str) or (inp and isinstance(inp[0], int)) else inp
    return {"object": "list", "model": deployment,
            "data": [{"object": "embedding", "index": i, "embedding": _embed(t)}
                     for i, t in enumerate(inp)],
            "usage": {"prompt_tokens": 1, "total_tokens": 1}}


# ---------------------------------------------------------------------------
# Chat heuristics
# ---------------------------------------------------------------------------

def _skills_in(text: str):
    low = " " + text.lower() + " "
    return [s for s in SKILLS
            if re.search(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])", low)]


def _split(prompt: str):
    """Return (cv_segment, jd_segment) — either may be empty."""
    jd_i = prompt.find("Job Description:")
    m = re.search(r"([A-Z][a-z]+ [A-Z][a-z]+)\s*\n+\s*Email:", prompt)
    cv_i = m.start(1) if m else -1
    if cv_i < 0 and "CV SECTION" in prompt:
        cv_i = prompt.find("CV SECTION")
    if cv_i < 0:
        cv_i = prompt.find("Candidate:")
    if jd_i >= 0 and cv_i >= 0:
        if jd_i < cv_i:
            return prompt[cv_i:], prompt[jd_i:cv_i]
        return prompt[cv_i:jd_i], prompt[jd_i:]
    if jd_i >= 0:
        return "", prompt[jd_i:]
    if cv_i >= 0:
        return prompt[cv_i:], ""
    return prompt, ""


def _name(text: str) -> str:
    m = re.search(r"([A-Z][a-z]+ [A-Z][a-z]+)\s*\n+\s*Email:", text) or \
        re.search(r"Candidate:\s*([A-Z][a-z]+ [A-Z][a-z]+)", text)
    return m.group(1) if m else "Unknown"


def _title(jd: str) -> str:
    m = re.search(r"Job Description:\s*([^\n|]+)", jd)
    return m.group(1).strip() if m else ""


def _cv_years(cv: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\+?\s*years? of experience", cv)
    return float(m.group(1)) if m else 0.0


def _jd_years(jd: str) -> float:
    m = re.search(r"(\d+)\s*\+?\s*(?:[\-–]\s*\d+\s*)?years?", jd)
    return float(m.group(1)) if m else 0.0


def _verdict(score: int) -> str:
    if score >= 85:
        return "Highly Suitable"
    if score >= 70:
        return "Potentially Hireable"
    if score >= 50:
        return "Partially Suitable — Significant Gaps"
    return "Not a Recommended Fit"


def _pretty(xs):
    return [x.upper() if len(x) <= 4 else x.title() for x in xs]


def _reply(prompt: str) -> dict:
    cv, jd = _split(prompt)
    cv_sk, jd_sk = _skills_in(cv), _skills_in(jd)
    name, title = _name(cv or prompt), _title(jd)
    cy, jy = _cv_years(cv), _jd_years(jd)
    matching = [s for s in jd_sk if s in cv_sk]
    missing = [s for s in jd_sk if s not in cv_sk]
    coverage = len(matching) / len(jd_sk) if jd_sk else 0.5
    exp_fit = 1.0 if jy <= 0 else min(cy / jy, 1.0)
    score = int(round(30 + 55 * coverage + 12 * exp_fit))

    insights = []
    if matching:
        insights.append(f"Hands-on with {', '.join(_pretty(matching[:4]))}, all core to the role")
    if cy:
        insights.append(f"{cy:g} years of relevant experience"
                        + (f" against {jy:g}+ required" if jy else ""))
    if len(matching) > 4:
        insights.append(f"Also covers {', '.join(_pretty(matching[4:7]))}")
    summary = (f"{name} covers {len(matching)} of {len(jd_sk)} key skills for the "
               f"{title or 'role'}" + (f" with {cy:g} years of experience. " if cy else ". ")
               + (f"Main gaps: {', '.join(_pretty(missing[:3]))}." if missing
                  else "No major skill gaps identified."))
    return {
        # metadata prompts (launcher stages)
        "candidate_name": name, "current_title": "", "experience_years": cy,
        "qualification": "B.Tech / M.Tech", "skills": _pretty(cv_sk), "kra": [],
        "job_title": title, "min_experience_years": jy, "required_education": "Bachelor's degree",
        "required_skills": _pretty(jd_sk), "key_responsibilities": [],
        # v2 parser / analyzer field names
        "candidate_title": "", "education": "B.Tech / M.Tech", "department": "Analytics",
        "work_history": [], "certifications": [], "nice_to_have_skills": [], "location": "India",
        # analysis prompts
        "confidence_score": score, "final_verdict": _verdict(score),
        "key_hireable_insights": insights, "match_summary": summary,
        "matching_skills": _pretty(matching), "missing_skills": _pretty(missing),
        # chunk prompt
        "evidence": insights, "gaps_noticed": _pretty(missing),
        "section_relevance": int(100 * coverage),
    }


@app.post("/openai/deployments/{deployment}/chat/completions")
async def chat(deployment: str, request: Request):
    body = await request.json()
    prompt = "\n".join(m["content"] for m in body["messages"] if isinstance(m.get("content"), str))
    content = "OK" if "reply with ok" in prompt.lower() else json.dumps(_reply(prompt))
    return {"id": "mock", "object": "chat.completion", "created": 0, "model": deployment,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
