"""
Local mock of the Azure OpenAI REST API — for testing the stages offline.

    python tests/mock_azure_openai.py          # serves http://127.0.0.1:8765

Then point a stage at endpoint http://127.0.0.1:8765 with any API key.
Embeddings are hashed bag-of-words vectors (so similar texts really are
closer); chat returns one JSON object containing every key the stage
prompts ask for. Not for production — tests only.
"""

import hashlib
import json
import re

import numpy as np
import uvicorn
from fastapi import FastAPI, Request

DIM = 1536
app = FastAPI()


def _embed(text):
    if isinstance(text, list):          # LangChain sends token-id arrays
        text = " ".join(f"t{t}" for t in text)
    v = np.zeros(DIM, dtype="float32")
    for tok in re.findall(r"[a-z0-9+#]+", text.lower()):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    n = np.linalg.norm(v)
    return (v / n if n else v).tolist()


SKILLS = ["python", "sql", "machine learning", "tableau", "power bi", "tensorflow", "pytorch",
          "statistics", "excel", "docker", "aws", "nlp", "deep learning", "spark", "mlops"]


@app.post("/openai/deployments/{deployment}/embeddings")
async def embeddings(deployment: str, request: Request):
    body = await request.json()
    inp = body["input"]
    inp = [inp] if isinstance(inp, str) or (inp and isinstance(inp[0], int)) else inp
    return {"object": "list", "model": deployment,
            "data": [{"object": "embedding", "index": i, "embedding": _embed(t)}
                     for i, t in enumerate(inp)],
            "usage": {"prompt_tokens": 1, "total_tokens": 1}}


@app.post("/openai/deployments/{deployment}/chat/completions")
async def chat(deployment: str, request: Request):
    body = await request.json()
    prompt = " ".join(m["content"] for m in body["messages"] if isinstance(m.get("content"), str))
    low = prompt.lower()
    found = [s for s in SKILLS if s in low]
    name = re.search(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", prompt)
    score = 50 + (int(hashlib.md5(prompt.encode()).hexdigest(), 16) % 45)
    payload = {
        # metadata prompts
        "candidate_name": name.group(1) if name else "Test Candidate",
        "current_title": "Data Professional", "experience_years": 4,
        "qualification": "B.Tech", "skills": found or ["python"], "kra": ["Delivery"],
        "job_title": "Mock Role", "min_experience_years": 3, "required_education": "Bachelor",
        "required_skills": found[:6] or ["python"], "key_responsibilities": ["Build models"],
        # v2 parser / analyzer field names
        "name": name.group(1) if name else "Test Candidate", "education": "B.Tech",
        "title": "Mock Role", "department": "Analytics", "candidate_title": "Data Professional",
        "work_history": [], "certifications": [], "nice_to_have_skills": [], "location": "Mumbai",
        "min_experience": 3, "preferred_skills": [], "responsibilities": ["Build models"],
        # analysis prompts
        "confidence_score": score, "final_verdict": "Potentially Hireable",
        "key_hireable_insights": ["Relevant tooling", "Solid experience"],
        "match_summary": "Mock summary of the fit.",
        "matching_skills": found[:4], "missing_skills": ["kubernetes"],
        # chunk prompt
        "evidence": ["Mock evidence"], "gaps_noticed": [], "section_relevance": 70,
    }
    if "reply with ok" in low:
        content = "OK"
    else:
        content = json.dumps(payload)
    return {"id": "mock", "object": "chat.completion", "created": 0, "model": deployment,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
