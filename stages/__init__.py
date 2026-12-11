"""
CV ↔ JD Mapping — R&D stages
============================
Every architecture iteration from the UltraTech Digital Cell internship,
rebuilt as a runnable module with the same interface:

    INFO: StageInfo
    run(cfg: AzureConfig, cvs: list[Doc], jds: list[Doc], params: dict, progress) -> StageResult

Pick one in the Streamlit launcher (stage_launcher.py) or from the CLI
(run_stage.py).
"""

from stages import (s1_baseline, s2_gpt_faiss, s3_chunked, s4_top_n_confidence,
                    s5_chromadb, s6_azure_ai_search, s7_langgraph)
from stages.common import AzureConfig, AzureToolkit, Doc, StageInfo, StageResult

STAGES = [s1_baseline, s2_gpt_faiss, s3_chunked, s4_top_n_confidence,
          s5_chromadb, s6_azure_ai_search, s7_langgraph]

BY_KEY = {m.INFO.key: m for m in STAGES}
BY_NUMBER = {m.INFO.number: m for m in STAGES}


def get_stage(ref):
    """Look up a stage by number (1–7) or key ('chromadb', ...)."""
    if isinstance(ref, int) or str(ref).isdigit():
        return BY_NUMBER[int(ref)]
    return BY_KEY[ref]


__all__ = ["STAGES", "BY_KEY", "BY_NUMBER", "get_stage",
           "AzureConfig", "AzureToolkit", "Doc", "StageInfo", "StageResult"]
