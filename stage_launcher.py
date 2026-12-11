"""
CV ↔ JD Mapping — R&D Stage Launcher
====================================
Pick any stage of the architecture evolution, enter your Azure credentials
and endpoints, and build + run that stage on your own CVs and JDs.

    streamlit run stage_launcher.py

Credentials stay in this browser session only; they are never written to disk.
"""

import glob
import io
import os
import sys
from datetime import datetime

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stages import STAGES, AzureConfig, AzureToolkit, Doc  # noqa: E402

st.set_page_config(page_title="CV ↔ JD Mapping — R&D Stages", page_icon="🧭", layout="wide")

VERDICT_COLORS = {
    "Highly Suitable": "#1e8e3e",
    "Potentially Hireable": "#1a73e8",
    "Partially Suitable — Significant Gaps": "#e37400",
    "Not a Recommended Fit": "#d93025",
}

VERDICT_DOTS = {
    "Highly Suitable": "🟢",
    "Potentially Hireable": "🔵",
    "Partially Suitable — Significant Gaps": "🟠",
    "Not a Recommended Fit": "🔴",
}

st.markdown("""
<style>
.flow {display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:6px 0 14px}
.flow .step {background:rgba(26,115,232,.08);border:1px solid rgba(26,115,232,.35);
  border-radius:8px;padding:6px 10px;font-size:0.85rem}
.flow .arrow {opacity:.55}
.badge {display:inline-block;padding:2px 10px;border-radius:12px;color:#fff;font-size:.8rem;font-weight:600}
.chip {display:inline-block;padding:1px 8px;margin:2px;border-radius:10px;font-size:.78rem;
  background:rgba(128,128,128,.15)}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar — Azure credentials
# ---------------------------------------------------------------------------

def sidebar_config() -> AzureConfig:
    if "cfg_defaults" not in st.session_state:
        st.session_state.cfg_defaults = AzureConfig.from_env()
    d: AzureConfig = st.session_state.cfg_defaults

    st.sidebar.header("🔐 Azure credentials")
    st.sidebar.caption("Pre-filled from `.env` if present. Kept in this session only.")

    with st.sidebar.expander("Azure OpenAI (required)", expanded=True):
        endpoint = st.text_input("Endpoint", d.endpoint,
                                 placeholder="https://<resource>.openai.azure.com/")
        api_key = st.text_input("API key", d.api_key, type="password")
        chat = st.text_input("Chat deployment", d.chat_deployment)
        emb = st.text_input("Embedding deployment", d.embedding_deployment)
        c1, c2 = st.columns(2)
        api_ver = c1.text_input("Chat API version", d.api_version)
        emb_ver = c2.text_input("Embedding API version", d.embedding_api_version)

    with st.sidebar.expander("Azure AI Search (Stage 6)"):
        s_endpoint = st.text_input("Search endpoint", d.search_endpoint,
                                   placeholder="https://<service>.search.windows.net")
        s_key = st.text_input("Admin key", d.search_key, type="password")
        s_index = st.text_input("Index name", d.search_index)

    with st.sidebar.expander("Azure Blob Storage (Stage 7, optional)"):
        blob = st.text_input("Connection string", d.storage_connection_string, type="password")
        container = st.text_input("Container", d.storage_container)

    with st.sidebar.expander("Advanced"):
        ssl = st.text_input("Corporate SSL cert path (.pem)", d.ssl_cert_path)
        temp = st.slider("GPT temperature", 0.0, 1.0, d.temperature, 0.05)
        max_tok = st.number_input("GPT max tokens", 256, 8000, d.max_tokens, 128)

    cfg = AzureConfig(
        endpoint=endpoint.strip(), api_key=api_key.strip(), chat_deployment=chat.strip(),
        embedding_deployment=emb.strip(), api_version=api_ver.strip(),
        embedding_api_version=emb_ver.strip(), search_endpoint=s_endpoint.strip(),
        search_key=s_key.strip(), search_index=s_index.strip(),
        storage_connection_string=blob.strip(), storage_container=container.strip(),
        ssl_cert_path=ssl.strip(), temperature=float(temp), max_tokens=int(max_tok),
    )

    if st.sidebar.button("🔌 Test Azure OpenAI connection", use_container_width=True):
        missing = cfg.missing(["openai"])
        if missing:
            st.sidebar.error("Missing: " + ", ".join(missing))
        else:
            with st.sidebar.status("Testing…") as s:
                res = AzureToolkit(cfg).test_connection()
                ok = all(v.startswith("OK") for v in res.values())
                for k, v in res.items():
                    (st.success if v.startswith("OK") else st.error)(f"**{k}**: {v}")
                s.update(label="Connected" if ok else "Connection problem",
                         state="complete" if ok else "error")
    return cfg


# ---------------------------------------------------------------------------
# Stage picker + architecture card
# ---------------------------------------------------------------------------

def flow_html(steps):
    parts = []
    for i, s in enumerate(steps):
        if i:
            parts.append('<span class="arrow">➜</span>')
        parts.append(f'<span class="step">{s}</span>')
    return f'<div class="flow">{"".join(parts)}</div>'


def stage_picker():
    labels = [f"Stage {m.INFO.number} — {m.INFO.name}" for m in STAGES]
    default = len(STAGES) - 1
    choice = st.radio("Choose the architecture to build", labels, index=default,
                      horizontal=False, label_visibility="collapsed")
    return STAGES[labels.index(choice)]


def architecture_card(mod, cfg: AzureConfig):
    info = mod.INFO
    st.subheader(f"Stage {info.number}: {info.name}")
    st.caption(f"Reproduces: {info.origin}")
    st.write(info.summary)
    st.markdown(flow_html(info.flow), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.markdown(f"**✅ Improves on the previous stage**\n\n{info.improves}")
    c2.markdown(f"**⚠️ Limitation that led to the next stage**\n\n{info.limitations}")
    st.markdown(" ".join(f'<span class="chip">{t}</span>' for t in info.tech),
                unsafe_allow_html=True)

    missing = cfg.missing(info.requires)
    if missing:
        st.warning("Fill these in the sidebar to build this stage: " + ", ".join(missing))
    return not missing


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def stage_params(mod) -> dict:
    values = {}
    if not mod.INFO.params:
        return values
    with st.expander("⚙️ Stage parameters", expanded=False):
        cols = st.columns(min(3, len(mod.INFO.params)))
        for i, p in enumerate(mod.INFO.params):
            col = cols[i % len(cols)]
            k = f"{mod.INFO.key}_{p.key}"
            if p.kind == "bool":
                values[p.key] = col.checkbox(p.label, bool(p.default), key=k, help=p.help or None)
            elif p.kind == "float":
                values[p.key] = col.slider(p.label, float(p.min), float(p.max), float(p.default),
                                           0.05, key=k, help=p.help or None)
            elif p.kind == "choice":
                values[p.key] = col.selectbox(p.label, p.choices, key=k, help=p.help or None)
            else:
                values[p.key] = col.number_input(p.label, int(p.min), int(p.max), int(p.default),
                                                 key=k, help=p.help or None)
    return values


@st.cache_data(show_spinner=False)
def _extract(name: str, data: bytes):
    d = Doc.from_bytes(name, data)
    return d.text


def load_docs(files):
    docs, failed = [], []
    for f in files or []:
        data = f.getvalue()
        text = _extract(f.name, data)
        (docs.append(Doc(f.name, text, data)) if text else failed.append(f.name))
    return docs, failed


def sample_docs():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "test_docs")
    cvs = [Doc.from_path(p) for p in sorted(glob.glob(os.path.join(root, "CV_*")))]
    jds = [Doc.from_path(p) for p in sorted(glob.glob(os.path.join(root, "JD_*")))]
    return cvs, jds


def inputs(mod):
    use_samples = st.toggle("Use the sample CVs and JDs in data/test_docs", value=False)
    if use_samples:
        cvs, jds = sample_docs()
        st.caption(f"{len(cvs)} sample CVs · {len(jds)} sample JDs")
        return cvs, jds

    c1, c2 = st.columns(2)
    cv_files = c1.file_uploader("CVs (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"],
                                accept_multiple_files=True, key=f"cv_{mod.INFO.key}")
    jd_help = ("This stage screens CVs for one JD at a time; if you upload several JDs each "
               "is run separately." if mod.INFO.mode == "cvs_vs_one_jd" else None)
    jd_files = c2.file_uploader("Job descriptions (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"],
                                accept_multiple_files=True, key=f"jd_{mod.INFO.key}", help=jd_help)
    cvs, bad_cv = load_docs(cv_files)
    jds, bad_jd = load_docs(jd_files)
    if bad_cv or bad_jd:
        st.warning("No text could be extracted from: " + ", ".join(bad_cv + bad_jd))
    return cvs, jds


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def to_excel(df: pd.DataFrame, extra: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as xw:
        df.to_excel(xw, sheet_name="Results", index=False)
        for name, t in extra.items():
            t.to_excel(xw, sheet_name=name[:31].replace("×", "x"))
    return buf.getvalue()


def show_result(mod, res):
    info = mod.INFO
    df = pd.DataFrame(res.rows)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("CV ↔ JD pairs", len(df))
    m2.metric("Run time", f"{res.elapsed_s:.1f}s")
    m3.metric("GPT calls", res.api_calls.get("chat", "—"))
    if "Confidence_Score" in df and df["Confidence_Score"].notna().any():
        m4.metric("Avg confidence", f"{df['Confidence_Score'].mean():.0f}%")
    elif "Similarity_%" in df:
        m4.metric("Avg similarity", f"{df['Similarity_%'].mean():.1f}%")

    for n in res.notes:
        st.info(n)

    if df.empty:
        st.warning("No results were produced.")
        return

    who = "Candidate" if "Candidate" in df else "CV"
    lead = [c for c in [who, "JD", "Rank", "Confidence_Score", "Final_Verdict",
                        "Similarity_%", "Matching_Skills", "Missing_Skills"] if c in df]
    view = df[lead + [c for c in df.columns if c not in lead]]
    st.dataframe(
        view, use_container_width=True, hide_index=True,
        column_config={
            "Confidence_Score": st.column_config.ProgressColumn(
                "Confidence", min_value=0, max_value=100, format="%d%%"),
            "Similarity_%": st.column_config.NumberColumn("Similarity", format="%.1f%%"),
            "Final_Verdict": st.column_config.TextColumn("Verdict", width="medium"),
            "Matching_Skills": st.column_config.TextColumn("Matching skills", width="large"),
            "Missing_Skills": st.column_config.TextColumn("Missing skills", width="medium"),
            "Candidate": st.column_config.TextColumn("Candidate", width="medium"),
        },
    )
    for name, table in res.extra_tables.items():
        st.markdown(f"**{name}**")
        st.dataframe(table, use_container_width=True)

    if "Final_Verdict" in df:
        st.markdown("#### Detailed analysis")
        for _, r in df.iterrows():
            color = VERDICT_COLORS.get(r.get("Final_Verdict"), "#666")
            dot = VERDICT_DOTS.get(r.get("Final_Verdict"), "⚪")
            with st.expander(f"{dot}  {r.get('Candidate') or r['CV']} → {r['JD']}  ·  "
                             f"{r.get('Confidence_Score')}%  ·  {r.get('Final_Verdict')}"):
                st.markdown(f'<span class="badge" style="background:{color}">'
                            f'{r.get("Final_Verdict")}</span>', unsafe_allow_html=True)
                st.write(r.get("Match_Summary", ""))
                if r.get("Key_Hireable_Insights"):
                    st.markdown("**Key hireable insights**")
                    for s in str(r["Key_Hireable_Insights"]).split("; "):
                        st.markdown(f"- {s}")
                c1, c2 = st.columns(2)
                c1.markdown("**✅ Matching skills**\n\n" + (r.get("Matching_Skills") or "—"))
                c2.markdown("**❌ Missing skills**\n\n" + (r.get("Missing_Skills") or "—"))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ CSV", df.to_csv(index=False).encode("utf-8"),
                       f"stage{info.number}_{info.key}_{stamp}.csv", "text/csv",
                       use_container_width=True)
    c2.download_button("⬇️ Excel", to_excel(df, res.extra_tables),
                       f"stage{info.number}_{info.key}_{stamp}.xlsx",
                       use_container_width=True)


def comparison():
    runs = st.session_state.get("runs", {})
    if len(runs) < 2:
        st.info("Run two or more stages on the same documents to compare them here.")
        return
    summary, best = [], []
    for num in sorted(runs):
        mod, res = runs[num]
        df = pd.DataFrame(res.rows)
        summary.append({
            "Stage": f"{num} — {mod.INFO.name}",
            "Pairs": len(df),
            "Avg confidence": round(df["Confidence_Score"].mean(), 1)
            if "Confidence_Score" in df and df["Confidence_Score"].notna().any() else "—",
            "Avg similarity %": round(df["Similarity_%"].dropna().mean(), 1)
            if "Similarity_%" in df and df["Similarity_%"].notna().any() else "—",
            "GPT calls": res.api_calls.get("chat", "—"),
            "Embedding calls": res.api_calls.get("embed", "—"),
            "Run time (s)": round(res.elapsed_s, 1),
        })
        if not df.empty and "Rank" in df:
            top = df[df["Rank"] == 1]
            for _, r in top.iterrows():
                jd_file = r.get("JD_File") if isinstance(r.get("JD_File"), str) else r["JD"]
                best.append({"Stage": f"Stage {num}", "CV": r["CV"], "Top match": jd_file,
                             "Score": r.get("Confidence_Score", r.get("Similarity_%"))})
    st.dataframe(pd.DataFrame(summary).astype(str), use_container_width=True, hide_index=True)
    st.caption("— = not tracked for this stage (Stage 7 uses the v2 agents' own clients).")
    if best:
        st.markdown("**Rank-1 match per CV, by stage**")
        pivot = pd.DataFrame(best).pivot_table(index="CV", columns="Stage", values="Top match",
                                               aggfunc="first")
        st.dataframe(pivot, use_container_width=True)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def main():
    cfg = sidebar_config()
    st.title("🧭 CV ↔ JD Mapping — R&D Stage Launcher")
    st.caption("Every architecture from the UltraTech Digital Cell R&D, from the baseline "
               "embedding map to the v2 LangGraph multi-agent system. Pick one, plug in "
               "your Azure resources, and build it.")

    tab_build, tab_compare, tab_journey = st.tabs(["🏗️ Build & run", "📊 Compare stages",
                                                   "🗺️ Architecture journey"])

    with tab_build:
        left, right = st.columns([1, 2.4], gap="large")
        with left:
            st.markdown("##### Stages")
            mod = stage_picker()
        with right:
            ready = architecture_card(mod, cfg)
            st.divider()
            params = stage_params(mod)
            cvs, jds = inputs(mod)

            can_run = ready and cvs and jds
            if st.button(f"🚀 Build & run Stage {mod.INFO.number}", type="primary",
                         disabled=not can_run, use_container_width=True):
                bar = st.progress(0.0, "Starting…")
                try:
                    res = mod.run(cfg, cvs, jds, params,
                                  progress=lambda f, msg: bar.progress(min(max(f, 0.0), 1.0), msg))
                    st.session_state.setdefault("runs", {})[mod.INFO.number] = (mod, res)
                    bar.empty()
                except Exception as e:
                    bar.empty()
                    st.error(f"Stage {mod.INFO.number} failed: {e}")
                    st.exception(e)
            elif not (cvs and jds):
                st.caption("Upload at least one CV and one JD (or use the samples) to run.")


        last = st.session_state.get("runs", {}).get(mod.INFO.number)
        if last:
            st.divider()
            st.markdown(f"### Results — Stage {mod.INFO.number}: {mod.INFO.name}")
            show_result(*last)

    with tab_compare:
        comparison()

    with tab_journey:
        for m in STAGES:
            i = m.INFO
            st.markdown(f"### Stage {i.number} · {i.name}")
            st.caption(i.origin)
            st.markdown(flow_html(i.flow), unsafe_allow_html=True)
            st.markdown(f"**Improves:** {i.improves}  \n**Limitation:** {i.limitations}")


main()
