"""
Run any R&D stage from the command line.

Credentials come from environment variables / .env
(AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_KEY, AZURE_OPENAI_DEPLOYMENT,
 AZURE_OPENAI_EMBEDDING_DEPLOYMENT, AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_KEY, ...).

Examples:
    python run_stage.py --list
    python run_stage.py --stage 4 --samples
    python run_stage.py --stage chromadb --cvs cvs/*.pdf --jds jds/*.docx -p top_k=5
    python run_stage.py --stage 7 --samples --out results/stage7.xlsx
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stages import STAGES, AzureConfig, Doc, get_stage  # noqa: E402


def _expand(patterns):
    paths = []
    for p in patterns or []:
        paths.extend(sorted(glob.glob(p)) or [p])
    return paths


def _parse_param(raw: str, stage):
    key, _, val = raw.partition("=")
    spec = next((p for p in stage.INFO.params if p.key == key), None)
    if spec is None:
        raise SystemExit(f"Unknown parameter '{key}' for stage {stage.INFO.number}. "
                         f"Known: {[p.key for p in stage.INFO.params]}")
    if spec.kind == "bool":
        return key, val.lower() in ("1", "true", "yes", "y")
    if spec.kind == "float":
        return key, float(val)
    if spec.kind == "int":
        return key, int(val)
    return key, val


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="List the stages and exit")
    ap.add_argument("--stage", help="Stage number (1-7) or key")
    ap.add_argument("--cvs", nargs="*", help="CV files or glob patterns")
    ap.add_argument("--jds", nargs="*", help="JD files or glob patterns")
    ap.add_argument("--samples", action="store_true", help="Use data/test_docs samples")
    ap.add_argument("-p", "--param", action="append", default=[], help="key=value stage parameter")
    ap.add_argument("--out", help="Write results to .csv or .xlsx")
    args = ap.parse_args()

    if args.list or not args.stage:
        for m in STAGES:
            i = m.INFO
            print(f"{i.number}. [{i.key}] {i.name}\n     {i.origin}\n     needs: {', '.join(i.requires)}"
                  f"   params: {', '.join(f'{p.key}={p.default}' for p in i.params) or '-'}")
        return

    stage = get_stage(args.stage)
    cfg = AzureConfig.from_env()
    missing = cfg.missing(stage.INFO.requires)
    if missing:
        raise SystemExit("Missing configuration: " + ", ".join(missing) +
                         "\nSet them in .env (see .env.example).")

    if args.samples:
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "test_docs")
        cv_paths = sorted(glob.glob(os.path.join(root, "CV_*")))
        jd_paths = sorted(glob.glob(os.path.join(root, "JD_*")))
    else:
        cv_paths, jd_paths = _expand(args.cvs), _expand(args.jds)
    cvs = [d for d in (Doc.from_path(p) for p in cv_paths) if d.text]
    jds = [d for d in (Doc.from_path(p) for p in jd_paths) if d.text]
    if not cvs or not jds:
        raise SystemExit("Need at least one readable CV and one JD (--cvs/--jds or --samples).")

    params = {p.key: p.default for p in stage.INFO.params}
    params.update(dict(_parse_param(r, stage) for r in args.param))

    print(f"▶ Stage {stage.INFO.number}: {stage.INFO.name} — {len(cvs)} CVs × {len(jds)} JDs")
    res = stage.run(cfg, cvs, jds, params,
                    progress=lambda f, msg: print(f"  [{f * 100:5.1f}%] {msg}", flush=True))

    import pandas as pd
    df = pd.DataFrame(res.rows)
    cols = [c for c in ["CV", "JD", "Rank", "Similarity_%", "Confidence_Score", "Final_Verdict"]
            if c in df]
    print()
    print(df[cols].to_string(index=False) if not df.empty else "(no results)")
    for n in res.notes:
        print("•", n)
    print(f"⏱ {res.elapsed_s:.1f}s · API calls {res.api_calls}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        if args.out.lower().endswith(".xlsx"):
            with pd.ExcelWriter(args.out, engine="xlsxwriter") as xw:
                df.to_excel(xw, sheet_name="Results", index=False)
                for name, t in res.extra_tables.items():
                    t.to_excel(xw, sheet_name=name[:31].replace("×", "x"))
        else:
            df.to_csv(args.out, index=False)
        print("Saved", args.out)


if __name__ == "__main__":
    main()
