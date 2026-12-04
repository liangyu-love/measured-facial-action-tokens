"""Aggregate and run paired t-tests on CMU-MOSEI LLM transfer runs (outputs/mosei/llm_pilot/)."""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, ttest_rel
from sklearn.metrics import f1_score

ROOT = os.path.expanduser("~/work/msa-pilot")
OUT = os.path.join(ROOT, os.environ.get("MSA_DATA", "outputs/mosei"), os.environ.get("LLM_OUT", "llm_pilot"))
METRICS = ["acc2", "f1", "acc2_non0", "f1_non0", "acc7", "mae", "corr"]


def score_mosei(y, p):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), -3, 3)
    yb, pb = (y >= 0).astype(int), (p >= 0).astype(int)
    nz = y != 0
    yn, pn = (y[nz] > 0).astype(int), (p[nz] > 0).astype(int)
    return {
        "acc2": float((yb == pb).mean()),
        "f1": float(f1_score(yb, pb, average="weighted")),
        "acc2_non0": float((yn == pn).mean()),
        "f1_non0": float(f1_score(yn, pn, average="weighted")),
        "acc7": float((np.round(np.clip(y, -3, 3)) == np.round(p)).mean()),
        "mae": float(np.abs(y - p).mean()),
        "corr": float(pearsonr(y, p)[0]),
    }


def load_variant(variant, col="pred_full"):
    rows = {}
    for f in sorted(glob.glob(os.path.join(OUT, f"{variant}_seed*_test_pred.csv"))):
        m = re.search(r"_seed(\d+)_test_pred\.csv$", f)
        if not m:
            continue
        s = int(m.group(1))
        df = pd.read_csv(f)
        if col not in df.columns:
            continue
        jpath = os.path.join(OUT, f"{variant}_seed{s}.json")
        sec = json.load(open(jpath)).get("sec", None) if os.path.exists(jpath) else None
        sc = score_mosei(df.label.values, df[col].values)
        sc["sec"] = sec
        rows[s] = sc
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = [
        ("LLM text", load_variant("text", "pred_full")),
        ("LLM + facial action tokens", load_variant("au", "pred_full")),
        ("  tokens zeroed at test", load_variant("au", "pred_noV")),
    ]

    lines = [
        "# CMU-MOSEI LLM Transfer Results (Qwen3-VL-4B, LoRA)",
        "",
        "| Model | Seeds | Acc-2 has-0 | non-0 | Acc-7 | MAE | Corr | Avg min/run |",
        "|---|---|---|---|---|---|---|---|",
    ]
    summary = {}
    for name, rows in groups:
        if not rows:
            continue
        seeds = sorted(rows)
        n = len(seeds)
        ms = {k: float(np.mean([rows[s][k] for s in seeds])) for k in METRICS}
        sd = {k: float(np.std([rows[s][k] for s in seeds], ddof=1)) if n > 1 else 0.0 for k in METRICS}
        secs = [rows[s]["sec"] for s in seeds if rows[s]["sec"] is not None]
        avg_min = float(np.mean(secs) / 60.0) if secs else float("nan")
        summary[name.strip()] = {"seeds": seeds, "mean": ms, "std": sd, "per_seed": {str(s): rows[s] for s in seeds}, "avg_min": avg_min}
        lines.append(
            f"| {name} | {n} | {ms['acc2']*100:.2f}±{sd['acc2']*100:.2f} | {ms['acc2_non0']*100:.2f}±{sd['acc2_non0']*100:.2f} | "
            f"{ms['acc7']*100:.2f}±{sd['acc7']*100:.2f} | {ms['mae']:.4f}±{sd['mae']:.4f} | {ms['corr']:.4f}±{sd['corr']:.4f} | {avg_min:.1f} |"
        )

    lines += ["", "## Paired t-tests (across shared seeds)", ""]
    tests = {}
    for label, a_rows, b_rows in [
        ("au - text", groups[1][1], groups[0][1]),
        ("au - au_zeroed", groups[1][1], groups[2][1]),
    ]:
        shared = sorted(set(a_rows) & set(b_rows))
        if len(shared) < 2:
            continue
        t_out = {"seeds": shared}
        parts = []
        for k in ["acc2", "acc2_non0", "acc7", "mae", "corr"]:
            va = np.array([a_rows[s][k] for s in shared])
            vb = np.array([b_rows[s][k] for s in shared])
            diff = float(np.mean(va - vb))
            p = float(ttest_rel(va, vb).pvalue)
            t_out[k] = {"diff": diff, "p": p}
            scale = 100.0 if k in ("acc2", "acc2_non0", "acc7") else 1.0
            fmt = f"{diff*scale:+.2f}" if scale == 100.0 else f"{diff:+.4f}"
            parts.append(f"{k} {fmt} (p={p:.4f})")
        tests[label] = t_out
        lines.append(f"- **[{label}]** ({len(shared)} seeds): " + "; ".join(parts))

    md = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "llm_mosei_results.md"), "w") as fh:
        fh.write(md)
    with open(os.path.join(OUT, "paper_llm_mosei_numbers.json"), "w") as fh:
        json.dump({"summary": summary, "tests": tests}, fh, indent=1)
    print(md)


if __name__ == "__main__":
    main()
