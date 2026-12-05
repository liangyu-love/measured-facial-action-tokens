"""OpenFace-source ablation analysis (12-05). Compares, per seed (1-5, default au_soft recipe, CH-SIMS v2 official test):
  text-only (results/text_seed*), Py-Feat AU tokens only (results_ausoft/soft_seed*),
  OpenFace AU tokens (results_ausoft_of/of_au/soft_seed*), all OpenFace dims (results_ausoft_of/of_all/soft_seed*).
Metrics via train_bert.metrics on All / Conflict / strict (sign(y_T)*sign(y_V)<0); paired t-tests over seeds.
Output: outputs/full/of_ablation.json"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.expanduser("~/work/msa-pilot/scripts"))
from train_bert import FULL, metrics
df = pd.read_csv(os.path.join(FULL, "clips.csv"), dtype={"video_id": str, "clip_id": str}).set_index("key")
SRC = {"text": "results/text_seed{}", "pyfeat_au": "results_ausoft/soft_seed{}",
       "openface_au": "results_ausoft_of/of_au/soft_seed{}", "openface_all": "results_ausoft_of/of_all/soft_seed{}"}
SEEDS = [1, 2, 3, 4, 5]
per = {}
for name, pat in SRC.items():
    rows = []
    for s in SEEDS:
        p = pd.read_csv(os.path.join(FULL, pat.format(s) + "_test_pred.csv")).set_index("key")
        assert len(p) == 1034
        m = df.loc[p.index]
        strict = (np.sign(m.label_T) * np.sign(m.label_V) < 0).values
        conf = (m.category == "conflict").values
        r = {}
        for sub, mask in (("all", np.ones(len(p), bool)), ("conflict", conf), ("strict", strict)):
            mm = metrics(p.label.values[mask], p.pred.values[mask])
            r[sub] = {"acc2": 100 * mm["acc2"], "f1": 100 * mm["f1"], "mae": mm["mae"], "corr": mm["corr"], "n": int(mask.sum())}
        rows.append(r)
    per[name] = rows
out = {"seeds": SEEDS, "per_seed": per, "mean": {}, "paired_t": {}}
for name, rows in per.items():
    out["mean"][name] = {sub: {k: float(np.mean([r[sub][k] for r in rows])) for k in ("acc2", "f1", "mae", "corr")} | {"n": rows[0][sub]["n"]}
                         for sub in ("all", "conflict", "strict")}
for a, b in (("openface_au", "pyfeat_au"), ("openface_all", "pyfeat_au"), ("openface_au", "text"), ("openface_all", "text"),
             ("pyfeat_au", "text"), ("openface_all", "openface_au")):
    out["paired_t"][f"{a}_vs_{b}"] = {}
    for sub in ("all", "conflict", "strict"):
        for k in ("acc2", "mae", "corr"):
            x = np.array([r[sub][k] for r in per[a]]); y = np.array([r[sub][k] for r in per[b]])
            t, pv = stats.ttest_rel(x, y)
            out["paired_t"][f"{a}_vs_{b}"][f"{sub}_{k}"] = {"diff": float((x - y).mean()), "p": float(pv)}
json.dump(out, open(os.path.join(FULL, "of_ablation.json"), "w"), indent=2)
print("mean (acc2 all / conflict / strict, MAE, corr):")
for n, m in out["mean"].items():
    print(f"  {n:13s} {m['all']['acc2']:.2f} / {m['conflict']['acc2']:.2f} / {m['strict']['acc2']:.2f}  MAE {m['all']['mae']:.3f}  r {m['all']['corr']:.3f}")
for c, v in out["paired_t"].items():
    print(" ", c, {k: f"{d['diff']:+.3f} p={d['p']:.3g}" for k, d in v.items() if k.endswith("acc2") or k == "all_mae"})
