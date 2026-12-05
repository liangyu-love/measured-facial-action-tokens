"""Build 8-frame OpenFace inputs from the official CH-SIMS v2 Processed/unaligned.pkl, in outputs/full/clips.csv order.
Official 177-d visual layout (verified from value ranges, 12-05): 0-5 head pose, 6-141 68 landmarks (x then y),
142-158 17 AU intensities, 159-176 18 AU presence flags; the official file is already standardised per dimension.
Frames: 8 indices uniformly spaced over each clip's valid length (vision_lengths), as for the Py-Feat frames.
Outputs: outputs/full/of_au_frames.npy (N,8,17), of_all_frames.npy (N,8,177), of_frames_meta.json."""
import json, os, pickle, sys
import numpy as np, pandas as pd
FULL = os.path.expanduser("~/work/msa-pilot/outputs/full")
PKL = os.path.expanduser("~/work/msa-pilot/data/chsims2/Processed/unaligned.pkl")
df = pd.read_csv(os.path.join(FULL, "clips.csv"), dtype={"video_id": str, "clip_id": str})
d = pickle.load(open(PKL, "rb"))
rows, mism = {}, 0
for sp in ("train", "valid", "test"):
    t = d[sp]
    for i, cid in enumerate(t["id"]):
        key = cid.replace("$_$", "/")
        rows[key] = (sp, t["vision"][i], int(t["vision_lengths"][i]), float(t["regression_labels"][i]))
miss = [k for k in df.key if k not in rows]
print("clips", len(df), "in pkl", len(rows), "missing", len(miss), miss[:5])
assert not miss
NF = 8
ALL = np.zeros((len(df), NF, 177), np.float32)
lens = []
for n, (k, sp, y) in enumerate(zip(df.key, df.split, df.label)):
    psp, V, L, py = rows[k]
    if psp != sp or abs(py - y) > 1e-6: mism += 1
    idx = np.linspace(0, L - 1, NF).round().astype(int)
    ALL[n] = V[idx]; lens.append(L)
print("split/label mismatches vs clips.csv:", mism)
AU = ALL[:, :, 142:159]
np.save(os.path.join(FULL, "of_au_frames.npy"), AU); np.save(os.path.join(FULL, "of_all_frames.npy"), ALL)
meta = {"source": "CH-SIMS v2 official Processed/unaligned.pkl (md5 cf5b94965f18a5060975eed23a230b7e)",
        "layout": {"pose": [0, 6], "landmarks": [6, 142], "au_intensity": [142, 159], "au_presence": [159, 177]},
        "n_clips": len(df), "split_label_mismatch": mism, "vision_len_min_median_max": [int(min(lens)), float(np.median(lens)), int(max(lens))],
        "frames_with_L_lt_8": int(sum(l < 8 for l in lens))}
json.dump(meta, open(os.path.join(FULL, "of_frames_meta.json"), "w"), indent=2); print(meta)
