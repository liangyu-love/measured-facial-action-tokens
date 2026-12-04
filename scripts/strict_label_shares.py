"""Audit (2026-12-03 review): which modality the overall label follows on strict T-V opposite clips."""
import json, sys, numpy as np, pandas as pd
c = pd.read_csv(sys.argv[1]); out = {}
for name, d in [('test', c[c.split == 'test']), ('all', c)]:
    s = d[np.sign(d.label_T) * np.sign(d.label_V) < 0]
    out[name] = {'n': int(len(s)), 'follows_V_pct': float(np.mean(np.sign(s.label) == np.sign(s.label_V)) * 100),
                 'follows_T_pct': float(np.mean(np.sign(s.label) == np.sign(s.label_T)) * 100),
                 'zero_pct': float(np.mean(s.label == 0) * 100), 'n_zero': int((s.label == 0).sum())}
json.dump(out, open(sys.argv[2], 'w'), indent=1); print(out)
