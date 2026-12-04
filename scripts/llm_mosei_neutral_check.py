"""Audit (2026-12-03 review): has-0 Acc-2 of the MOSEI LLM runs, incl. tokens vs zeroed, and the y=0 clips."""
import json, sys, numpy as np, pandas as pd
from scipy import stats
D = sys.argv[1]; out = sys.argv[2]
rows = {k: [] for k in ['acc2_tok', 'acc2_zero', 'acc2_text', 'neu_pos_tok', 'neu_pos_zero', 'neu_pos_text']}
for s in range(1, 6):
    a = pd.read_csv(f'{D}/au_seed{s}_test_pred.csv')
    t = pd.read_csv(f'{D}/text_seed{s}_test_pred.csv').set_index('key').loc[a.key].reset_index()
    y = a.label.values; z = y == 0
    for k, p in [('tok', a.pred_full.values), ('zero', a.pred_noV.values), ('text', t.pred_full.values)]:
        rows[f'acc2_{k}'].append(float(np.mean((y >= 0) == (p >= 0)) * 100))
        rows[f'neu_pos_{k}'].append(float(np.mean(p[z] >= 0) * 100))
    n0 = int(z.sum())
res = {'n_test': int(len(a)), 'n_label_zero': n0, 'per_seed': rows,
       'mean': {k: float(np.mean(v)) for k, v in rows.items()}}
for a_, b_ in [('acc2_tok', 'acc2_zero'), ('acc2_tok', 'acc2_text'), ('neu_pos_tok', 'neu_pos_zero'), ('neu_pos_tok', 'neu_pos_text')]:
    x, w = np.array(rows[a_]), np.array(rows[b_])
    res[f'{a_}_vs_{b_}'] = {'diff': float(np.mean(x - w)), 'p': float(stats.ttest_rel(x, w).pvalue)}
json.dump(res, open(out, 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'per_seed'}, indent=1))
