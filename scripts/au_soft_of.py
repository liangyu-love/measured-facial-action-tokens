"""OpenFace-source ablation for the facial action tokens (12-05).
Same model, recipe and training loop as au_soft.py --variant soft (default recipe: 6 ep, lr 2e-5, bs 16, valid-MAE
checkpoint); only the per-frame token input is swapped from Py-Feat to the official CH-SIMS v2 OpenFace features:
  of_au   17 OpenFace AU intensities per frame + face flag (counterpart of Py-Feat 'AU tokens only', 20 AU + face flag)
  of_all  all 177 official OpenFace visual dims per frame + face flag
Features are re-standardised on TRAIN frames only. Results -> outputs/full/results_ausoft_of/<of_variant>/soft_seed<k>.*
Usage: python au_soft_of.py --of of_au --seed 1"""
import os, sys
import numpy as np
of_variant = sys.argv[sys.argv.index("--of") + 1]
assert of_variant in ("of_au", "of_all")
i = sys.argv.index("--of"); del sys.argv[i:i + 2]
os.environ["AUSOFT_RESULTS_DIR"] = os.path.join("results_ausoft_of", of_variant)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import au_soft
from train_bert import FULL

_orig = au_soft.build_inputs
def build_inputs(df, variant):
    assert variant == "soft"
    _, stats, audio = _orig(df, variant)  # stats unused by the soft-token model; kept for the Model signature
    X = np.load(os.path.join(FULL, f"{of_variant}_frames.npy")).astype(np.float32)
    assert X.shape[0] == len(df) and X.shape[1] == au_soft.NF
    tr = (df.split == "train").values
    mu, sd = X[tr].reshape(-1, X.shape[-1]).mean(0), X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
    X = np.nan_to_num((X - mu) / sd).clip(-6, 6).astype(np.float32)
    face = np.ones(X.shape[:2] + (1,), np.float32)  # official features come from OpenFace on every valid frame
    return np.concatenate([X, face], -1), stats, audio
au_soft.build_inputs = build_inputs
au_soft.main()
