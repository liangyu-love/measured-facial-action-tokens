#!/usr/bin/env bash
# OpenFace-source ablation: 2 variants x 5 seeds, default au_soft recipe. Marker: OF_ALL_DONE
cd ~/work/msa-pilot && source ~/.venv/bin/activate
for v in of_au of_all; do for s in 1 2 3 4 5; do
  python scripts/au_soft_of.py --of $v --variant soft --seed $s 2>&1 | grep -v Warning | tail -3
done; done
echo OF_ALL_DONE
