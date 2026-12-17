"""Holm-Bonferroni over results/tables/patient_bootstrap_pairs.csv.
Usage: python holm_correction.py patient_bootstrap_pairs.csv holm_results.csv
Bootstrap P values use the add-one estimate (k+1)/(B+1), B=1000, so P is never exactly zero."""
import sys
import pandas as pd

B = 1000
FAMILIES = ["NIH -> CheXpert (ResNet-18)", "NIH -> CheXpert Expert (ResNet-18)"]

def holm(p):
    order = p.sort_values().index
    m, running, out = len(p), 0.0, {}
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return pd.Series(out)

df = pd.read_csv(sys.argv[1])
parts = []
for name in FAMILIES:
    f = df[df.block == name].copy()
    f["m"] = len(f)
    f["p_add_one"] = ((f.p_a_not_better * B).round() + 1) / (B + 1)
    f["p_holm"] = holm(f.p_add_one)
    parts.append(f)
pd.concat(parts).to_csv(sys.argv[2], index=False)
