#!/usr/bin/env python3
"""s7: remaining numbers reported in the manuscript.
(1) low vs high latency segments: held-out NLL and policy entropy of the full model (out-of-fold), Wilcoxon across drives
(2) how the latent context belief differs from the hard k-means assignment (reference model)
(3) dependence among the binned channels overall and within the reference model's contexts (mutual information)
Output: outputs/extra_numbers.json"""
import os, json, pickle, itertools
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import core

OUT = core.OUT


def mi(a, b):
    t = pd.crosstab(a, b).to_numpy(float); p = t / t.sum(); pa = p.sum(1, keepdims=True); pb = p.sum(0, keepdims=True); nz = p > 0
    return float((p[nz] * np.log(p[nz] / (pa @ pb)[nz])).sum())


def main():
    res = {}
    rows = []
    for fold in range(1, 6):
        R = os.path.join(core.RUNS, f"fold{fold}"); meta = pickle.load(open(os.path.join(R, "setup.pkl"), "rb")); S = np.load(os.path.join(R, "full", "steps.npz"))
        drive = S["drive"].astype(int); y = S["lab"].astype(int); te = ~S["is_train"]; q = S["q"].astype(float); P = q.shape[1]
        nll = -np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)); ent = -(q * np.log(np.clip(q, 1e-12, 1))).sum(1) / np.log(P)
        for d in np.unique(drive[te]):
            i = np.where(drive == d)[0]; b = meta["block2"][meta["stems"][d]]
            if (b == 0).sum() >= 20 and (b == 1).sum() >= 20:
                rows.append(dict(fold=fold, drive=d, nll_low=nll[i][b == 0].mean(), nll_high=nll[i][b == 1].mean(), ent_low=ent[i][b == 0].mean(), ent_high=ent[i][b == 1].mean()))
    C = pd.DataFrame(rows)
    res["condition"] = dict(n=len(C), nll_low=C.nll_low.mean(), nll_high=C.nll_high.mean(), p_nll=wilcoxon(C.nll_high, C.nll_low).pvalue,
                            ent_low=C.ent_low.mean(), ent_high=C.ent_high.mean(), p_ent=wilcoxon(C.ent_high, C.ent_low).pvalue)
    meta = pickle.load(open(os.path.join(core.RUNS, "fold0", "setup.pkl"), "rb")); S = np.load(os.path.join(core.RUNS, "fold0", "full", "steps.npz"))
    qc = S["qc"].astype(float); hard = np.concatenate(meta["contexts_hard"]).astype(int); mx = qc.max(1); zmap = qc.argmax(1)
    ent = -(qc * np.log(np.clip(qc, 1e-12, 1))).sum(1) / np.log(qc.shape[1])
    res["belief_vs_hard"] = dict(mean_max_posterior=float(mx.mean()), frac_max_below_0_9=float((mx < 0.9).mean()), frac_max_below_0_5=float((mx < 0.5).mean()),
                                 frac_map_equals_hard=float((zmap == hard).mean()), mean_norm_entropy=float(ent.mean()))
    ob = np.concatenate(meta["obs_bins"]).astype(int); CH = ["lane", "heading", "speed", "invTTC"]; mi_rows = {}
    for a, b in itertools.combinations(range(4), 2):
        w, v = [], []
        for z in np.unique(zmap):
            k = zmap == z
            if k.sum() >= 200: w.append(k.sum()); v.append(mi(ob[k, a], ob[k, b]))
        mi_rows[f"{CH[a]} x {CH[b]}"] = dict(overall=mi(ob[:, a], ob[:, b]), within=float(np.average(v, weights=w)))
    res["mutual_information"] = mi_rows
    json.dump(res, open(os.path.join(OUT, "extra_numbers.json"), "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
