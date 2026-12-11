#!/usr/bin/env python3
"""s5b: summarize the parameter-recovery runs of s5_recovery.py.
gamma; preferences C_m (correlation of the distributions, preferred value and SD); context transitions B_z (correlation
over the transition probabilities of the (mode, context) pairs used at least 50 times, and the same for the count-based
initialization); observation model A_m; habit prior E; latency state d_t (per-drive correlation with the true latency,
bias, low/high means). Output: outputs/recovery_summary.csv, outputs/recovery_latency.csv"""
import os, glob, pickle, json
import numpy as np, pandas as pd
import core

OUT, RUN = core.OUT, core.RUNS
ref = pickle.load(open(os.path.join(RUN, "fold0", "full", "params.pkl"), "rb")); bc = ref["obs_bin_centers"]
CH = ["distance_centerline", "heading_error", "egoSpeed", "inverse_TTC"]; MPH = 0.44704
rows, lat = [], []
for f in sorted(glob.glob(os.path.join(RUN, "recovery", "seed*.pkl"))):
    r = pickle.load(open(f, "rb")); T, R, I = r["true"], r["recovered"], r["init"]; s = r["seed"]
    rows.append(dict(seed=s, quantity="gamma", true=T["gamma"], recovered=R["gamma"]))
    for m, ch in enumerate(CH):
        ct = np.asarray(T["C"][m], float); ct /= ct.sum(); cr = np.asarray(R["C"][m], float); cr /= cr.sum()
        x = np.asarray(bc[m], float) * (MPH if ch == "inverse_TTC" else 1)
        mt, mr = (ct * x).sum(), (cr * x).sum()
        rows.append(dict(seed=s, quantity=f"C_{ch}", r=np.corrcoef(ct, cr)[0, 1], true=mt, recovered=mr,
                         true_sd=np.sqrt((ct * (x - mt) ** 2).sum()), recovered_sd=np.sqrt((cr * (x - mr) ** 2).sum())))
    Bt, Br, Bi = (np.asarray(B, float) for B in (T["B"], R["B"], I["B"])); use = r["usage"].sum(1)    # [P, prev] transitions observed
    mask = use >= 50
    vt = np.concatenate([Bt[p][:, z] for p, z in zip(*np.where(mask))]); vr = np.concatenate([Br[p][:, z] for p, z in zip(*np.where(mask))])
    vi = np.concatenate([Bi[p][:, z] for p, z in zip(*np.where(mask))])
    rows.append(dict(seed=s, quantity="B_z (used pairs)", r=np.corrcoef(vt, vr)[0, 1], r_init=np.corrcoef(vt, vi)[0, 1], n_pairs=int(mask.sum()),
                     mae=float(np.abs(vt - vr).mean()), mae_init=float(np.abs(vt - vi).mean())))
    dt = np.array([np.mean(np.diag(Bt[p])) for p in range(Bt.shape[0])]); dr = np.array([np.mean(np.diag(Br[p])) for p in range(Br.shape[0])])
    rows.append(dict(seed=s, quantity="mean self-transition", true=float(np.median(np.mean([np.diag(Bt[p]) for p in range(Bt.shape[0])], 0))),
                     recovered=float(np.median(np.mean([np.diag(Br[p]) for p in range(Br.shape[0])], 0)))))
    at = np.concatenate([np.asarray(a, float).ravel() for a in T["A"]]); ar = np.concatenate([np.asarray(a, float).ravel() for a in R["A"]])
    rows.append(dict(seed=s, quantity="A_m", r=np.corrcoef(at, ar)[0, 1]))
    et, er = np.exp(np.asarray(T["logE"], float)).ravel(), np.exp(np.asarray(R["logE"], float)).ravel()
    rows.append(dict(seed=s, quantity="habit E", r=np.corrcoef(et, er)[0, 1], mae=float(np.abs(et - er).mean())))
    L = pd.DataFrame(r["latency"]); L["seed"] = s; lat.append(L)
    rows.append(dict(seed=s, quantity="latency d_t", r=L.r.median(), bias=L.bias.mean(), true_low=L.true_low.mean(), true_high=L.true_high.mean(),
                     est_low=L.est_low.mean(), est_high=L.est_high.mean()))
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, "recovery_summary.csv"), index=False)
if lat:
    pd.concat(lat).to_csv(os.path.join(OUT, "recovery_latency.csv"), index=False)
pd.set_option("display.width", 250); print(S.round(4).to_string(index=False))
