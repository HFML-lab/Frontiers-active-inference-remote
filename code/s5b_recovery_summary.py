#!/usr/bin/env python3
"""s5b: summarize the parameter-recovery runs of s5_recovery.py.
gamma; preferences C_m (correlation of the distributions, preferred value and SD); context transitions B_z (correlation
over the transition probabilities of the (mode, context) pairs used at least 50 times, and the same for the count-based
initialization); observation model A_m. The numbering of latent context states is arbitrary, so the recovered states
are first matched to the generating states (assignment that maximizes the correlation of the columns of A_m; the
"unmatched" rows give the values without matching); habit prior E; latency state d_t (per-drive correlation with the true latency,
bias, low/high means). Output: outputs/recovery_summary.csv, outputs/recovery_latency.csv"""
import os, glob, pickle, json
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
import core

OUT, RUN = core.OUT, core.RUNS
ref = pickle.load(open(os.path.join(RUN, "fold0", "full", "params.pkl"), "rb")); bc = ref["obs_bin_centers"]
CH = ["distance_centerline", "heading_error", "egoSpeed", "inverse_TTC"]; MPH = 0.44704
rows, lat = [], []
err = lambda t, r: dict(mae=float(np.abs(r - t).mean()), rmse=float(np.sqrt(((r - t) ** 2).mean())), slope=float(np.polyfit(t, r, 1)[0]))
for f in sorted(glob.glob(os.path.join(RUN, "recovery", "seed*.pkl"))):
    r = pickle.load(open(f, "rb")); T, R, I = r["true"], r["recovered"], r["init"]; s = r["seed"]
    rows.append(dict(seed=s, quantity="gamma", true=T["gamma"], recovered=R["gamma"]))
    for m, ch in enumerate(CH):
        ct = np.asarray(T["C"][m], float); ct /= ct.sum(); cr = np.asarray(R["C"][m], float); cr /= cr.sum()
        x = np.asarray(bc[m], float) * (MPH if ch == "inverse_TTC" else 1)
        mt, mr = (ct * x).sum(), (cr * x).sum()
        rows.append(dict(seed=s, quantity=f"C_{ch}", r=np.corrcoef(ct, cr)[0, 1], true=mt, recovered=mr,
                         true_sd=np.sqrt((ct * (x - mt) ** 2).sum()), recovered_sd=np.sqrt((cr * (x - mr) ** 2).sum())))
    stack = lambda X: np.vstack([np.asarray(a, float) for a in X["A"]]); At, Ar = stack(T), stack(R); Zn = At.shape[1]
    cz = np.corrcoef(At.T, Ar.T)[:Zn, Zn:]; perm = linear_sum_assignment(-cz)[1]                       # generating state z <-> recovered state perm[z]
    occ = r["usage"].sum((0, 1)); occ = occ / occ.sum(); rz = cz[np.arange(Zn), perm]; good = rz >= 0.98
    rows.append(dict(seed=s, quantity="context states", n_pairs=int(good.sum()), share_of_transitions=float(occ[good].sum()), n_moved=int((perm != np.arange(Zn)).sum())))
    Bt, Br0, Bi = (np.asarray(B, float) for B in (T["B"], R["B"], I["B"])); Br = Br0[:, perm][:, :, perm]; use = r["usage"].sum(1)    # [P, prev] transitions observed
    mask = use >= 50
    vt = np.concatenate([Bt[p][:, z] for p, z in zip(*np.where(mask))]); vr = np.concatenate([Br[p][:, z] for p, z in zip(*np.where(mask))])
    v0 = np.concatenate([Br0[p][:, z] for p, z in zip(*np.where(mask))])
    vi = np.concatenate([Bi[p][:, z] for p, z in zip(*np.where(mask))])
    rows.append(dict(seed=s, quantity="B_z (used pairs)", r=np.corrcoef(vt, vr)[0, 1], r_init=np.corrcoef(vt, vi)[0, 1], n_pairs=int(mask.sum()),
                     share_of_transitions=float(use[mask].sum() / use.sum()), **err(vt, vr), mae_init=float(np.abs(vt - vi).mean())))
    rows.append(dict(seed=s, quantity="B_z unmatched", r=np.corrcoef(vt, v0)[0, 1], **err(vt, v0)))
    w = np.concatenate([np.full(Zn, use[p, z]) for p, z in zip(*np.where(mask))])
    rows.append(dict(seed=s, quantity="B_z, transition-weighted", mae=float(np.average(np.abs(vr - vt), weights=w)), rmse=float(np.sqrt(np.average((vr - vt) ** 2, weights=w)))))
    dt = np.array([np.mean(np.diag(Bt[p])) for p in range(Bt.shape[0])]); dr = np.array([np.mean(np.diag(Br[p])) for p in range(Br.shape[0])])
    rows.append(dict(seed=s, quantity="mean self-transition", true=float(np.median(np.mean([np.diag(Bt[p]) for p in range(Bt.shape[0])], 0))),
                     recovered=float(np.median(np.mean([np.diag(Br[p]) for p in range(Br.shape[0])], 0)))))
    Am = Ar[:, perm]; e = lambda q, X, Y: rows.append(dict(seed=s, quantity=q, r=np.corrcoef(X.ravel(), Y.ravel())[0, 1], **err(X.ravel(), Y.ravel())))
    e("A_m", At, Am); e("A_m unmatched", At, Ar); e("A_m, states recovered", At[:, good], Am[:, good])
    e("A_m, states not recovered", At[:, ~good], Am[:, ~good])
    rows.append(dict(seed=s, quantity="A_m, occupancy-weighted", mae=float((np.abs(Am - At).mean(0) * occ).sum()), rmse=float(np.sqrt((((Am - At) ** 2).mean(0) * occ).sum()))))
    et, er = np.exp(np.asarray(T["logE"], float)).ravel(), np.exp(np.asarray(R["logE"], float)).ravel()
    rows.append(dict(seed=s, quantity="habit E", r=np.corrcoef(et, er)[0, 1], **err(et, er)))
    L = pd.DataFrame(r["latency"]); L["seed"] = s; lat.append(L)
    rows.append(dict(seed=s, quantity="latency d_t", r=L.r.median(), bias=L.bias.mean(), mae=L.mae.mean(), rmse=L.rmse.mean(), true_low=L.true_low.mean(), true_high=L.true_high.mean(),
                     est_low=L.est_low.mean(), est_high=L.est_high.mean()))
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, "recovery_summary.csv"), index=False)
if lat:
    pd.concat(lat).to_csv(os.path.join(OUT, "recovery_latency.csv"), index=False)
pd.set_option("display.width", 250); print(S.round(4).to_string(index=False))
