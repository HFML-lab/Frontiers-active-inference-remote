#!/usr/bin/env python3
"""s3c: pool the fixed-perception ablations (s3b) over the five folds: held-out NLL of the full decision rule,
without pragmatic value, without epistemic value and habit only; differences from the full rule with participant-
clustered bootstrap CIs and the number of participants for whom the full rule predicted better.
Output: outputs/cv_fixed_perception.csv"""
import os, pickle
import numpy as np, pandas as pd
import core

OUT, RUN = core.OUT, core.RUNS
rng = np.random.default_rng(0); parts = []
for fold in range(1, 6):
    meta = pickle.load(open(os.path.join(RUN, f"fold{fold}", "setup.pkl"), "rb")); z = np.load(os.path.join(RUN, f"fold{fold}", "fixedperc.npz"))
    drive = np.concatenate([np.full(len(l), i) for i, l in enumerate(meta["labels"])]); te = ~z["is_train"]
    parts.append(pd.DataFrame({"PID": np.array(meta["PID"])[drive[te]], **{m: z[m][te] for m in ["full", "noprag", "noepi", "habit"]}}))
    print(f"fold {fold}: gamma full {float(z['full_gamma']):.3f}, noepi {float(z['noepi_gamma']):.3f}")
D = pd.concat(parts); g = D.groupby("PID").agg(["sum", "count"]); pids = g.index.to_numpy(); B = [rng.choice(pids, len(pids)) for _ in range(2000)]
rows = []
for m in ["full", "noprag", "noepi", "habit"]:
    d = lambda b: (g.loc[b, (m, "sum")].sum() - g.loc[b, ("full", "sum")].sum()) / g.loc[b, ("full", "count")].sum()
    bs = [d(b) for b in B]; per = D.groupby("PID")[m].mean() - D.groupby("PID")["full"].mean()
    rows.append(dict(model=m, nll=D[m].mean(), diff_vs_full=D[m].mean() - D.full.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                     participants_full_better=int((per > 0).sum()), participants_equal=int((per.abs() < 1e-6).sum()), n=len(per)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "cv_fixed_perception.csv"), index=False); print(R.round(4).to_string(index=False))
