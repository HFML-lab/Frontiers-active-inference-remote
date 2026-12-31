#!/usr/bin/env python3
"""s6: sensitivity of the main results to the modelling choices and to conditional independence of
ego speed and inverse TTC. Five-fold cross-validation of the full model under each setting; because the
discretization changes the label space, each setting is compared with its own first-order Markov (habit-only)
baseline. Reports held-out NLL, the improvement over the Markov baseline (participant-clustered CI, participants
improved), gamma and the preferred outcomes. Output: outputs/sens_settings.csv"""
import os, pickle
import numpy as np, pandas as pd
import core

OUT = core.OUT; MPH = 0.44704; rng = np.random.default_rng(0)
SETTINGS = {"base (20 contexts, 7 bins, 15 modes)": "full", "10 contexts": "full_ctx10", "30 contexts": "full_ctx30", "5 bins": "full_bins5",
            "9 bins": "full_bins9", "10 modes": "full_modes10", "20 modes": "full_modes20", "joint speed x inverse TTC": "full_joint"}


def prev_of(lab, drive):
    p = np.r_[-1, lab[:-1]].copy(); p[np.r_[True, drive[1:] != drive[:-1]]] = -1; return p


def main():
    recs = core.load_all(); PID = np.array([r["PID"] for r in recs]); rows = []
    for name, d in SETTINGS.items():
        per, prm_rows = [], []
        for fold in range(1, 6):
            p_ = os.path.join(core.RUNS, f"fold{fold}", d)
            if not os.path.exists(os.path.join(p_, "steps.npz")):
                continue
            S = np.load(os.path.join(p_, "steps.npz")); prm = pickle.load(open(os.path.join(p_, "params.pkl"), "rb"))
            drive = S["drive"].astype(int); y = S["lab"].astype(int); te = ~S["is_train"]; prev = prev_of(y, drive)
            nm = -np.log(np.clip(S["q"][np.arange(len(y)), y].astype(float), core.EPS, 1))
            Pm = np.where(prev[:, None] >= 0, np.exp(prm["logE"][np.maximum(prev, 0)]), np.exp(prm["m0"])[None, :])
            nk = -np.log(np.clip(Pm[np.arange(len(y)), y], core.EPS, 1))
            per.append(pd.DataFrame(dict(PID=PID[drive[te]], model=nm[te], markov=nk[te])))
            pr = dict(gamma=prm["gamma"]); C = [np.asarray(c, float) / np.asarray(c, float).sum() for c in prm["C"]]; bc = prm["obs_bin_centers"]
            if prm.get("joint"):
                nb = len(bc[2]); cj = C[2].reshape(nb, nb); C = [C[0], C[1], cj.sum(1), cj.sum(0)]
            for m, ch in enumerate(["lane", "heading", "speed", "invTTC"]):
                x = np.asarray(bc[m], float) * (MPH if ch == "invTTC" else 1); pr[f"pref_{ch}"] = float((C[m] * x).sum())
            prm_rows.append(pr)
        if not per:
            continue
        T = pd.concat(per); g = T.groupby("PID")[["model", "markov"]].agg(["sum", "count"]); pids = g.index.to_numpy()
        diff = lambda b: (g.loc[b, ("markov", "sum")].sum() - g.loc[b, ("model", "sum")].sum()) / g.loc[b, ("model", "count")].sum()
        bs = [diff(rng.choice(pids, len(pids))) for _ in range(2000)]; pp = T.groupby("PID")[["model", "markov"]].mean()
        PR = pd.DataFrame(prm_rows)
        rows.append(dict(setting=name, folds=len(per), nll_model=T.model.mean(), nll_markov=T.markov.mean(), gain_over_markov=diff(pids),
                         ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), participants_improved=int((pp.model < pp.markov).sum()),
                         n_participants=len(pp), gamma_mean=PR.gamma.mean(), gamma_min=PR.gamma.min(), gamma_max=PR.gamma.max(),
                         **{c: PR[c].mean() for c in PR.columns if c.startswith("pref_")}))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "sens_settings.csv"), index=False)
    pd.set_option("display.width", 250); print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
