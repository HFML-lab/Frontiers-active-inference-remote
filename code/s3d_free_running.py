#!/usr/bin/env python3
"""s3d: evaluations that must not condition the habit prior on the participant's own actions.
With a habit prior E(pi_t | pi_t-1), one-step-ahead predictions use the participant's previous mode; once the participant
brakes, the next prediction 'knows' it. Braking timing and posterior-predictive checks therefore use the model's own
free-running action chain on the held-out participants: the observations (and the context beliefs computed from them)
are those of the drive, but the habit prior is conditioned on the model's own previous mode,
  p_t(j) = sum_i p_t-1(i) softmax_j( ln E(j | i) - gamma G_t(j) ).
  braking: chain started at the participant's mode in the step before onset; model response time = first step at which
           the expected brake input exceeds 0.05 (or the braking-mode probability exceeds 0.5) within 6 s
  PPC:     20 sequences per drive sampled from the chain from the drive's first step; inputs from the modes' Gaussians
Output: outputs/cv_braking_freerun.csv, outputs/cv_freerun_summary.json"""
import os, json, pickle
import numpy as np, pandas as pd
from scipy.stats import pearsonr, f_oneway
import core

OUT = core.OUT; rng = np.random.default_rng(0)


def main():
    recs = core.load_all(); stems = [r["file_stem"] for r in recs]; PID = np.array([r["PID"] for r in recs])
    ev_rows, obs_all, rep_all, runs_obs, runs_rep = [], [], [], [], []
    for fold in range(1, 6):
        R = os.path.join(core.RUNS, f"fold{fold}"); meta = pickle.load(open(os.path.join(R, "setup.pkl"), "rb"))
        prm = pickle.load(open(os.path.join(R, "full", "params.pkl"), "rb")); S = np.load(os.path.join(R, "full", "steps.npz"))
        Snh = np.load(os.path.join(R, "nohabit", "steps.npz"))
        drive = S["drive"].astype(int); tstep = S["t"].astype(int); y = S["lab"].astype(int); te = ~S["is_train"]
        G = S["G"].astype(float); gam = prm["gamma"]; logE, m0 = prm["logE"], prm["m0"]; ps = meta["policy_set"]; P = ps.shape[0]
        bmodes = np.where(ps[:, 2] > 0.05)[0]; g_mu, g_sd = meta["gmm_mean_raw"], meta["gmm_sd_raw"]
        for d in np.unique(drive[te]):
            idx = np.where(drive == d)[0]; n = len(idx); Gd = -gam * G[idx]
            # transition kernels of the free-running chain at every step: K_t[i, j] = softmax_j(lnE[i, j] - gamma G_t[j])
            L = logE[None, :, :] + Gd[:, None, :]; L = L - L.max(2, keepdims=True); K = np.exp(L); K /= K.sum(2, keepdims=True)
            q0 = np.exp(m0 + Gd[0]); q0 /= q0.sum()
            # PPC: sample mode sequences
            for _ in range(20):
                seq = np.zeros(n, int); seq[0] = rng.choice(P, p=q0)
                u = rng.random(n)
                for t in range(1, n):
                    seq[t] = min(int(np.searchsorted(np.cumsum(K[t, seq[t - 1]]), u[t])), P - 1)
                st = rng.normal(g_mu[seq, 0], np.maximum(g_sd[seq, 0], 1e-6)); lo_ = rng.normal(g_mu[seq, 1], np.maximum(g_sd[seq, 1], 1e-6))
                rep_all.append(np.c_[st, np.maximum(lo_, 0), np.maximum(-lo_, 0)]); runs_rep.append(np.mean(seq[1:] == seq[:-1]))
            obs_all.append(recs[d]["actions"]); yd = y[idx]; runs_obs.append(np.mean(yd[1:] == yd[:-1]))
            # braking: chain from the participant's mode before onset
            tM = recs[d]["simTime"][tstep[idx]]; qnh = Snh["q"][idx].astype(float)
            for ev in recs[d]["events"]:
                k0 = int(np.searchsorted(tM, ev[0]))
                if k0 >= n:
                    continue
                p = np.zeros(P); p[yd[max(k0 - 1, 0)]] = 1.0; mexp = mb50 = np.nan
                for k in range(k0, n):
                    if tM[k] - ev[0] > 6.0:
                        break
                    p = p @ K[k]
                    if np.isnan(mexp) and p @ ps[:, 2] > 0.05: mexp = tM[k] - ev[0]
                    if np.isnan(mb50) and p[bmodes].sum() > 0.5: mb50 = tM[k] - ev[0]
                w = (tM >= ev[0]) & (tM <= ev[0] + 6.0)
                nh = (qnh[w] @ ps[:, 2]) > 0.05
                ev_rows.append(dict(fold=fold, stem=stems[d], PID=PID[d], sev=int(ev[1]), hrt=ev[2], loom=ev[3], free_exp=mexp, free_b50=mb50,
                                    nohabit_exp=float(tM[w][nh][0] - ev[0]) if nh.any() else np.nan))
        print(f"fold {fold} done", flush=True)
    E = pd.DataFrame(ev_rows); E.to_csv(os.path.join(OUT, "cv_braking_freerun.csv"), index=False); E["resp"] = E.hrt.notna()
    summ = {}
    for col in ["free_exp", "free_b50", "nohabit_exp"]:
        b = {}
        for k, s in enumerate(["soft", "moderate", "hard"]):
            e = E[E.sev == k]; b[s] = dict(human_rate=e.resp.mean(), model_rate=e[col].notna().mean(), human_rt=e[e.resp].hrt.mean(), model_rt=e[col].mean(),
                                           model_minus_human=e[col].mean() - e[e.resp].hrt.mean())
        k_ = E.hrt.notna() & E[col].notna()
        b["r"] = pearsonr(E.hrt[k_], E[col][k_])[0] if k_.sum() > 3 else np.nan; b["n"] = int(k_.sum())
        b["range_soft_hard_model"] = b["soft"]["model_rt"] - b["hard"]["model_rt"]; b["range_soft_hard_human"] = b["soft"]["human_rt"] - b["hard"]["human_rt"]
        try:
            from statsmodels.duration.hazard_regression import PHReg
            dur = E[col].fillna(6.0).clip(upper=6.0).to_numpy(); st = E[col].notna().astype(int).to_numpy()
            X = np.c_[(E.sev == 1).astype(float), (E.sev == 2).astype(float)]; res = PHReg(dur, X, status=st).fit(groups=E.PID.to_numpy())
            b["cox"] = dict(HR_moderate=float(np.exp(res.params[0])), HR_hard=float(np.exp(res.params[1])), ci=np.exp(res.conf_int()).tolist())
        except Exception as ex:
            b["cox_error"] = str(ex)
        summ[col] = b
    o = np.vstack(obs_all); r = np.vstack(rep_all)
    summ["ppc_freerun"] = dict(obs_mean=np.nanmean(o, 0).tolist(), rep_mean=r.mean(0).tolist(), sd_ratio=(r.std(0) / np.nanstd(o, 0)).tolist(),
                               repeat_rate_obs=float(np.mean(runs_obs)), repeat_rate_rep=float(np.mean(runs_rep)))
    json.dump(summ, open(os.path.join(OUT, "cv_freerun_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
