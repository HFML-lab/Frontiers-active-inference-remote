#!/usr/bin/env python3
"""s5c: recovery of the clustering steps that define contexts and action modes (as in the submitted analysis).
Context and mode sequences are simulated from the reference model (s5_recovery.simulate); continuous observations are
drawn around the generating context centres (SD = the robust scale of each channel) and continuous inputs from the
generating action-mode Gaussians. k-means contexts and the GMM action modes are then refitted to the synthetic data,
matched to the generating ones by optimal assignment, and compared. Output: outputs/cluster_recovery.json"""
import os, json, pickle
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
import core
import s5_recovery as s5


def main(seed=3):
    rng = np.random.default_rng(seed); recs = core.load_all(); meta = pickle.load(open(os.path.join(core.RUNS, "fold0", "setup.pkl"), "rb"))
    prm = pickle.load(open(os.path.join(core.RUNS, "fold0", "full", "params.pkl"), "rb"))
    fitted, D, lo, margs = core.fit_fold(recs, core.train_pids_for(0, recs))
    lens = [len(r["obs"]) for r in recs]; lams = [meta["lam"]["filter"][r["file_stem"]] for r in recs]
    lo_s, zs = s5.simulate(prm, fitted, D, lens, lams, rng)
    sm, ss = fitted.action_feature_scaler_mean, fitted.action_feature_scaler_scale
    syn = []
    for (ob, lab, *_), z, r in zip(lo_s, zs, recs):
        obs = fitted.context_centers_raw[z] + rng.normal(0, 1, (len(z), 4)) * fitted.obs_scale[None, :]
        feat = np.array([rng.multivariate_normal(fitted.action_gmm_means_scaled[k], fitted.action_gmm_covariances_scaled[k] + np.eye(2) * 1e-9) for k in lab]) * ss + sm
        act = np.c_[np.clip(feat[:, 0], -1, 1), np.clip(np.maximum(feat[:, 1], 0), 0, 1), np.clip(np.maximum(-feat[:, 1], 0), 0, 1)]
        syn.append(dict(obs=obs, actions=act, split="train", df=pd.DataFrame({"latency_ms": np.full(len(z), 100.0)}), file_stem=r["file_stem"], PID=r["PID"]))
    f2 = core.bm.fit_global_models(syn, margs, core.bm.parse_grid_ms("0"))
    cz_t = (fitted.context_centers_raw - fitted.obs_median) / fitted.obs_scale; cz_r = (f2.context_centers_raw - fitted.obs_median) / fitted.obs_scale
    row, col = linear_sum_assignment(((cz_t[:, None, :] - cz_r[None, :, :]) ** 2).sum(2))
    mt, mr = fitted.action_gmm_means_scaled, (f2.action_gmm_means_scaled * f2.action_feature_scaler_scale + f2.action_feature_scaler_mean - sm) / ss
    r2, c2 = linear_sum_assignment(((mt[:, None, :] - mr[None, :, :]) ** 2).sum(2))
    raw_t, raw_r = mt * ss + sm, mr * ss + sm
    res = dict(context_centers_r=float(np.corrcoef(cz_t[row].ravel(), cz_r[col].ravel())[0, 1]),
               mode_lon_r=float(np.corrcoef(raw_t[r2, 1], raw_r[c2, 1])[0, 1]), mode_steer_r=float(np.corrcoef(raw_t[r2, 0], raw_r[c2, 0])[0, 1]),
               mode_weight_vs_generating_gmm_r=float(np.corrcoef(fitted.action_gmm_weights[r2], f2.action_gmm_weights[c2])[0, 1]),
               mode_weight_vs_simulated_frequency_r=float(np.corrcoef(np.bincount(np.concatenate([x[1] for x in lo_s]), minlength=len(mt))[r2] /
                                                                      sum(len(x[1]) for x in lo_s), f2.action_gmm_weights[c2])[0, 1]), seed=seed)
    json.dump(res, open(os.path.join(core.OUT, "cluster_recovery.json"), "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
