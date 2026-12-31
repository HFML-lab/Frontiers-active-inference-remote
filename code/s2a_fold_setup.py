#!/usr/bin/env python3
"""s2a: per fold (0 = all 30 participants, reference model; 1-5 = cross-validation folds),
everything that is fitted on the training participants before the IRL training:
  latency forward model (W, SIG), latency series E[d]_t for every drive (causal filter rho .95 = main; filter rho .90/.98,
  evidence weight x0.5/x2, past-only 10 s window and the submitted centred window = sensitivity), lambda anchors,
  habit counts, and the fold's discretization metadata (modes, GMM components, contexts, bins) for the evaluation.
Output: runs/fold<k>/setup.pkl"""
import os, sys, time, pickle
import numpy as np
import core

LAT_VARIANTS = {"filter": dict(variant="filter", rho=0.95, w=core.KAPPA / core.NWIN),
                "filter_rho90": dict(variant="filter", rho=0.90, w=core.KAPPA / core.NWIN),
                "filter_rho98": dict(variant="filter", rho=0.98, w=core.KAPPA / core.NWIN),
                "filter_w0.5": dict(variant="filter", rho=0.95, w=0.5 * core.KAPPA / core.NWIN),
                "filter_w2": dict(variant="filter", rho=0.95, w=2 * core.KAPPA / core.NWIN),
                "back10": dict(variant="back10"), "centered": dict(variant="centered")}


def main(fold_list):
    recs = core.load_all()
    for fold in fold_list:
        t0 = time.time(); out = os.path.join(core.RUNS, f"fold{fold}"); os.makedirs(out, exist_ok=True)
        tp = core.train_pids_for(fold, recs)
        fitted, D, lo, margs = core.fit_fold(recs, tp)
        W, SIG = core.fit_latency_forward(recs)
        Ed, lam, anchors, blk = {}, {}, {}, {}
        for name, kw in LAT_VARIANTS.items():
            e = {}
            for r in recs:
                e[r["file_stem"]], blk[r["file_stem"]] = core.latency_series(r, W, SIG, **kw)
            l, a = core.lambda_from_Ed(recs, e, blk)
            Ed[name], lam[name], anchors[name] = e, l, a
        P = fitted.policy_set.shape[0]
        logE, m0 = core.habit_counts(lo, recs, P)
        sm, ss = fitted.action_feature_scaler_mean, fitted.action_feature_scaler_scale
        gmm_mean_raw = fitted.action_gmm_means_scaled * ss[None, :] + sm[None, :]
        gmm_sd_raw = np.sqrt(np.stack([np.diag(c) for c in fitted.action_gmm_covariances_scaled])) * ss[None, :]
        meta = dict(fold=fold, train_pids=sorted(tp), stems=[r["file_stem"] for r in recs], PID=[r["PID"] for r in recs],
                    is_train=np.array([r["split"] == "train" for r in recs]), labels=[np.asarray(x[1]) for x in lo],
                    obs_bins=[np.asarray(x[0]) for x in lo],
                    contexts_hard=[core.bm.assign_nearest_context(core.bm.standardize_obs(r["obs"], fitted.obs_median, fitted.obs_scale),
                                                                    fitted.context_centers_z) for r in recs],
                    policy_set=fitted.policy_set, gmm_mean_raw=gmm_mean_raw, gmm_sd_raw=gmm_sd_raw,
                    gmm_weights=fitted.action_gmm_weights, obs_bin_centers=fitted.obs_bin_centers, obs_edges=fitted.obs_edges,
                    context_centers_raw=fitted.context_centers_raw, context_prior=fitted.context_prior,
                    W=W, SIG=SIG, Ed=Ed, lam=lam, anchors=anchors, block2=blk, logE=logE, m0=m0, D=D,
                    B_counts=fitted.B_context_by_policy)
        with open(os.path.join(out, "setup.pkl"), "wb") as f:
            pickle.dump(meta, f)
        a = anchors["filter"]
        print(f"fold {fold}: {len(tp)} training participants; anchors (filter) {a[0]:.1f}/{a[1]:.1f} ms; "
              f"habit self-transition mean {np.exp(np.diag(logE)).mean():.2f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [0, 1, 2, 3, 4, 5])
