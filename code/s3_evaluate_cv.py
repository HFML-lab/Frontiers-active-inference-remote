#!/usr/bin/env python3
"""s3: five-fold participant-level cross-validation -- assemble out-of-fold predictions for all 30 participants
and compute every evaluation statistic.
  - held-out NLL of the model, its ablations and all baselines (uniform, marginal, first-order Markov = habit only,
    MDP over context states +- previous mode, multinomial logit on observations +- previous mode, multinomial logit on the
    model's context belief + previous mode); participant-clustered bootstrap CIs; paired differences; participants improved
  - calibration (ECE), occupancy correlation, posterior-predictive checks, parameter stability across folds
  - latency (out-of-sample forward model): low/high, behaviour correlations; held-out NLL under other lambda sources
  - braking: out-of-fold model response times, severity, joint occurrence/timing (Cox model, non-response censored at 6 s)
Outputs: outputs/cv_*.csv and outputs/cv_summary.json"""
import os, sys, json, pickle, time
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, pearsonr, f_oneway
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
import core

OUT = core.OUT
VARS = ["full", "nohabit", "nolat", "noprag", "noepi"]
NB = 2000; MPH = 0.44704; rng = np.random.default_rng(0)
CH = ["distance_centerline", "heading_error", "egoSpeed", "inverse_TTC"]


def nll_of(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], core.EPS, 1.0))


def prev_of(lab, drive):
    p = np.r_[-1, lab[:-1]].copy(); p[np.r_[True, drive[1:] != drive[:-1]]] = -1; return p


def ece(P, y):
    conf = P.max(1); acc = (P.argmax(1) == y).astype(float); b = np.minimum((conf * 10).astype(int), 9)
    return float(sum(abs(conf[b == k].mean() - acc[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any()))


def first_cross(t, x, t0, thr=0.05, win=6.0):
    m = (t >= t0) & (t <= t0 + win) & (x > thr)
    return float(t[m][0] - t0) if m.any() else np.nan


def main():
    t0 = time.time(); recs = core.load_all(); stems = [r["file_stem"] for r in recs]; PID = np.array([r["PID"] for r in recs])
    rows, fold_rows, ev_rows, lam_rows, occ_pairs = [], [], [], [], []
    for fold in range(1, 6):
        meta = pickle.load(open(os.path.join(core.RUNS, f"fold{fold}", "setup.pkl"), "rb"))
        S = {v: np.load(os.path.join(core.RUNS, f"fold{fold}", v, "steps.npz")) for v in VARS}
        drive = S["full"]["drive"].astype(int); y = S["full"]["lab"].astype(int); tstep = S["full"]["t"].astype(int)
        assert np.array_equal(y, np.concatenate(meta["labels"]).astype(int))
        prev = prev_of(y, drive); istr = meta["is_train"][drive]; te = ~istr; P = meta["policy_set"].shape[0]
        nll = {v: nll_of(S[v]["q"].astype(float), y) for v in VARS}
        logE, m0 = meta["logE"], meta["m0"]
        Pm = np.where(prev[:, None] >= 0, np.exp(logE[np.maximum(prev, 0)]), np.exp(m0)[None, :]); nll["markov"] = nll_of(Pm, y)
        nll["uniform"] = np.full(len(y), np.log(P)); nll["marginal"] = -m0[y]
        ctx = np.concatenate(meta["contexts_hard"]).astype(int); Zc = int(ctx.max()) + 1
        C1 = np.ones((Zc, P)); np.add.at(C1, (ctx[istr], y[istr]), 1); C1 /= C1.sum(1, keepdims=True); nll["mdp"] = nll_of(C1[ctx], y)
        C2 = np.ones((Zc, P, P)); ok = istr & (prev >= 0); np.add.at(C2, (ctx[ok], prev[ok], y[ok]), 1); C2 /= C2.sum(2, keepdims=True)
        nll["mdp_prev"] = nll_of(np.where(prev[:, None] >= 0, C2[ctx, np.maximum(prev, 0)], C1[ctx]), y)
        ob = np.concatenate(meta["obs_bins"]).astype(int)
        enc = OneHotEncoder(handle_unknown="ignore").fit(ob[istr]); m1 = LogisticRegression(max_iter=3000).fit(enc.transform(ob[istr]), y[istr])
        nll["mnl_obs"] = nll_of(m1.predict_proba(enc.transform(ob)), y)
        pf = np.where(prev >= 0, prev, np.bincount(y[istr]).argmax())[:, None]
        X2 = np.c_[ob, pf]; enc2 = OneHotEncoder(handle_unknown="ignore").fit(X2[istr]); m2 = LogisticRegression(max_iter=3000).fit(enc2.transform(X2[istr]), y[istr])
        nll["mnl_obs_prev"] = nll_of(m2.predict_proba(enc2.transform(X2)), y)
        enc3 = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(pf[istr]); qc = S["full"]["qc"].astype(float)
        X3 = np.c_[qc, enc3.transform(pf)]; m3 = LogisticRegression(max_iter=3000).fit(X3[istr], y[istr]); nll["mnl_qz_prev"] = nll_of(m3.predict_proba(X3), y)
        Q = S["full"]["q"].astype(float)
        D = pd.DataFrame({"fold": fold, "drive": drive, "stem": np.array(stems)[drive], "PID": PID[drive], "t": tstep, "lab": y, "test": te,
                          **{f"nll_{k}": v for k, v in nll.items()}})
        D["qmax"] = Q.max(1); D["correct"] = (Q.argmax(1) == y)
        rows.append(D[D.test]); occ_obs = np.bincount(y[te], minlength=P) / te.sum(); occ_pred = Q[te].mean(0)
        occ_pairs += list(zip([fold] * P, occ_obs, occ_pred))
        # posterior-predictive check (held-out): mode from q, then (steer, lon) from the mode's Gaussian
        g_mu, g_sd = meta["gmm_mean_raw"], meta["gmm_sd_raw"]; Qt = Q[te]; Qt = Qt / Qt.sum(1, keepdims=True)
        ks = np.array([rng.choice(P, size=20, p=q) for q in Qt])
        st = rng.normal(g_mu[ks, 0], np.maximum(g_sd[ks, 0], 1e-6)); lo_ = rng.normal(g_mu[ks, 1], np.maximum(g_sd[ks, 1], 1e-6))
        act = np.vstack([recs[d]["actions"] for d in range(len(recs))])[te]
        fold_rows.append(dict(fold=fold, ece=ece(Qt, y[te]), occ_r=pearsonr(occ_obs, occ_pred)[0],
                              ppc=dict(obs=[float(np.nanmean(act[:, k])) for k in range(3)], obs_sd=[float(np.nanstd(act[:, k])) for k in range(3)],
                                       rep=[float(st.mean()), float(np.maximum(lo_, 0).mean()), float(np.maximum(-lo_, 0).mean())],
                                       rep_sd=[float(st.std()), float(np.maximum(lo_, 0).std()), float(np.maximum(-lo_, 0).std())]),
                              **{f"gamma_{v}": pickle.load(open(os.path.join(core.RUNS, f"fold{fold}", v, "params.pkl"), "rb"))["gamma"] for v in VARS},
                              best_round_full=pickle.load(open(os.path.join(core.RUNS, f"fold{fold}", "full", "params.pkl"), "rb"))["best_round"]))
        prm = pickle.load(open(os.path.join(core.RUNS, f"fold{fold}", "full", "params.pkl"), "rb"))
        for m, ch in enumerate(CH):
            c = np.asarray(prm["C"][m], float); c /= c.sum(); x = np.asarray(meta["obs_bin_centers"][m], float) * (MPH if ch == "inverse_TTC" else 1)
            mu = float((c * x).sum()); fold_rows[-1][f"pref_{ch}"] = mu; fold_rows[-1][f"prefSD_{ch}"] = float(np.sqrt((c * (x - mu) ** 2).sum()))
        # latency: out-of-sample forward model (training participants), held-out drives
        for d in np.unique(drive[te]):
            s = stems[d]; e = meta["Ed"]["filter"][s]; b = meta["block2"][s]
            lam_rows.append(dict(fold=fold, stem=s, PID=PID[d], Ed=e.mean(), Ed_low=e[b == 0].mean() if (b == 0).sum() >= 20 else np.nan,
                                 Ed_high=e[b == 1].mean() if (b == 1).sum() >= 20 else np.nan, rev=float(recs[d]["steer_rev_100"]),
                                 headway=float(recs[d]["headway_mean"]), anchor_lo=meta["anchors"]["filter"][0], anchor_hi=meta["anchors"]["filter"][1]))
        LS = np.load(os.path.join(core.RUNS, f"fold{fold}", "full", "lamsens.npz"))
        for k in LS.files:
            lam_rows.append(dict(fold=fold, lamsens=k, heldout_nll=float(LS[k][te].mean()), n=int(te.sum())))
        # braking: out-of-fold model response times
        brake_modes = np.where(meta["policy_set"][:, 2] > 0.05)[0]; pred_b = S["full"]["pred"][:, 2].astype(float); bmp = Q[:, brake_modes].sum(1)
        for d in np.unique(drive[te]):
            idx = np.where(drive == d)[0]; tM = recs[d]["simTime"][tstep[idx]]
            for ev in recs[d]["events"]:
                ev_rows.append(dict(fold=fold, stem=stems[d], PID=PID[d], sev=int(ev[1]), hrt=ev[2], loom=ev[3],
                                    mrt_exp=first_cross(tM, pred_b[idx], ev[0]), mrt_b50=first_cross(tM, bmp[idx], ev[0], 0.5)))
        print(f"fold {fold} done ({time.time() - t0:.0f}s)", flush=True)

    D = pd.concat(rows, ignore_index=True)
    D.to_csv(os.path.join(OUT, "cv_heldout_steps_nll.csv.gz"), index=False)
    models = ["uniform", "marginal", "markov", "mdp", "mdp_prev", "mnl_obs", "mnl_obs_prev", "mnl_qz_prev", "nohabit", "full", "nolat", "noprag", "noepi"]
    pids = D.PID.unique(); grp = {p: np.where(D.PID.to_numpy() == p)[0] for p in pids}
    S_ = {m: D.groupby("PID")[f"nll_{m}"].agg(["sum", "count"]) for m in models}
    B = [rng.choice(pids, len(pids)) for _ in range(NB)]
    def boot_mean(m):
        s, c = S_[m]["sum"], S_[m]["count"]; return np.percentile([s.loc[b].sum() / c.loc[b].sum() for b in B], [2.5, 97.5])
    def boot_diff(a, b_):
        sa, sb, c = S_[a]["sum"], S_[b_]["sum"], S_[a]["count"]; return np.percentile([(sa.loc[b].sum() - sb.loc[b].sum()) / c.loc[b].sum() for b in B], [2.5, 97.5])
    T = []
    for m in models:
        ci = boot_mean(m); per = D.groupby("PID")[f"nll_{m}"].mean()
        T.append(dict(model=m, nll=D[f"nll_{m}"].mean(), ci_lo=ci[0], ci_hi=ci[1], mean_prob=np.exp(-D[f"nll_{m}"]).mean(),
                      participant_sd=per.std(), participant_min=per.min(), participant_max=per.max()))
    T = pd.DataFrame(T); T.to_csv(os.path.join(OUT, "cv_model_comparison.csv"), index=False)
    C = []
    for m in [x for x in models if x != "full"]:
        ci = boot_diff(m, "full"); per = D.groupby("PID")[f"nll_{m}"].mean() - D.groupby("PID")["nll_full"].mean()
        C.append(dict(model=m, diff_vs_full=D[f"nll_{m}"].mean() - D.nll_full.mean(), ci_lo=ci[0], ci_hi=ci[1],
                      participants_full_better=int((per > 0).sum()), n_participants=len(per), wilcoxon_p=wilcoxon(per).pvalue))
    C = pd.DataFrame(C); C.to_csv(os.path.join(OUT, "cv_contrasts_vs_full.csv"), index=False)
    F = pd.DataFrame(fold_rows); F.to_csv(os.path.join(OUT, "cv_folds.csv"), index=False)
    LT = pd.DataFrame(lam_rows); LT.to_csv(os.path.join(OUT, "cv_latency.csv"), index=False)
    EV = pd.DataFrame(ev_rows); EV.to_csv(os.path.join(OUT, "cv_braking_events.csv"), index=False)
    OC = pd.DataFrame(occ_pairs, columns=["fold", "obs", "pred"])
    summ = dict(n_steps=len(D), n_participants=len(pids), ece_by_fold=F.ece.tolist(), occ_r_pooled=pearsonr(OC.obs, OC.pred)[0], occ_r_by_fold=F.occ_r.tolist())
    # calibration pooled over folds: top-label confidence vs accuracy
    conf, acc = D.qmax.to_numpy(), D.correct.to_numpy().astype(float); b = np.minimum((conf * 10).astype(int), 9)
    summ["ece_pooled"] = float(sum(abs(conf[b == k].mean() - acc[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any()))
    w = np.array([len(x) for x in [D[D.fold == f] for f in range(1, 6)]], float)
    ppc = np.array([[F.ppc[i]["obs"], F.ppc[i]["rep"], F.ppc[i]["obs_sd"], F.ppc[i]["rep_sd"]] for i in range(5)])
    summ["ppc_weighted"] = {k: (np.average(ppc[:, j, :], axis=0, weights=w)).tolist() for j, k in enumerate(["obs_mean", "rep_mean", "obs_sd", "rep_sd"])}
    # latency (held-out drives)
    L1 = LT[LT.lamsens.isna()] if "lamsens" in LT else LT
    Pb = L1.dropna(subset=["Ed_low", "Ed_high"])
    summ["latency_heldout"] = dict(n=len(Pb), low=Pb.Ed_low.mean(), high=Pb.Ed_high.mean(), high_gt_low=int((Pb.Ed_high > Pb.Ed_low).sum()),
                                   p=wilcoxon(Pb.Ed_high, Pb.Ed_low).pvalue, r_rev=pearsonr(L1.Ed, L1.rev)[0], p_rev=pearsonr(L1.Ed, L1.rev)[1],
                                   r_headway=pearsonr(L1.Ed, L1.headway)[0], p_headway=pearsonr(L1.Ed, L1.headway)[1])
    if "lamsens" in LT:
        L2 = LT.dropna(subset=["lamsens"]); g = L2.groupby("lamsens").apply(lambda x: np.average(x.heldout_nll, weights=x.n))
        summ["lamsens_heldout_nll"] = g.to_dict()
    # braking
    E = EV.copy(); E["resp"] = E.hrt.notna(); sev = ["soft", "moderate", "hard"]; br = {}
    for k, s in enumerate(sev):
        e = E[E.sev == k]
        br[s] = dict(n=len(e), human_rate=e.resp.mean(), model_rate=e.mrt_exp.notna().mean(), human_rt=e[e.resp].hrt.mean(), model_rt=e.mrt_exp.mean(),
                     model_minus_human=e.mrt_exp.mean() - e[e.resp].hrt.mean())
    rs = E[E.resp]; br["human_F"] = f_oneway(*[rs[rs.sev == k].hrt for k in range(3)])[0]
    for col in ["mrt_exp", "mrt_b50"]:
        k = E.hrt.notna() & E[col].notna(); br[f"r_{col}"] = pearsonr(E.hrt[k], E[col][k])[0]; br[f"n_{col}"] = int(k.sum())
    k = E.hrt.notna() & E.loom.notna(); br["r_loom"] = pearsonr(E.hrt[k], E.loom[k])[0]
    try:
        from statsmodels.duration.hazard_regression import PHReg
        for who, col in [("human", "hrt"), ("model", "mrt_exp")]:
            dur = E[col].fillna(6.0).clip(upper=6.0).to_numpy(); st = E[col].notna().astype(int).to_numpy()
            X = np.c_[(E.sev == 1).astype(float), (E.sev == 2).astype(float)]
            res = PHReg(dur, X, status=st).fit(groups=E.PID.to_numpy())
            br[f"cox_{who}"] = dict(HR_moderate=float(np.exp(res.params[0])), HR_hard=float(np.exp(res.params[1])),
                                    ci_moderate=np.exp(res.conf_int()[0]).tolist(), ci_hard=np.exp(res.conf_int()[1]).tolist(), p=res.pvalues.tolist())
    except Exception as ex:
        br["cox_error"] = str(ex)
    summ["braking"] = br
    json.dump(summ, open(os.path.join(OUT, "cv_summary.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 250)
    print(T.round(4).to_string(index=False)); print(C.round(4).to_string(index=False))
    print(F.drop(columns=["ppc"]).round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("ppc_weighted",)}, indent=1, default=float)[:3000])
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
