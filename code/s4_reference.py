#!/usr/bin/env python3
"""s4: interpretive results of the reference model (fold 0: fitted to all 30 participants), with the same
definitions as the submitted analyses, plus confidence intervals.
  preferences C_m; action-mode table; context states (occupancy, n, labels by the submitted rule, means with
  participant-clustered CIs) and their coupling correlations (Fisher CIs, n = 20); contexts used per drive; median
  self-transition; leave-one-channel-out influence on context belief, policy and predicted controls (Figures 2-3);
  EFE decomposition (Figure 5); latency state (causal filter) vs condition and behaviour.
Outputs: outputs/ref_*.csv and outputs/ref_summary.json"""
import os, json, pickle, time
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, pearsonr, norm
import core

OUT = core.OUT
CH = ["distance_centerline", "heading_error", "egoSpeed", "inverse_TTC"]; MPH = 0.44704; NB = 2000
rng = np.random.default_rng(7)


def js(p, q):
    p = np.clip(p, 1e-12, 1); q = np.clip(q, 1e-12, 1); m = 0.5 * (p + q)
    return 0.5 * (p * np.log(p / m)).sum(1) + 0.5 * (q * np.log(q / m)).sum(1)


def fisher(r, n):
    z = np.arctanh(r); h = norm.ppf(0.975) / np.sqrt(n - 3); return float(np.tanh(z - h)), float(np.tanh(z + h))


def cluster_ci(values_by_pid, stat=np.mean):
    """95% CI of the mean of per-drive values, resampling participants. values_by_pid: dict pid -> array of drive values."""
    pids = list(values_by_pid); bs = []
    for _ in range(NB):
        v = np.concatenate([values_by_pid[p] for p in rng.choice(pids, len(pids))]); bs.append(stat(v))
    return np.percentile(bs, [2.5, 97.5])


def main():
    t0 = time.time(); recs = core.load_all(); stems = [r["file_stem"] for r in recs]; PIDs = np.array([r["PID"] for r in recs])
    meta = pickle.load(open(os.path.join(core.RUNS, "fold0", "setup.pkl"), "rb"))
    prm = pickle.load(open(os.path.join(core.RUNS, "fold0", "full", "params.pkl"), "rb"))
    S = np.load(os.path.join(core.RUNS, "fold0", "full", "steps.npz")); L = np.load(os.path.join(core.RUNS, "fold0", "full", "loo.npz"))
    fitted, D, lo, margs = core.fit_fold(recs, core.train_pids_for(0, recs))
    drive = S["drive"].astype(int); y = S["lab"].astype(int); q = S["q"].astype(float); qc = S["qc"].astype(float); P = q.shape[1]
    pid = PIDs[drive]; obs = np.vstack([r["obs"] for r in recs]); act = np.vstack([r["actions"] for r in recs])
    ego = {r["file_stem"]: r["egoSpeed"] for r in recs}; simt = np.concatenate([r["simTime"] for r in recs])
    summ = dict(gamma=prm["gamma"], best_round=prm["best_round"], train_nll_sub=prm["train_nll_sub"],
                habit_self_transition_mean=float(np.exp(np.diag(prm["logE"])).mean()))
    # preferences
    pref = []
    for m, ch in enumerate(CH):
        c = np.asarray(prm["C"][m], float); c /= c.sum(); sc = MPH if ch == "inverse_TTC" else 1.0
        x = np.asarray(fitted.obs_bin_centers[m], float) * sc; mu = float((c * x).sum())
        pref.append(dict(channel=ch, preferred=mu, pref_sd=float(np.sqrt((c * (x - mu) ** 2).sum())), observed_mean=float(np.nanmean(obs[:, m]) * sc),
                         C=";".join(f"{v:.3f}" for v in c), bin_centers=";".join(f"{v:.4g}" for v in x)))
    pd.DataFrame(pref).to_csv(os.path.join(OUT, "ref_preferences.csv"), index=False)
    # action modes
    occ = q.mean(0); ps = fitted.policy_set
    lab_txt = [s.replace("_", " ").replace(" + ", ", ").capitalize() for s in fitted.action_component_labels]
    modes = pd.DataFrame(dict(mode=np.arange(P), description=lab_txt, steer=ps[:, 0], throttle=ps[:, 1], brake=ps[:, 2], occupancy=occ,
                              observed_frequency=np.bincount(y, minlength=P) / len(y))).sort_values("occupancy", ascending=False)
    modes.to_csv(os.path.join(OUT, "ref_action_modes.csv"), index=False)
    # context states (MAP state over all steps of all drives, as the submitted analysis)
    zmap = qc.argmax(1); Z = qc.shape[1]
    egos = np.concatenate([ego[s] for s in stems]); dt = np.r_[np.nan, np.diff(simt)]; newd = np.r_[True, drive[1:] != drive[:-1]]
    dt[newd] = np.nan; dt = np.where(dt > 0, dt, 0.05); acc_ = np.r_[np.nan, np.diff(egos)] / dt; acc_[newd] = np.nan
    jerk = np.r_[np.nan, np.diff(acc_)] / dt; jerk[newd] = np.nan; jerk[np.r_[False, newd[:-1]]] = np.nan
    risk = S["risk_m"].astype(float).sum(1); amb = S["amb_m"].astype(float).sum(1)
    prevl = np.r_[-1, y[:-1]]; prevl[newd] = -1
    logE_r = np.where(prevl[:, None] >= 0, prm["logE"][np.maximum(prevl, 0)], prm["m0"][None, :])
    negG = -prm["gamma"] * S["G"].astype(float)
    balance = np.abs((q * logE_r).sum(1)) / (np.abs((q * negG).sum(1)) + 1e-12)
    steer_sd_drive = pd.Series(act[:, 0]).groupby(drive).std()
    gs = dict(itc30=np.nanquantile(obs[:, 3], 0.30), itc60=np.nanquantile(obs[:, 3], 0.60), speed_med=np.nanmedian(obs[:, 2]),
              steer_sd_med=float(steer_sd_drive.median()), risk_med=np.median(risk), amb_med=np.median(amb), bal_med=np.median(balance),
              brake_active=float((act[:, 2] > 0.05).mean()), sd_lane=np.nanstd(obs[:, 0], ddof=1), sd_head=np.nanstd(obs[:, 1], ddof=1))
    st_rows = []
    pids_all = np.unique(pid)
    for z in range(Z):
        k = zmap == z
        row = dict(state=z, posterior_occupancy=qc[:, z].mean(), n_steps=int(k.sum()), n_drives=int(len(np.unique(drive[k]))),
                   n_participants=int(len(np.unique(pid[k]))))
        if k.sum() == 0:
            row["label"] = "unused"; st_rows.append(row); continue
        mo = np.nanmean(obs[k], 0); bm = act[k, 2].mean(); br = (act[k, 2] > 0.05).mean(); ssd = np.std(act[k, 0], ddof=1)
        rk, am, bl = risk[k].mean(), amb[k].mean(), balance[k].mean(); jsd = np.nanstd(jerk[k], ddof=1)
        labs = ["centered" if abs(mo[0]) < gs["sd_lane"] else "off-center", "aligned" if abs(mo[1]) < gs["sd_head"] else "heading-correction",
                "closing-fast" if mo[3] <= gs["itc30"] else ("opening-gap" if mo[3] >= gs["itc60"] else "steady-gap"),
                "low-speed" if mo[2] < gs["speed_med"] else "high-speed", "braking-active" if br > gs["brake_active"] else "low-brake",
                "variable-steering" if ssd > gs["steer_sd_med"] else "stable-steering", "high-risk" if rk > gs["risk_med"] else "low-risk",
                "high-ambiguity" if am > gs["amb_med"] else "low-ambiguity", "habit-dominated" if bl > gs["bal_med"] else "EFE-influenced"]
        # participant-clustered CIs of the state means
        agg = pd.DataFrame(dict(pid=pid[k], itc=obs[k, 3], prag=-risk[k], j=jerk[k])).groupby("pid")
        sums = pd.DataFrame(dict(n=agg.size(), itc=agg.itc.sum(), prag=agg.prag.sum(), j1=agg.j.apply(lambda v: np.nansum(v)),
                                 j2=agg.j.apply(lambda v: np.nansum(v ** 2)), jn=agg.j.apply(lambda v: np.isfinite(v).sum()))).reindex(pids_all).fillna(0)
        bs = []
        for _ in range(500):
            s_ = sums.loc[rng.choice(pids_all, len(pids_all))].sum(); n_ = max(s_.n, 1); jn = max(s_.jn, 2)
            bs.append((s_.itc / n_ * MPH, np.sqrt(max(s_.j2 / jn - (s_.j1 / jn) ** 2, 0) * jn / (jn - 1)) * MPH, s_.prag / n_))
        lo_, hi_ = np.nanpercentile(np.array(bs), [2.5, 97.5], axis=0)
        row.update(label="; ".join(labs), lane=mo[0], heading=mo[1], egoSpeed=mo[2], invTTC_s=mo[3] * MPH, invTTC_lo=lo_[0], invTTC_hi=hi_[0],
                   jerkSD_ms3=jsd * MPH, jerk_lo=lo_[1], jerk_hi=hi_[1], pragmatic=-rk, prag_lo=lo_[2], prag_hi=hi_[2], epistemic=-am,
                   brake_mean=bm, brake_rate=br, steer_sd=ssd, balance=bl)
        st_rows.append(row)
    ST = pd.DataFrame(st_rows).sort_values("posterior_occupancy", ascending=False); ST.to_csv(os.path.join(OUT, "ref_context_states.csv"), index=False)
    U = ST.dropna(subset=["pragmatic"]); nU = len(U); cor = {}
    for k_, x in [("egoSpeed", U.egoSpeed), ("abs_invTTC", U.invTTC_s.abs()), ("jerkSD", U.jerkSD_ms3), ("brake_mean", U.brake_mean), ("heading", U.heading)]:
        r, p = pearsonr(x, U.pragmatic); cor[k_] = dict(r=r, p=p, ci=fisher(r, nU), n=nU)
    summ["coupling"] = cor
    occ_drive = pd.DataFrame(qc).groupby(drive).mean(); summ["contexts_used_above_1pct_per_drive"] = float((occ_drive > 0.01).sum(1).mean())
    Bf = np.asarray(prm["B"], float); summ["median_self_transition"] = float(np.median(np.mean([np.diag(Bf[p]) for p in range(P)], 0)))
    # leave-one-channel-out (Figures 2-3): per-drive means, participant-clustered CIs
    fig = []; per_rows = []
    for m, ch in enumerate(CH):
        vals = dict(context_JS=js(qc, L[f"m{m}_qc"].astype(float)), policy_JS=js(q, L[f"m{m}_q"].astype(float)))
        dp = np.abs(S["pred"].astype(float) - L[f"m{m}_pred"].astype(float))
        vals.update(steer=dp[:, 0], throttle=dp[:, 1], brake=dp[:, 2])
        for k_, v in vals.items():
            per = pd.Series(v).groupby(drive).mean(); byp = {p: per[np.where(PIDs == p)[0]].to_numpy() for p in pids_all}
            per_rows += [dict(channel=ch, quantity=k_, stem=stems[d], PID=PIDs[d], value=float(val)) for d, val in per.items()]
            ci = cluster_ci(byp); fig.append(dict(channel=ch, quantity=k_, mean=per.mean(), ci_lo=ci[0], ci_hi=ci[1], n_drives=len(per)))
    FG = pd.DataFrame(fig); FG.to_csv(os.path.join(OUT, "ref_fig2_fig3_channels.csv"), index=False)
    pd.DataFrame(per_rows).to_csv(os.path.join(OUT, "ref_fig2_fig3_per_drive.csv"), index=False)
    # EFE decomposition (Figure 5): mean over all steps, participant-clustered CI
    efe = []
    for comp, arr in [("pragmatic", -S["risk_m"].astype(float)), ("epistemic", -S["amb_m"].astype(float))]:
        for m, ch in enumerate(CH):
            df = pd.DataFrame(dict(pid=pid, v=arr[:, m])).groupby("pid").v.agg(["sum", "count"])
            bs = [df.loc[b].sum()["sum"] / df.loc[b].sum()["count"] for b in [rng.choice(pids_all, len(pids_all)) for _ in range(NB)]]
            efe.append(dict(component=comp, channel=ch, mean=float(arr[:, m].mean()), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
    pd.DataFrame(efe).to_csv(os.path.join(OUT, "ref_fig5_efe.csv"), index=False)
    efe_d = [dict(component=comp, channel=ch, stem=stems[d], PID=PIDs[d], value=float(val), n=int((drive == d).sum()))
             for comp, arr in [("pragmatic", -S["risk_m"].astype(float)), ("epistemic", -S["amb_m"].astype(float))]
             for m, ch in enumerate(CH) for d, val in pd.Series(arr[:, m]).groupby(drive).mean().items()]
    pd.DataFrame(efe_d).to_csv(os.path.join(OUT, "ref_fig5_per_drive.csv"), index=False)
    # latency state (causal filter, forward model fitted to all participants)
    lat = {}
    for name in meta["Ed"]:
        rows = []
        for i, s in enumerate(stems):
            e, b = meta["Ed"][name][s], meta["block2"][s]
            rows.append(dict(stem=s, Ed=e.mean(), lo=e[b == 0].mean() if (b == 0).sum() >= 20 else np.nan, hi=e[b == 1].mean() if (b == 1).sum() >= 20 else np.nan,
                             rev=float(recs[i]["steer_rev_100"]), headway=float(recs[i]["headway_mean"])))
        T = pd.DataFrame(rows); Pb = T.dropna(subset=["lo", "hi"])
        lat[name] = dict(n=len(Pb), low=Pb.lo.mean(), high=Pb.hi.mean(), shift=(Pb.hi - Pb.lo).mean(), high_gt_low=int((Pb.hi > Pb.lo).sum()),
                         p=wilcoxon(Pb.hi, Pb.lo).pvalue, mean=T.Ed.mean(), sd=T.Ed.std(), r_rev=pearsonr(T.Ed, T.rev)[0], p_rev=pearsonr(T.Ed, T.rev)[1],
                         r_rev_ci=fisher(pearsonr(T.Ed, T.rev)[0], len(T)), r_headway=pearsonr(T.Ed, T.headway)[0], p_headway=pearsonr(T.Ed, T.headway)[1],
                         anchors=meta["anchors"][name])
    summ["latency"] = lat
    json.dump(summ, open(os.path.join(OUT, "ref_summary.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(pref)[["channel", "preferred", "pref_sd", "observed_mean"]].round(4).to_string(index=False))
    print(modes.round(3).to_string(index=False))
    print(ST[["state", "label", "posterior_occupancy", "n_steps", "invTTC_s", "jerkSD_ms3", "pragmatic"]].round(3).to_string(index=False))
    print(FG.round(4).to_string(index=False))
    print(json.dumps(summ, indent=1, default=float)[:4000]); print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
