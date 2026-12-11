#!/usr/bin/env python3
"""s1: behavioural analyses that need only the data (no model).
(1) Latency manipulation: for every drive with both latency blocks (at least 100 samples each), on the 20 Hz stream,
    mean headway, steering-reversal rate (sign changes of the steering derivative), mean ego speed and brake rate (share
    of samples with brake input > 0.05) under low and high latency; Wilcoxon signed-rank test across drives.
(2) Serial dependence of the 2 Hz commands (all 99 drives): lag-1 autocorrelation of steering and of the longitudinal
    command (throttle - brake), and the variance the four observation channels explain beyond a within-drive AR(1)
    model of the command (incremental R^2).
Output: outputs/behavior_latency_blocks.csv (per drive), outputs/behavior_summary.json"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import core


def reversal_rate(x):
    x = x[np.isfinite(x)]; s = np.sign(np.diff(x))
    return np.mean(s[1:] != s[:-1]) if len(s) > 2 else np.nan


def ar1_increment(cmd, X):
    y = cmd[1:]; lag = cmd[:-1]; Xl = X[1:]
    m = np.isfinite(y) & np.isfinite(lag) & np.isfinite(Xl).all(1)
    y, lag, Xl = y[m], lag[m], Xl[m]
    if len(y) < 10:
        return np.nan

    def r2(P):
        P = np.column_stack([np.ones(len(y)), P]); b, *_ = np.linalg.lstsq(P, y, rcond=None)
        return 1 - np.sum((y - P @ b) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
    return r2(np.column_stack([lag, Xl])) - r2(lag.reshape(-1, 1))


def main():
    recs = core.load_all(); summ = {}
    # (1) latency manipulation, 20 Hz stream
    rows = []
    for r in recs:
        lo, hi = r["hz20_block"] == 0, r["hz20_block"] == 1
        if lo.sum() < 100 or hi.sum() < 100:
            continue
        rows.append(dict(stem=r["file_stem"], PID=r["PID"],
                         headway_low=np.nanmean(r["hz20_headway"][lo]), headway_high=np.nanmean(r["hz20_headway"][hi]),
                         reversals_low=reversal_rate(r["hz20_steer"][lo]), reversals_high=reversal_rate(r["hz20_steer"][hi]),
                         speed_low=np.nanmean(r["hz20_speed"][lo]), speed_high=np.nanmean(r["hz20_speed"][hi]),
                         brake_rate_low=np.mean(r["hz20_brake"][lo] > 0.05), brake_rate_high=np.mean(r["hz20_brake"][hi] > 0.05)))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(core.OUT, "behavior_latency_blocks.csv"), index=False)
    print(f"latency manipulation: {len(T)} drives with both latency blocks")
    summ["latency_blocks"] = dict(n_drives=len(T))
    for k in ["headway", "reversals", "speed", "brake_rate"]:
        p = float(wilcoxon(T[f"{k}_low"], T[f"{k}_high"]).pvalue)
        summ["latency_blocks"][k] = dict(low=float(T[f"{k}_low"].mean()), high=float(T[f"{k}_high"].mean()), wilcoxon_p=p)
        print(f"  {k:10s} low {T[f'{k}_low'].mean():8.4f}   high {T[f'{k}_high'].mean():8.4f}   Wilcoxon p = {p:.4f}")
    # (2) serial dependence, 2 Hz decision stream
    acs, acl, irs, irl = [], [], [], []
    for r in recs:
        A, X = r["actions"], r["obs"]
        for cmd, ac, ir in [(A[:, 0], acs, irs), (A[:, 1] - A[:, 2], acl, irl)]:
            v = cmd[np.isfinite(cmd)]
            if len(v) > 5:
                ac.append(np.corrcoef(v[:-1], v[1:])[0, 1])
            ir.append(ar1_increment(cmd, X))
    summ["serial_dependence"] = dict(n_drives=len(recs), lag1_autocorr_steer=float(np.nanmean(acs)), lag1_autocorr_longitudinal=float(np.nanmean(acl)),
                                     incremental_R2_steer=float(np.nanmean(irs)), incremental_R2_longitudinal=float(np.nanmean(irl)))
    print(f"serial dependence ({len(recs)} drives): lag-1 autocorrelation steering {np.nanmean(acs):.2f}, longitudinal {np.nanmean(acl):.2f}; "
          f"incremental R2 over AR(1) steering {np.nanmean(irs):.3f}, longitudinal {np.nanmean(irl):.3f}")
    json.dump(summ, open(os.path.join(core.OUT, "behavior_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
