#!/usr/bin/env python3
"""s5: parameter recovery.
(1) Model parameters: synthetic drives are generated from the reference model (fold 0) with the real drives' lengths
    and latency signals: contexts evolve under B(lambda_t) given the selected mode, observations are drawn from A_m,
    the agent filters its context belief and selects modes from q(pi) = softmax(ln E(pi | pi_t-1) - gamma G). The
    model is then retrained on the synthetic drives, initialized from counts as for the recorded drives (contexts
    assigned from the observations, not taken from the simulation), and the recovered
    C_m, gamma, B_z, E and A_m are compared with the generating values.
(2) Latency state d_t: 100 Hz command-response data are generated from the real control inputs with the imposed
    end-to-end latency (control latency + 120 ms camera delay, clipped to the 0-400 ms grid) and the fitted forward
    model, and the causal filter's E[d]_t is compared with the true latency.
usage: s5_recovery.py SEED       Output: runs/recovery/seed<k>.pkl"""
import os, sys, pickle, time
import numpy as np, torch
import core

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))


def simulate(prm, fitted, D, lens, lams, rng):
    A = [np.asarray(a, float) / np.asarray(a, float).sum(0, keepdims=True) for a in prm["A"]]; M = len(A)
    C = [np.asarray(c, float) / np.asarray(c, float).sum() for c in prm["C"]]; logC = [np.log(c.clip(min=core.EPS)) for c in C]
    B = np.asarray(prm["B"], float); B /= B.sum(1, keepdims=True); logB = np.log(np.clip(B, core.EPS, None))
    gam = prm["gamma"]; logE, m0 = prm["logE"], prm["m0"]; P, Z = B.shape[0], B.shape[1]
    Hm = np.stack([-(a * np.log(a.clip(min=core.EPS))).sum(0) for a in A], 1)
    Dz = np.asarray(fitted.context_prior, float); Dz /= Dz.sum()
    lo, ztrue = [], []
    for n, lam in zip(lens, lams):
        ob = np.zeros((n, M), int); lab = np.zeros(n, int); zt = np.zeros(n, int); qc = Dz.copy(); z = rng.choice(Z, p=Dz)
        for t in range(n):
            Lb = logB + (lam[t] - 0.5) * D; Lb -= Lb.max(1, keepdims=True); Bt = np.exp(Lb); Bt /= Bt.sum(1, keepdims=True)
            if t > 0:
                z = rng.choice(Z, p=Bt[lab[t - 1]][:, z]); qc = Bt[lab[t - 1]] @ qc; qc = np.maximum(qc, core.EPS); qc /= qc.sum()
            zt[t] = z; ob[t] = [rng.choice(A[m].shape[0], p=A[m][:, z]) for m in range(M)]
            like = np.prod([A[m][ob[t, m], :] for m in range(M)], 0); qc = qc * np.maximum(like, core.EPS); qc /= qc.sum()
            Q1 = np.einsum("pij,j->pi", Bt, qc); Q2 = np.einsum("pij,pj->pi", Bt, Q1); G = np.zeros(P)
            for m in range(M):
                for Q in (Q1, Q2):
                    qo = Q @ A[m].T; qo /= qo.sum(1, keepdims=True); G += np.sum(qo * (np.log(qo.clip(min=core.EPS)) - logC[m][None, :]), 1) / core.H
                G += (Q1 + Q2) @ Hm[:, m] / core.H
            Lq = -gam * G + (logE[lab[t - 1]] if t > 0 else m0); pq = np.exp(Lq - Lq.max()); pq /= pq.sum()
            lab[t] = rng.choice(P, p=pq)
        lo.append((ob, lab, None, ob, 1)); ztrue.append(zt)
    return lo, ztrue


def main(seed):
    t0 = time.time(); rng = np.random.default_rng(seed); out = os.path.join(core.RUNS, "recovery"); os.makedirs(out, exist_ok=True)
    recs = core.load_all(); meta = pickle.load(open(os.path.join(core.RUNS, "fold0", "setup.pkl"), "rb"))
    prm = pickle.load(open(os.path.join(core.RUNS, "fold0", "full", "params.pkl"), "rb"))
    fitted, D, lo_real, margs = core.fit_fold(recs, core.train_pids_for(0, recs))
    lens = [len(r["obs"]) for r in recs]; lams = [meta["lam"]["filter"][r["file_stem"]] for r in recs]
    lo, ztrue = simulate(prm, fitted, D, lens, lams, rng)
    print(f"simulated {len(lo)} drives ({time.time() - t0:.0f}s)", flush=True)
    # count-based initialization, as for the recorded drives: each step is assigned to the nearest k-means context. The
    # simulation yields binned observations, so a value recorded in the same bin is drawn for each channel first.
    M = len(prm["A"]); P, Z = np.asarray(prm["B"]).shape[:2]
    Acnt = [np.full((np.asarray(prm["A"][m]).shape[0], Z), 0.5) for m in range(M)]; Bcnt = np.full((P, Z, Z), 0.5)
    rng_init = np.random.default_rng([seed, 1]); bins = np.vstack([x[0] for x in lo_real]); vals = np.vstack([r["obs"] for r in recs])
    pool = [[vals[bins[:, m] == b, m] for b in range(Acnt[m].shape[0])] for m in range(M)]
    usage = np.zeros((P, Z, Z)); agree = []
    for (ob, lab, *_), zt in zip(lo, ztrue):
        np.add.at(usage, (lab[:-1], zt[1:], zt[:-1]), 1); x = np.zeros(ob.shape)
        for m in range(M):
            for b in np.unique(ob[:, m]):
                i = ob[:, m] == b; x[i, m] = rng_init.choice(pool[m][b], i.sum())
        zh = core.bm.assign_nearest_context(core.bm.standardize_obs(x, fitted.obs_median, fitted.obs_scale), fitted.context_centers_z)
        agree.append(zh == zt)
        for m in range(M):
            np.add.at(Acnt[m], (ob[:, m], zh), 1)
        np.add.at(Bcnt, (lab[:-1], zh[1:], zh[:-1]), 1)
    f2 = fitted; f2.A = [a / a.sum(0, keepdims=True) for a in Acnt]; f2.B_context_by_policy = Bcnt / Bcnt.sum(1, keepdims=True)
    for r in recs:
        r["split"] = "train"
    logE, m0 = core.habit_counts(lo, recs, P)
    train_obs = np.vstack([r["obs"] for r in recs])
    rec_ = core.train(f2, D, lo, lams, logE, m0, dict(core.VARIANTS["full"]), train_obs, log=lambda s: print(s, flush=True))
    res = dict(seed=seed, true=dict(gamma=prm["gamma"], C=prm["C"], B=prm["B"], A=prm["A"], logE=prm["logE"]),
               recovered=dict(gamma=rec_["gamma"], C=rec_["C"], B=rec_["B"], A=rec_["A"], logE=logE),
               init=dict(A=f2.A, B=f2.B_context_by_policy), usage=usage, init_agreement=float(np.concatenate(agree).mean()),
               mode_freq=np.bincount(np.concatenate([x[1] for x in lo]), minlength=P))
    # (2) latency state recovery with the real control inputs
    W, SIG = meta["W"], meta["SIG"]; lat = []
    for r in recs:
        A100 = r["A100"].astype(float); n = len(A100); st100 = r["st100"]
        lm2 = r["latency_ms"]; i2 = np.clip(np.searchsorted(r["simTime"], st100), 0, len(lm2) - 1)
        d_true = np.clip(np.nan_to_num(lm2[i2], nan=np.nanmedian(lm2)) + 120.0, 0, 400); Lk = np.round(d_true / 10).astype(int)
        O = np.full((n, 4), np.nan); k = np.arange(n); ok = k - Lk >= 0
        a = np.where(ok[:, None], A100[np.clip(k - Lk, 0, n - 1)], np.nan)
        O[ok] = a[ok] @ W.T + rng.normal(0, 1, (ok.sum(), 4)) * SIG[None, :]
        r2 = dict(r); r2["O100"] = O.astype(np.float32)
        E, blk = core.latency_series(r2, W, SIG, "filter")
        d2 = d_true[np.clip(np.searchsorted(st100, r["simTime"]), 0, n - 1)]
        lat.append(dict(stem=r["file_stem"], r=float(np.corrcoef(E, d2)[0, 1]) if np.std(E) > 0 else np.nan, bias=float(np.mean(E - d2)),
                        mae=float(np.mean(np.abs(E - d2))), rmse=float(np.sqrt(np.mean((E - d2) ** 2))),
                        true_low=float(d2[blk == 0].mean()) if (blk == 0).any() else np.nan, true_high=float(d2[blk == 1].mean()) if (blk == 1).any() else np.nan,
                        est_low=float(E[blk == 0].mean()) if (blk == 0).any() else np.nan, est_high=float(E[blk == 1].mean()) if (blk == 1).any() else np.nan))
    res["latency"] = lat
    pickle.dump(res, open(os.path.join(out, f"seed{seed}.pkl"), "wb"))
    print(f"done seed {seed}: gamma true {prm['gamma']:.3f} recovered {rec_['gamma']:.3f} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
