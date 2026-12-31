#!/usr/bin/env python3
"""s3b: ablations of the decision components with perception held fixed.
For each cross-validation fold, the full model's observation model A, context dynamics B(lambda) and context beliefs are
kept; only the decision parameters are refit on the training participants (full-batch L-BFGS):
  full        preferences C and precision gamma
  noprag      gamma only (pragmatic value removed)
  noepi       C and gamma (epistemic value removed)
  habit only  no EFE (= the first-order Markov baseline)
and evaluated on the held-out participants. This complements the fully retrained ablations (s2b), in which A and B are
re-learned for each ablated model and can absorb the role of a removed term.
usage: s3b_fixed_perception_ablation.py FOLD     Output: runs/fold<k>/fixedperc.npz"""
import os, sys, math, pickle, time
import numpy as np, torch
import core

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))


def pieces(prm, fitted, D, lo_r, lam):
    """Per step: predicted context distributions Q1, Q2 [P, Z] (after the belief update) and ambiguity per policy."""
    A = [np.asarray(a, float) / np.asarray(a, float).sum(0, keepdims=True) for a in prm["A"]]; M = len(A)
    B = np.asarray(prm["B"], float); B /= B.sum(1, keepdims=True); logB = np.log(np.clip(B, core.EPS, None))
    Hm = np.stack([-(a * np.log(a.clip(min=core.EPS))).sum(0) for a in A], 1)
    Dz = np.asarray(fitted.context_prior, float); Dz /= Dz.sum()
    ob, lab, act, obf, ratio = lo_r; n = len(lab); P, Z = B.shape[0], B.shape[1]
    Q1s = np.zeros((n, P, Z), np.float32); Q2s = np.zeros((n, P, Z), np.float32); amb = np.zeros((n, P), np.float32); qc = Dz.copy()
    for t in range(n):
        Lb = logB + (lam[t] - 0.5) * D; Lb -= Lb.max(1, keepdims=True); Bt = np.exp(Lb); Bt /= Bt.sum(1, keepdims=True)
        if t > 0:
            qc = Bt[lab[t - 1]] @ qc; qc = np.maximum(qc, core.EPS); qc /= qc.sum()
        fine = int(round(t * ratio)); like = np.ones(Z)
        for m in range(M):
            like = like * A[m][obf[fine, m], :]
        qc = qc * np.maximum(like, core.EPS); qc /= qc.sum()
        Q1 = np.einsum("pij,j->pi", Bt, qc); Q2 = np.einsum("pij,pj->pi", Bt, Q1)
        Q1s[t], Q2s[t] = Q1, Q2; amb[t] = ((Q1 + Q2) @ Hm).sum(1) / core.H
    return Q1s, Q2s, amb


def main(fold):
    t0 = time.time(); R = os.path.join(core.RUNS, f"fold{fold}")
    recs = core.load_all(); setup = pickle.load(open(os.path.join(R, "setup.pkl"), "rb"))
    prm = pickle.load(open(os.path.join(R, "full", "params.pkl"), "rb"))
    fitted, D, lo, margs = core.fit_fold(recs, core.train_pids_for(fold, recs))
    lam = {k: core.quantize_lambda(v) for k, v in setup["lam"]["filter"].items()}
    Q1, Q2, AM, Y, PREV, TR = [], [], [], [], [], []
    for i, r in enumerate(recs):
        a, b, c = pieces(prm, fitted, D, lo[i], lam[r["file_stem"]]); Q1.append(a); Q2.append(b); AM.append(c)
        y = np.asarray(lo[i][1], int); Y.append(y); PREV.append(np.r_[-1, y[:-1]]); TR.append(np.full(len(y), r["split"] == "train"))
    Q1 = torch.tensor(np.concatenate(Q1)); Q2 = torch.tensor(np.concatenate(Q2)); AMt = torch.tensor(np.concatenate(AM), dtype=torch.float64)
    Y = np.concatenate(Y); PREV = np.concatenate(PREV); TR = np.concatenate(TR)
    LE = torch.tensor(np.where(PREV[:, None] >= 0, prm["logE"][np.maximum(PREV, 0)], prm["m0"][None, :]), dtype=torch.float64)
    A = [torch.tensor(np.asarray(a, float) / np.asarray(a, float).sum(0, keepdims=True), dtype=torch.float32) for a in prm["A"]]
    print(f"fold {fold}: pieces computed ({time.time() - t0:.0f}s)", flush=True)
    # predicted outcome distributions per modality and horizon step (C-independent): [N, P, bins] x 2
    QO = [[(Q @ Am.T) for Q in (Q1, Q2)] for Am in A]
    QO = [[(q / q.sum(-1, keepdim=True).clamp_min(1e-12)).double() for q in pair] for pair in QO]
    ENT = sum(sum((q * torch.log(q.clamp_min(1e-12))).sum(-1) for q in pair) for pair in QO) / core.H   # [N, P]
    y_t = torch.tensor(Y)
    idx_tr, idx_te = np.where(TR)[0], np.where(~TR)[0]

    def G_of(logC, prag, epi, rows):
        G = torch.zeros(len(rows), Q1.shape[1], dtype=torch.float64)
        if prag:
            G = G + ENT[rows] - sum(sum(torch.einsum("npb,b->np", q[rows], torch.log_softmax(logC[m], 0)) for q in pair) for m, pair in enumerate(QO)) / core.H
        if epi:
            G = G + AMt[rows]
        return G

    res = {}
    for name, prag, epi, efe in [("full", True, True, True), ("noprag", False, True, True), ("noepi", True, False, True), ("habit", False, False, False)]:
        logC = [torch.tensor(np.log(np.asarray(c, float) / np.asarray(c, float).sum()), dtype=torch.float64, requires_grad=prag) for c in prm["C"]]
        lg = torch.tensor(math.log(max(prm["gamma"], 1e-3)), dtype=torch.float64, requires_grad=efe)
        free = ([*logC] if prag else []) + ([lg] if efe else [])
        rtr = torch.tensor(idx_tr)
        if free:
            opt = torch.optim.LBFGS(free, lr=1, max_iter=300, tolerance_grad=1e-9, tolerance_change=1e-12, history_size=30, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad(); L = LE[rtr] - torch.exp(lg) * G_of(logC, prag, epi, rtr)
                loss = torch.nn.functional.cross_entropy(L, y_t[rtr]); loss.backward(); return loss
            opt.step(closure)
        with torch.no_grad():
            rows = torch.arange(len(Y))
            L = LE - (torch.exp(lg) * G_of(logC, prag, epi, rows) if efe else 0)
            nll = torch.nn.functional.cross_entropy(L, y_t, reduction="none").numpy()
        res[name] = nll.astype(np.float32); res[f"{name}_gamma"] = float(torch.exp(lg)) if efe else 0.0
        print(f"  {name:7s} gamma {res[f'{name}_gamma']:.3f}  train {nll[idx_tr].mean():.4f}  held-out {nll[idx_te].mean():.4f}", flush=True)
    np.savez(os.path.join(R, "fixedperc.npz"), is_train=TR, **res)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(int(sys.argv[1]))
