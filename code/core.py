#!/usr/bin/env python3
"""Revised model (v2) core: data, per-fold fitting, causal latency filter, habit prior, training, forward pass.

Re-implements the submitted model's computations compactly -- training as in the submitted refit_currentframe.py,
the forward pass as in FactorizedOutcomeAIF.run -- and adds, each behind a switch:
  habit   learned first-order habit prior E(pi_t | pi_t-1) (add-one-smoothed transition counts of the training drives)
  blend   latency-blended context dynamics B(lambda_t) also during training (submitted: base kernel in training, blend
          added afterwards); B(lambda) = colsoftmax(log B + (lambda - 1/2) D), D = empirical low/high log-ratio (clipped)
  prag / epi   pragmatic (risk) and epistemic (ambiguity) terms of the EFE
  effort  submitted effort term w_eff * (throttle + brake); removed in v2 (kept only to validate against v1)
Latency: causal Bayes filter over d with explicit B_d (rho on the diagonal, 1 - rho spread with a Gaussian kernel, SD
50 ms; per-sample evidence weight w = kappa / 1000), forward model and lambda anchors fitted on the training drives.
With these changes switched off, this code reproduced the submitted model's outputs (the check needs those
outputs and is not part of this package)."""
import os, sys, glob, math
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PKG = os.path.dirname(HERE)
import base_model as bm                                       # noqa: E402  (parts of the submitted model, unchanged)

EPS = 1e-12
H = 2
DATA = os.environ.get("AIF_DATA", os.path.join(PKG, "data", "drives"))   # one file per drive
RUNS = os.environ.get("AIF_RUNS", os.path.join(PKG, "runs"))            # fitted models (s2a, s2b, s3b, s5)
OUT = os.environ.get("AIF_OUT", os.path.join(PKG, "outputs"))           # result tables
os.makedirs(OUT, exist_ok=True)
DV = np.arange(0, 401, 50).astype(float)
LAGS = np.round(DV / 10.0).astype(int)
KAPPA, NWIN = 8.0, 1000
LAM_STEP = 0.05                                   # lambda_t is evaluated on a 0.05 grid (21 levels)
LEV = np.round(np.arange(0, 1.0 + 1e-9, LAM_STEP), 2)


def quantize_lambda(lam):
    return np.round(np.round(np.asarray(lam, float) / LAM_STEP) * LAM_STEP, 2)
VARIANTS = {"full": dict(habit=True, blend=True, prag=True, epi=True),
            "nohabit": dict(habit=False, blend=True, prag=True, epi=True),
            "nolat": dict(habit=True, blend=False, prag=True, epi=True),
            "noprag": dict(habit=True, blend=True, prag=False, epi=True),
            "noepi": dict(habit=True, blend=True, prag=True, epi=False)}


# ------------------------------------------------------------------------------------------------ data
def load_all():
    """All recordings, sorted by file name: data/drives/<participant>_<session>.npz, participants P01-P30, sessions
    delay1-delay3 (a few sessions were recorded in two or three files: suffixes _long, _short). No demographic or
    questionnaire data. Arrays in each file:
      obs, actions, simTime, latency_ms, egoSpeed -- 2 Hz decision steps (0.5 s). obs: lane offset, heading error,
          ego speed (mph), inverse TTC (relative speed / headway, clipped; x 0.44704 gives 1/s); actions: steering,
          throttle and brake input; simTime: s; latency_ms: control latency logged by the simulator; egoSpeed: vehicle
          speed (mph), for jerk
      st100, A100, O100, block100 -- 100 Hz command-response data for the latency filter: time (s); steering, throttle
          and brake input; per-sample changes of lane offset, heading, speed and relative speed / headway; latency
          block (0 low, 1 high, -1 none)
      hz20_block, hz20_steer, hz20_brake, hz20_speed, hz20_headway -- 20 Hz signals for the low- versus high-latency
          comparison of behaviour (s1); block coded as block100
      events -- lead-vehicle decelerations, one row each: onset (s); severity (0 soft, 1 moderate, 2 hard); human
          brake-response time within 6 s (NaN: no response); peak looming (most negative inverse TTC within 1 s)
      steer_rev_100, headway_mean -- steering-reversal rate and mean headway of the recording
      stem, PID -- recording and participant codes"""
    recs = []
    for f in sorted(glob.glob(os.path.join(DATA, "*.npz"))):
        z = np.load(f)
        r = {k: z[k] for k in z.files}
        for k in ("stem", "PID"):
            r[k] = str(r[k])
        r["file_stem"] = r["stem"]
        r["obs_fine"], r["fine_ratio"] = r["obs"], 1      # context evidence at each 2 Hz step = the current observation
        r["df"] = pd.DataFrame({"simTime": r["simTime"], "latency_ms": r["latency_ms"]})
        recs.append(r)
    return recs


def folds():
    F = pd.read_csv(os.path.join(PKG, "data", "folds.csv"))
    return {int(k): set(g.PID) for k, g in F.groupby("fold")}


def train_pids_for(fold, recs):
    allp = {r["PID"] for r in recs}
    if fold == 0:                                   # reference model: all participants
        return allp
    return allp - folds()[fold]


# ------------------------------------------------------------------------------------------------ global fit
def fit_fold(recs, train_pids, **over):
    """Discretization, contexts, action modes, count initializations and the latency tilt D on the training drives."""
    for r in recs:
        r["split"] = "train" if r["PID"] in train_pids else "test"
    margs = bm.make_args(**over)
    fitted = bm.fit_global_models(recs, margs, bm.parse_grid_ms("0"))
    D = np.log(np.clip(fitted.B_context_high, EPS, None)) - np.log(np.clip(fitted.B_context_low, EPS, None))
    lo = bm.labels_obs2(fitted, recs)
    return fitted, D, lo, margs


def habit_counts(lo, recs, P, alpha=1.0):
    cnt = np.full((P, P), alpha); marg = np.full(P, alpha)
    for (ob, lab, act, obf, ratio), r in zip(lo, recs):
        if r["split"] != "train":
            continue
        np.add.at(cnt, (lab[:-1], lab[1:]), 1); np.add.at(marg, lab, 1)
    return np.log(cnt / cnt.sum(1, keepdims=True)), np.log(marg / marg.sum())


def logE_rows(lab, logE, m0):
    prev = np.r_[-1, lab[:-1]]
    return np.where(prev[:, None] >= 0, logE[np.maximum(prev, 0)], m0[None, :])


# ------------------------------------------------------------------------------------------------ latency
def fit_latency_forward(recs):
    """Per-channel linear forward model (as latency_state.fit_forward) on the training drives."""
    XX = [[] for _ in range(4)]; YY = [[] for _ in range(4)]
    for r in recs:
        if r["split"] != "train":
            continue
        A = r["A100"].astype(float); O = r["O100"].astype(float)
        for L in LAGS:
            a = A[:len(A) - L] if L > 0 else A; Y = O[L:] if L > 0 else O
            ok = np.isfinite(a).all(1) & np.isfinite(Y).all(1)
            a, Y = a[ok][::5], Y[ok][::5]
            for m in range(4):
                XX[m].append(a); YY[m].append(Y[:, m])
    W, SIG = [], []
    for m in range(4):
        X = np.vstack(XX[m]); y = np.concatenate(YY[m]); w = np.linalg.lstsq(X, y, rcond=None)[0]
        W.append(w); SIG.append(np.std(y - X @ w) + 1e-9)
    return np.array(W), np.array(SIG)


def make_Bd(rho, sd=50.0):
    G = np.exp(-0.5 * ((DV[:, None] - DV[None, :]) / sd) ** 2); np.fill_diagonal(G, 0.0)
    G = G / G.sum(0, keepdims=True)
    return rho * np.eye(len(DV)) + (1 - rho) * G


def _sample_ll(A, O, W, SIG):
    n = len(A); ll = np.zeros((n, len(LAGS))); ok = np.zeros((n, len(LAGS)), bool)
    for l, L in enumerate(LAGS):
        a = A[:n - L] if L else A; Y = O[L:] if L else O
        good = np.isfinite(a).all(1) & np.isfinite(Y).all(1)
        v = np.zeros(len(a)); v[good] = np.sum(-((Y[good] - a[good] @ W.T) ** 2) / (2 * SIG ** 2), 1)
        ll[L:, l] = v; ok[L:, l] = good
    cs = np.vstack([np.zeros((1, len(LAGS))), np.cumsum(ll * ok, 0)]); cn = np.vstack([np.zeros((1, len(LAGS))), np.cumsum(ok, 0)])
    return cs, cn


def _window_Ed(cs, cn, i0, i1, min_ok=100):
    m = np.full(len(LAGS), -1e9)
    for l, L in enumerate(LAGS):
        a = min(i0 + L, i1); nn = cn[i1, l] - cn[a, l]
        if nn >= min_ok:
            m[l] = (cs[i1, l] - cs[a, l]) / nn
    if not (m > -1e9).any():
        return np.nan
    w = np.exp(KAPPA * (m - m.max())); w /= w.sum()
    return float((w * DV).sum())


def latency_series(r, W, SIG, variant="filter", rho=0.95, w=KAPPA / NWIN):
    """E[d]_t at the 2 Hz decision steps and the latency block at those steps (0 low, 1 high, -1 none)."""
    st100 = r["st100"]; A = r["A100"].astype(float); O = r["O100"].astype(float); n = len(A)
    cs, cn = _sample_ll(A, O, W, SIG)
    st2 = r["simTime"]
    idx = np.array([int(np.searchsorted(st100, t)) if np.isfinite(t) else -1 for t in st2])
    E = np.full(len(st2), np.nan)
    if variant == "filter":
        Bd = make_Bd(rho); q = np.ones(len(DV)) / len(DV); last = 0
        for k, i in enumerate(idx):
            if i < 0:
                continue
            hi_ = max(last, i - 1); ev = cs[hi_] - cs[last]; last = hi_
            lg = np.log(np.maximum(Bd @ q, 1e-300)) + w * ev; q = np.exp(lg - lg.max()); q /= q.sum()
            E[k] = float(q @ DV)
    else:
        for k, i in enumerate(idx):
            if i < 0:
                continue
            if variant == "centered":
                E[k] = _window_Ed(cs, cn, max(0, i - 500), min(n, i + 500))
            elif variant == "back10":
                E[k] = _window_Ed(cs, cn, max(0, i - NWIN), max(0, i - 1))
    E = pd.Series(E).ffill()
    if variant == "centered":
        E = E.bfill()
    E = E.to_numpy().copy(); E[~np.isfinite(E)] = DV.mean()
    blk = np.array([r["block100"][min(i, n - 1)] if i >= 0 else -1 for i in idx], dtype=int)
    return E, blk


def lambda_from_Ed(recs, Ed, blk):
    lows, highs = [], []
    for r in recs:
        if r["split"] != "train":
            continue
        e, b = Ed[r["file_stem"]], blk[r["file_stem"]]
        if (b == 0).sum() >= 20 and (b == 1).sum() >= 20:
            lows.append(e[b == 0].mean()); highs.append(e[b == 1].mean())
    lo, hi = float(np.mean(lows)), float(np.mean(highs))
    return {s: np.clip((e - lo) / (hi - lo), 0.0, 1.0) for s, e in Ed.items()}, (lo, hi)


# ------------------------------------------------------------------------------------------------ training
def _blend_np(logB_p, D_p, lam):
    L = logB_p + (lam - 0.5) * D_p
    L = L - L.max(0, keepdims=True); B = np.exp(L)
    return B / B.sum(0, keepdims=True)


def beliefs(An, Bn, D, lo_list, lam_list, Dz, blend):
    """Context beliefs on the training drives (as refit_currentframe.beliefs_latency2, single latency state)."""
    Z = len(Dz); M = len(An); logBn = np.log(np.clip(Bn, EPS, None))
    QC, AI, ON, PV, LT, LN = [], [], [], [], [], []
    for (ob, lab, act, obf, ratio), lam in zip(lo_list, lam_list):
        n = len(lab); b = Dz.copy()
        for t in range(n):
            if t > 0:
                p = lab[t - 1]
                Bt = _blend_np(logBn[p], D[p], lam[t]) if blend else Bn[p]
                b = Bt @ b; b = np.maximum(b, EPS); b /= b.sum()
            fine = int(round(t * ratio)); like = np.ones(Z)
            for m in range(M):
                like = like * An[m][obf[fine, m], :]
            b = like * b; b /= max(b.sum(), EPS)
            if t < n - 1:
                QC.append(b.copy()); AI.append(int(lab[t])); ON.append(ob[t + 1].copy())
                PV.append(int(lab[t - 1]) if t > 0 else -1); LT.append(lam[t]); LN.append(lam[t + 1])
    return (np.asarray(QC), np.asarray(AI, np.int64), np.asarray(ON, np.int64), np.asarray(PV, np.int64),
            np.asarray(LT, float), np.asarray(LN, float))


def _blend_levels_t(logBn, Dt):
    lev = torch.tensor(LEV, dtype=torch.float32)
    return torch.softmax(logBn.unsqueeze(0) + (lev - 0.5).view(-1, 1, 1, 1) * Dt.unsqueeze(0), dim=2)   # [L, K, Z, Z]


def _efe_logits_t(opts, logC, lg_gamma, w_eff, As, logBn, Dt, qc0, lt_idx, logE_r, effort):
    """lt_idx: lambda level of each row; rows must be sorted by level (blend) so that each level is one segment."""
    N, K, Z = qc0.shape[0], logBn.shape[0], logBn.shape[1]
    h_all = sum(-(Am * torch.log(Am.clamp_min(EPS))).sum(0) for Am in As)
    if opts["blend"]:
        Blev = _blend_levels_t(logBn, Dt)
        levs, counts = torch.unique_consecutive(lt_idx, return_counts=True)
    else:
        Bc = torch.exp(logBn)
    Qc = qc0.unsqueeze(1).expand(N, K, Z).contiguous()
    risk = torch.zeros(N, K); amb = torch.zeros(N, K)
    logC_l = [torch.log_softmax(c, 0) for c in logC] if opts["prag"] else None
    for _ in range(H):
        if opts["blend"]:
            Qc = torch.cat([torch.einsum("kij,nkj->nki", Blev[l], s) for l, s in zip(levs.tolist(), torch.split(Qc, counts.tolist()))], 0)
        else:
            Qc = torch.einsum("kij,nkj->nki", Bc, Qc)
        if opts["epi"]:
            amb = amb + torch.einsum("nkz,z->nk", Qc, h_all)
        if opts["prag"]:
            for m, Am in enumerate(As):
                qo = torch.einsum("nkz,bz->nkb", Qc, Am); qo = qo / qo.sum(-1, keepdim=True).clamp_min(EPS)
                risk = risk + (qo * (torch.log(qo.clamp_min(EPS)) - logC_l[m].view(1, 1, -1))).sum(-1)
    G = risk / H + amb / H
    if opts.get("effort"):
        G = G + w_eff * effort.view(1, -1)
    L = -torch.exp(lg_gamma) * G
    if opts["habit"]:
        L = L + logE_r
    return L


def _obs_ll_t(opts, As, logBn, Dt, qc0, A_idx, ln_idx, ON):
    if opts["blend"]:
        Bsel = _blend_levels_t(logBn, Dt)[ln_idx, A_idx]
    else:
        Bsel = torch.exp(logBn)[A_idx]
    pnext = torch.einsum("nij,nj->ni", Bsel, qc0); prodO = torch.ones_like(pnext)
    for m, Am in enumerate(As):
        prodO = prodO * Am[ON[:, m], :]
    return torch.log((prodO * pnext).sum(1).clamp_min(EPS)).mean()


def train(fitted, D, lo_tr, lam_tr, logE, m0, opts, train_obs, rounds=12, steps=250, bs=8000, lr=0.05, log=print, handC=None):
    """IRL training as refit_currentframe.fit_run, with the v2 switches. Returns dict of fitted parameters.
    train_obs: raw 2 Hz observations of the training drives (for the preference initialization, as in the submitted fit)."""
    M = len(fitted.A); Dz = np.asarray(fitted.context_prior, float); Dz = Dz / Dz.sum()
    effort = torch.tensor(fitted.policy_set[:, 1] + fitted.policy_set[:, 2], dtype=torch.float32)
    handC = bm.make_preferences(fitted.obs_bin_centers, train_obs) if handC is None else handC
    logC = [torch.log(torch.tensor(handC[m], dtype=torch.float32).clamp_min(1e-4)).requires_grad_(True) for m in range(M)]
    lg_gamma = torch.zeros(1, requires_grad=True); w_eff = torch.zeros(1, requires_grad=bool(opts.get("effort")))
    logA = [torch.log(torch.tensor(np.asarray(fitted.A[m], float), dtype=torch.float32).clamp_min(1e-6)).requires_grad_(True) for m in range(M)]
    logBc = torch.log(torch.tensor(np.asarray(fitted.B_context_by_policy, float), dtype=torch.float32).clamp_min(1e-6)).requires_grad_(True)
    Dt = torch.tensor(D, dtype=torch.float32)
    params = ([c for c in logC] if opts["prag"] else []) + [lg_gamma] + ([w_eff] if opts.get("effort") else []) + logA + [logBc]
    opt = torch.optim.Adam(params, lr=lr); rng = np.random.default_rng(0)
    soft = lambda: ([torch.softmax(a, 0) for a in logA], torch.log_softmax(logBc, 1))
    with torch.no_grad():
        As, logBn = soft(); An = [a.numpy().astype(float) for a in As]; Bn = torch.exp(logBn).numpy().astype(float)
    best = None
    for rd in range(rounds):
        QC, AI, ON, PV, LT, LN = beliefs(An, Bn, D, lo_tr, lam_tr, Dz, opts["blend"])
        LE = np.where(PV[:, None] >= 0, logE[np.maximum(PV, 0)], m0[None, :])
        QCt = torch.tensor(QC, dtype=torch.float32); AIt = torch.tensor(AI); ONt = torch.tensor(ON)
        lt_i = np.rint(LT / LAM_STEP).astype(np.int64); ln_i = np.rint(LN / LAM_STEP).astype(np.int64)
        LTt = torch.tensor(lt_i); LNt = torch.tensor(ln_i); LEt = torch.tensor(LE, dtype=torch.float32)
        N = len(AI)
        srt = (lambda ix: ix[np.argsort(lt_i[ix], kind="stable")]) if opts["blend"] else (lambda ix: ix)
        for st in range(steps):
            idx = torch.tensor(srt(rng.integers(0, N, size=min(bs, N)))); opt.zero_grad()
            As, logBn = soft()
            logits = _efe_logits_t(opts, logC, lg_gamma, w_eff, As, logBn, Dt, QCt[idx], LTt[idx], LEt[idx], effort)
            loss = -torch.log_softmax(logits, 1)[torch.arange(len(idx)), AIt[idx]].mean()
            loss = loss - bm.LAM * _obs_ll_t(opts, As, logBn, Dt, QCt[idx], AIt[idx], LNt[idx], ONt[idx])
            loss.backward(); opt.step()
        with torch.no_grad():
            As, logBn = soft(); An = [a.numpy().astype(float) for a in As]; Bn = torch.exp(logBn).numpy().astype(float)
            ii = torch.tensor(srt(rng.integers(0, N, size=min(20000, N))))
            tr = -torch.log_softmax(_efe_logits_t(opts, logC, lg_gamma, w_eff, As, logBn, Dt, QCt[ii], LTt[ii], LEt[ii], effort), 1)[
                torch.arange(len(ii)), AIt[ii]].mean().item()
        if best is None or tr < best[0]:
            best = (tr, [torch.softmax(c.detach(), 0).numpy().astype(float) for c in logC], float(torch.exp(lg_gamma.detach())),
                    float(w_eff.detach()), [a.copy() for a in An], Bn.copy(), rd)
        log(f"  round {rd}: train NLL~{tr:.4f} gamma={float(torch.exp(lg_gamma)):.3f} w_eff={float(w_eff):.2f} (N={N})")
    log(f"  -> keeping best round {best[6]}: train NLL~{best[0]:.4f} gamma={best[2]:.3f}")
    return dict(C=best[1], gamma=best[2], w_eff=best[3], A=best[4], B=best[5], best_round=best[6], train_nll_sub=best[0])


# ------------------------------------------------------------------------------------------------ forward
def forward(params, fitted, D, lo_r, lam, logE_r, opts, active=None, w_eff=0.0):
    """Forward pass over one drive (as FactorizedOutcomeAIF.run). Returns per-step arrays."""
    A = [np.asarray(a, float) for a in params["A"]]; M = len(A)
    A = [a / a.sum(0, keepdims=True).clip(min=EPS) for a in A]
    C = [np.asarray(c, float) / np.asarray(c, float).sum() for c in params["C"]]
    logC = [np.log(c.clip(min=EPS)) for c in C]
    B = np.asarray(params["B"], float); B = B / B.sum(1, keepdims=True).clip(min=EPS); logB = np.log(np.clip(B, EPS, None))
    gam = float(params["gamma"]); P, Z = B.shape[0], B.shape[1]
    act = list(range(M)) if active is None else list(active)
    Hm = np.stack([-(a * np.log(a.clip(min=EPS))).sum(0) for a in A], 1)       # [Z, M]
    effort = fitted.policy_set[:, 1] + fitted.policy_set[:, 2]
    Dz = np.asarray(fitted.context_prior, float); Dz = Dz / Dz.sum()
    ob, lab, actn, obf, ratio = lo_r; n = len(lab)
    out = {k: np.zeros((n, w)) for k, w in [("q", P), ("qc", Z), ("G", P), ("risk_m", M), ("amb_m", M), ("pred", 3)]}
    qc = Dz.copy()
    for t in range(n):
        if opts["blend"]:
            Lb = logB + (lam[t] - 0.5) * D; Lb = Lb - Lb.max(1, keepdims=True); Bt = np.exp(Lb); Bt /= Bt.sum(1, keepdims=True).clip(min=EPS)
        else:
            Bt = B
        if t > 0:
            qc = Bt[lab[t - 1]] @ qc; qc = np.maximum(qc, EPS); qc = qc / qc.sum()
        fine = int(round(t * ratio)); like = np.ones(Z)
        for m in act:
            like = like * A[m][obf[fine, m], :]
        qc = qc * np.maximum(like, EPS); qc = qc / qc.sum().clip(min=EPS)
        Q1 = np.einsum("pij,j->pi", Bt, qc); Q2 = np.einsum("pij,pj->pi", Bt, Q1)
        risk_m = np.zeros((P, M)); amb_m = np.zeros((P, M))
        for m in act:
            kl = 0.0
            for Q in (Q1, Q2):
                qo = Q @ A[m].T; qo = qo / qo.sum(1, keepdims=True).clip(min=EPS)
                kl = kl + np.sum(qo * (np.log(qo.clip(min=EPS)) - logC[m][None, :]), 1)
            risk_m[:, m] = kl / H
            amb_m[:, m] = (Q1 + Q2) @ Hm[:, m] / H
        G = (risk_m.sum(1) if opts["prag"] else 0.0) + (amb_m.sum(1) if opts["epi"] else 0.0) + w_eff * effort
        L = -gam * G + (logE_r[t] if opts["habit"] else 0.0)
        q = np.exp(L - L.max()); q /= q.sum()
        out["q"][t] = q; out["qc"][t] = qc; out["G"][t] = G
        out["risk_m"][t] = q @ risk_m; out["amb_m"][t] = q @ amb_m; out["pred"][t] = q @ fitted.policy_set
    out["lab"] = np.asarray(lab, int)
    return out
