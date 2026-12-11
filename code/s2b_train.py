#!/usr/bin/env python3
"""s2b: train one model variant on one fold and run it forward on every drive.
usage: s2b_train.py FOLD VARIANT [--contexts N] [--bins N] [--modes N] [--joint]
  VARIANT in core.VARIANTS (full, nohabit, nolat, noprag, noepi); --contexts/--bins/--modes/--joint = sensitivity settings
  (--joint replaces ego speed and inverse TTC by one joint channel).
Outputs in runs/fold<k>/<variant><suffix>/: params.pkl, steps.npz, train.log;
for the reference model (fold 0, full, default settings) also leave-one-channel-out passes (loo.npz), and for every
full-model run held-out NLL under alternative lambda sources (lamsens.npz)."""
import os, sys, time, pickle, argparse
from types import SimpleNamespace
import numpy as np, torch
import core

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))


def joint_transform(fitted, lo, recs, nb):
    """Replace channels 2 (ego speed) and 3 (inverse TTC) by one joint channel with nb*nb bins."""
    j = lambda b: np.c_[b[:, 0], b[:, 1], b[:, 2] * nb + b[:, 3]]
    lo2 = [(j(ob), lab, act, j(obf), ratio) for ob, lab, act, obf, ratio in lo]
    Z = len(fitted.context_prior); cnt = np.full((nb * nb, Z), 0.5)
    for r, (ob, *_ ) in zip(recs, lo2):
        if r["split"] != "train":
            continue
        z = core.bm.assign_nearest_context(core.bm.standardize_obs(r["obs"], fitted.obs_median, fitted.obs_scale), fitted.context_centers_z)
        np.add.at(cnt, (ob[:, 2], z), 1)
    f2 = SimpleNamespace(**{k: getattr(fitted, k) for k in fitted.__dataclass_fields__}) if hasattr(fitted, "__dataclass_fields__") else SimpleNamespace(**vars(fitted))
    f2.A = [fitted.A[0], fitted.A[1], cnt / cnt.sum(0, keepdims=True)]
    return f2, lo2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("fold", type=int); ap.add_argument("variant")
    ap.add_argument("--contexts", type=int); ap.add_argument("--bins", type=int); ap.add_argument("--modes", type=int)
    ap.add_argument("--joint", action="store_true"); a = ap.parse_args()
    over = {k: v for k, v in [("num_contexts", a.contexts), ("obs_bins", a.bins), ("action_gmm_components", a.modes)] if v}
    suffix = "".join(f"_{k}{v}" for k, v in [("ctx", a.contexts), ("bins", a.bins), ("modes", a.modes)] if v) + ("_joint" if a.joint else "")
    out = os.path.join(core.RUNS, f"fold{a.fold}", a.variant + suffix); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "steps.npz")):
        print("exists", out); return
    logf = open(os.path.join(out, "train.log"), "w")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    t0 = time.time()
    recs = core.load_all()
    setup = pickle.load(open(os.path.join(core.RUNS, f"fold{a.fold}", "setup.pkl"), "rb"))
    tp = core.train_pids_for(a.fold, recs)
    fitted, D, lo, margs = core.fit_fold(recs, tp, **over)
    handC = None
    tr = [i for i, r in enumerate(recs) if r["split"] == "train"]
    train_obs = np.vstack([recs[i]["obs"] for i in tr])
    if a.joint:
        nb = int(margs.obs_bins); fitted, lo = joint_transform(fitted, lo, recs, nb)
        h = core.bm.make_preferences(fitted.obs_bin_centers, train_obs)
        hj = np.outer(h[2], h[3]).ravel(); handC = [h[0], h[1], hj / hj.sum()]
    P = fitted.policy_set.shape[0]
    logE, m0 = core.habit_counts(lo, recs, P)
    opts = dict(core.VARIANTS[a.variant])
    lam = ({k: core.quantize_lambda(v) for k, v in setup["lam"]["filter"].items()} if opts["blend"]
           else {r["file_stem"]: np.full(len(r["obs"]), 0.5) for r in recs})
    log(f"fold {a.fold} variant {a.variant}{suffix}: {len(tr)} training drives; opts {opts}; setup {time.time() - t0:.0f}s")
    params = core.train(fitted, D, [lo[i] for i in tr], [lam[recs[i]["file_stem"]] for i in tr], logE, m0, opts, train_obs,
                        log=log, handC=handC)
    params.update(logE=logE, m0=m0, opts=opts, over=over, joint=a.joint, policy_set=fitted.policy_set, D=D,
                  context_prior=fitted.context_prior, obs_bin_centers=fitted.obs_bin_centers, train_minutes=(time.time() - t0) / 60)
    pickle.dump(params, open(os.path.join(out, "params.pkl"), "wb"))
    log(f"trained ({time.time() - t0:.0f}s); forward on all drives ...")
    outs = []
    for i, r in enumerate(recs):
        lr_ = core.logE_rows(lo[i][1], logE, m0)
        outs.append(core.forward(params, fitted, D, lo[i], lam[r["file_stem"]], lr_, opts))
    cat = lambda k: np.concatenate([o[k] for o in outs]).astype(np.float32 if k != "lab" else np.int16)
    drive = np.concatenate([np.full(len(o["lab"]), i, np.int16) for i, o in enumerate(outs)])
    tstep = np.concatenate([np.arange(len(o["lab"]), dtype=np.int32) for o in outs])
    lamv = np.concatenate([np.asarray(lam[r["file_stem"]], np.float32) for r in recs])
    np.savez_compressed(os.path.join(out, "steps.npz"), drive=drive, t=tstep, lab=cat("lab"), q=cat("q"), qc=cat("qc"), G=cat("G"),
                        risk_m=cat("risk_m"), amb_m=cat("amb_m"), pred=cat("pred"), lam=lamv,
                        is_train=np.array([recs[i]["split"] == "train" for i in drive]))
    y = cat("lab").astype(int); q = cat("q"); nll = -np.log(np.maximum(q[np.arange(len(y)), y], core.EPS))
    te = np.array([recs[i]["split"] != "train" for i in drive])
    log(f"forward done ({time.time() - t0:.0f}s): NLL train {nll[~te].mean():.4f}" + (f"  held-out {nll[te].mean():.4f}" if te.any() else ""))
    if a.variant == "full" and not over and not a.joint:
        sens = {}
        for name in ["back10", "centered", "filter_rho90", "filter_rho98", "filter_w0.5", "filter_w2"]:
            L2 = {k: core.quantize_lambda(v) for k, v in setup["lam"][name].items()}
            nl = [core.forward(params, fitted, D, lo[i], L2[r["file_stem"]], core.logE_rows(lo[i][1], logE, m0), opts)
                  for i, r in enumerate(recs)]
            qq = np.concatenate([o["q"] for o in nl]); sens[name] = -np.log(np.maximum(qq[np.arange(len(y)), y], core.EPS)).astype(np.float32)
        np.savez_compressed(os.path.join(out, "lamsens.npz"), base=nll.astype(np.float32), **sens)
        log(f"lambda-source sensitivity done ({time.time() - t0:.0f}s)")
    if a.fold == 0 and a.variant == "full" and not over and not a.joint:
        M = len(params["A"]); res = {}
        for m in range(M):
            act = [k for k in range(M) if k != m]
            lo_out = [core.forward(params, fitted, D, lo[i], lam[r["file_stem"]], core.logE_rows(lo[i][1], logE, m0), opts, active=act)
                      for i, r in enumerate(recs)]
            for k in ("q", "qc", "pred"):
                res[f"m{m}_{k}"] = np.concatenate([o[k] for o in lo_out]).astype(np.float32)
        np.savez_compressed(os.path.join(out, "loo.npz"), **res)
        log(f"leave-one-channel-out done ({time.time() - t0:.0f}s)")
    log(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
