#!/usr/bin/env python3
"""[reference-model contexts and modes (all 30 participants), all 99 drives]
Does latency actually change the context DYNAMICS B_z^pi? (the natural home for latency)

Not a prediction test -- a direct fact about real behavior: controlling for the starting context
z' AND the action mode pi, does the next-context distribution P(z | z', pi) differ between low and
high latency by more than chance?

NULL (fair): shuffle the low/high label WITHIN each operator's own session (preserving that
session's low/high counts), then aggregate all operators exactly as the real comparison does. This
removes between-operator variance and sampling noise from both signal and null, isolating latency.
We report the real between-condition JS, the null mean+-sd over permutations, and a z-score.

POSITIVE CONTROL: occupancy P(z|cond) is independently known to shift with latency (bigger gaps).
Its z should be clearly positive -- proof the method detects a real latency effect -- against which
the dynamics z is compared. If dynamics z ~ 0 while occupancy z >> 0, latency lives in occupancy,
not in B_z^pi.

Contexts/policies assigned exactly as the model does; count-based transitions from data.
Output: outputs/occupancy_vs_dynamics.json (and the printed summary)
"""
import os, sys, json, numpy as np, pandas as pd
import core

LAT_HI = 120.0; NPERM = 60; MINC_P = 15
rng = np.random.default_rng(0)


def build():
    recs = core.load_all()
    fitted, D, lo, margs = core.fit_fold(recs, core.train_pids_for(0, recs))
    return fitted, recs, margs.num_contexts


def seqs(rec, f):
    obs_z = core.bm.standardize_obs(rec["obs"], f.obs_median, f.obs_scale)
    ctx = core.bm.assign_nearest_context(obs_z, f.context_centers_z)
    pol = core.bm.assign_policy(rec["actions"], f.policy_set, f.action_scale,
                            f.action_feature_scaler_mean, f.action_feature_scaler_scale,
                            f.action_gmm_weights, f.action_gmm_means_scaled, f.action_gmm_covariances_scaled)
    lm = pd.to_numeric(rec["df"]["latency_ms"], errors="coerce").rolling(9, center=True, min_periods=1).median().to_numpy()
    return np.asarray(ctx, int), np.asarray(pol, int), np.asarray(lm > LAT_HI, bool)


def js(p, q):
    p = p / max(p.sum(), 1e-12); q = q / max(q.sum(), 1e-12); m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(np.clip(a, 1e-12, 1) * np.log2(np.clip(a, 1e-12, 1) / np.clip(b, 1e-12, 1)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def wjs_policy(Tlo, Thi, minc):
    P, C, _ = Tlo.shape; num = den = 0.0; n = 0
    for pi in range(P):
        for prev in range(C):
            na, nb = Tlo[pi, :, prev].sum(), Thi[pi, :, prev].sum()
            if na < minc or nb < minc: continue
            w = na + nb; num += w * js(Tlo[pi, :, prev], Thi[pi, :, prev]); den += w; n += 1
    return num / max(den, 1), n


def main():
    f, recs, C = build()
    P = f.policy_set.shape[0]; PCC = P * C * C
    sess = []
    for r in recs:
        ctx, pol, hi = seqs(r, f)
        if len(ctx) < 3: continue
        lin = pol[:-1] * C * C + ctx[1:] * C + ctx[:-1]     # transition linear idx (len-1,)
        sess.append((ctx, hi, lin))
    print(f"\ncontexts={C} policies={P}  sessions={len(sess)}  "
          f"low steps={sum(int((~h).sum()) for _,h,_ in sess)} high steps={sum(int(h.sum()) for _,h,_ in sess)}")

    def accum(hi_of):
        Tlo = np.zeros(PCC); Thi = np.zeros(PCC); olo = np.zeros(C); ohi = np.zeros(C)
        for (ctx, hi, lin) in sess:
            h = hi_of(hi); a = h[:-1]
            np.add.at(Tlo, lin[~a], 1.0); np.add.at(Thi, lin[a], 1.0)
            np.add.at(olo, ctx[~h], 1.0); np.add.at(ohi, ctx[h], 1.0)
        return Tlo.reshape(P, C, C), Thi.reshape(P, C, C), olo, ohi

    Tlo, Thi, olo, ohi = accum(lambda hi: hi)
    tr_b = wjs_policy(Tlo, Thi, MINC_P); occ_b = js(olo, ohi)
    trn = []; occn = []
    for _ in range(NPERM):
        Tl, Th, ol, oh = accum(lambda hi: rng.permutation(hi))
        trn.append(wjs_policy(Tl, Th, MINC_P)[0]); occn.append(js(ol, oh))
    trn = np.array(trn); occn = np.array(occn)
    zt = (tr_b[0] - trn.mean()) / max(trn.std(), 1e-12)
    zo = (occ_b - occn.mean()) / max(occn.std(), 1e-12)
    st = lambda T: float(np.trace(T.sum(0)) / max(T.sum(), 1))

    print("\n============  d -> B_z^pi : does latency change the DYNAMICS?  ============")
    print(f"NULL = within-operator label shuffle, {NPERM} perms; z = (real - null_mean)/null_sd\n")
    print(f"POSITIVE CONTROL  occupancy P(z|cond)     real JS={occ_b:.5f}  null={occn.mean():.5f}±{occn.std():.5f}  z={zo:+.1f}")
    print(f"TEST  B_z^pi  P(z_next|z,pi)              real JS={tr_b[0]:.5f}  null={trn.mean():.5f}±{trn.std():.5f}  z={zt:+.1f}   (cells={tr_b[1]})")
    print(f"\ndescriptive: self-transition rate  low={st(Tlo):.3f} high={st(Thi):.3f}")
    print("\nread: occupancy z should be clearly POSITIVE (known margin shift). If the B_z^pi z is")
    print("~0 (real JS inside the null band) while occupancy z is large, the real dynamics do NOT")
    print("depend on latency -> latency-independent B_z^pi reflects reality, no dynamics lever on")
    print("action. If B_z^pi z is also large, latency genuinely belongs in the dynamics.")
    json.dump(dict(occupancy=dict(js=float(occ_b), null_mean=float(occn.mean()), null_sd=float(occn.std()), z=float(zo)),
                   dynamics=dict(js=float(tr_b[0]), null_mean=float(trn.mean()), null_sd=float(trn.std()), z=float(zt), cells=int(tr_b[1])),
                   self_transition=dict(low=st(Tlo), high=st(Thi)), n_permutations=NPERM),
              open(os.path.join(core.OUT, "occupancy_vs_dynamics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
