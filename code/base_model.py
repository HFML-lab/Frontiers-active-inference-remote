#!/usr/bin/env python3
# =============================================================================
#  base_model.py -- the parts of the submitted model that the revised model reuses unchanged:
#    observation bins, context k-means, action-mode GMM, count-based initialization of A and B,
#    the empirical low/high-latency tilt of B, and the initial preferences.
# =============================================================================
"""Definitions copied verbatim from the submitted model's code; the only change is that the module prefix `aif.` was
dropped where the three files referred to each other:
  latency_sensitive_factorized_aif_20context.py   FittedModels and the functions it uses below
  run_unified_aif_batch.py                        fit_global_models (discretization, clustering, count initialization)
  refit_currentframe.py                           H, LAM, DELAY, make_args (model settings), labels_obs2
Observation channels (columns of `obs` in data/drives): lane offset (distance to the centerline), heading error,
ego speed (mph) and inverse TTC (relative speed / headway, clipped); the submitted code selects these four with
AIF_OBS_MODE=invttc, the setting used throughout."""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

OBS_NAMES = ["distance_centerline", "heading_error", "egoSpeed", "inverse_TTC"]
EPS = 1e-12
H = 2; LAM = 1.0                                      # H=2: real-time-matched 1 s planning at 2 Hz
DELAY = "0"                                           # current-frame context: single latency state at 0 lag


# ---------------------------------------------------- from latency_sensitive_factorized_aif_20context.py
@dataclass
class FittedModels:
    obs_median: np.ndarray
    obs_scale: np.ndarray
    context_centers_z: np.ndarray
    context_centers_raw: np.ndarray
    obs_edges: List[np.ndarray]
    obs_bin_centers: List[np.ndarray]
    A: List[np.ndarray]  # each A_m: [n_bins, n_contexts]
    C_pref: List[np.ndarray]  # each C_m: [n_bins]
    B_context_by_policy: np.ndarray  # [n_policies, n_contexts, n_contexts]
    B_delay: np.ndarray  # [n_delay, n_delay]
    context_prior: np.ndarray
    delay_prior: np.ndarray
    policy_set: np.ndarray  # [n_policy, 3]
    action_scale: np.ndarray
    action_sigma: np.ndarray
    action_model: str
    action_feature_scaler_mean: np.ndarray
    action_feature_scaler_scale: np.ndarray
    action_gmm_weights: np.ndarray
    action_gmm_means_scaled: np.ndarray
    action_gmm_covariances_scaled: np.ndarray
    action_component_counts: np.ndarray
    action_component_labels: List[str]
    policy_train_labels: np.ndarray
    context_train_labels: np.ndarray
    B_context_low: Optional[np.ndarray] = None    # [P,C,C] low-latency context dynamics
    B_context_high: Optional[np.ndarray] = None   # [P,C,C] high-latency context dynamics


def robust_scale(x: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    q75 = np.nanpercentile(x, 75, axis=0)
    q25 = np.nanpercentile(x, 25, axis=0)
    iqr = (q75 - q25) / 1.349
    std = np.nanstd(x, axis=0)
    s = np.where(np.isfinite(iqr) & (iqr > floor), iqr, std)
    s = np.where(np.isfinite(s) & (s > floor), s, 1.0)
    return s.astype(np.float64)


def parse_grid_ms(s: str) -> np.ndarray:
    vals = [float(v.strip()) for v in s.split(",") if v.strip()]
    if not vals:
        raise ValueError("Empty delay grid")
    return np.asarray(vals, dtype=np.float64)


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=axis, keepdims=True).clip(min=EPS)


def standardize_obs(obs: np.ndarray, median: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (obs - median[None, :]) / scale[None, :].clip(min=EPS)


def simple_kmeans(x: np.ndarray, k: int, seed: int, iters: int = 80) -> Tuple[np.ndarray, np.ndarray]:
    """Small dependency-free k-means for context prototypes."""
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    if n < k:
        raise ValueError(f"Need at least k={k} rows for k-means, got {n}")

    # Robust initialization: pick quantile-spread points along the first principal-ish direction.
    direction = np.nan_to_num(x, copy=True)
    scores = direction @ np.linspace(1.0, 2.0, x.shape[1])
    order = np.argsort(scores)
    init_idx = order[np.linspace(0, n - 1, k).astype(int)]
    # Add small random replacement if duplicates occur.
    if len(np.unique(init_idx)) < k:
        init_idx = rng.choice(n, size=k, replace=False)
    centers = x[init_idx].copy()

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max(iters, 1)):
        d2 = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centers[j] = np.mean(x[mask], axis=0)
            else:
                centers[j] = x[rng.integers(0, n)]
    return centers, labels


def assign_nearest_context(obs_z: np.ndarray, centers_z: np.ndarray) -> np.ndarray:
    d2 = np.sum((obs_z[:, None, :] - centers_z[None, :, :]) ** 2, axis=2)
    return np.argmin(d2, axis=1).astype(np.int64)


def make_obs_bins(train_obs: np.ndarray, n_bins: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    edges: List[np.ndarray] = []
    centers: List[np.ndarray] = []
    for j in range(train_obs.shape[1]):
        x = train_obs[:, j]
        x = x[np.isfinite(x)]
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        e = np.quantile(x, qs)
        if len(np.unique(np.round(e, 12))) < n_bins + 1:
            lo = float(np.nanmin(x))
            hi = float(np.nanmax(x))
            if abs(hi - lo) < 1e-9:
                hi = lo + 1.0
            e = np.linspace(lo, hi, n_bins + 1)
        # Extend open edges for digitize stability.
        e = e.astype(np.float64)
        e[0] = -np.inf
        e[-1] = np.inf
        edges.append(e)
        finite_e = e.copy()
        finite_x = train_obs[:, j][np.isfinite(train_obs[:, j])]
        finite_e[0] = np.nanmin(finite_x)
        finite_e[-1] = np.nanmax(finite_x)
        centers.append(0.5 * (finite_e[:-1] + finite_e[1:]))
    return edges, centers


def discretize_obs(obs: np.ndarray, edges: List[np.ndarray]) -> np.ndarray:
    bins = []
    for j, e in enumerate(edges):
        # np.digitize with internal cutpoints returns 0..n_bins-1
        cut = e[1:-1]
        b = np.digitize(obs[:, j], cut, right=False)
        b = np.clip(b, 0, len(e) - 2)
        bins.append(b.astype(np.int64))
    return np.stack(bins, axis=1)


def fit_observation_model(
    obs_bins_train: np.ndarray,
    context_train: np.ndarray,
    n_contexts: int,
    n_bins: int,
    alpha: float,
) -> List[np.ndarray]:
    A = []
    for m in range(obs_bins_train.shape[1]):
        counts = np.full((n_bins, n_contexts), float(alpha), dtype=np.float64)
        for b, c in zip(obs_bins_train[:, m], context_train):
            counts[int(b), int(c)] += 1.0
        A_m = counts / counts.sum(axis=0, keepdims=True).clip(min=EPS)
        A.append(A_m)
    return A


def make_preferences(
    obs_bin_centers: List[np.ndarray],
    train_obs: np.ndarray,
    sharpness: float = 1.0,
) -> List[np.ndarray]:
    """Build modality-level preferred outcome distributions C_m.

    Preferences are intentionally simple and interpretable:
      centerline -> 0
      heading -> 0
      speed -> median observed speed
      headway -> 70th percentile observed headway (safe/open but not infinite)
      relative_speed -> 0

    For non-default observation sets (e.g. the 4-channel inverse-TTC set) a generic
    Gaussian-around-median preference is used; these are only initial values because the
    preferences are subsequently learned by inverse RL (V0_IRL / V0_IRL_invTTC).
    """
    if train_obs.shape[1] != 5:
        C = []
        for m, centers in enumerate(obs_bin_centers):
            med = float(np.nanmedian(train_obs[:, m])); sc = max(float(np.nanstd(train_obs[:, m])), 1e-3)
            lp = -0.5 * ((np.asarray(centers, dtype=np.float64) - med) / sc) ** 2
            p = np.exp(lp - lp.max()); C.append(p / p.sum())
        return C
    prefs = np.array(
        [
            0.0,
            0.0,
            float(np.nanmedian(train_obs[:, 2])),
            float(np.nanpercentile(train_obs[:, 3], 70)),
            0.0,
        ],
        dtype=np.float64,
    )
    scales = robust_scale(train_obs, floor=1e-3)
    C = []
    for m, centers in enumerate(obs_bin_centers):
        # Heading and centerline should be tight; headway/speed can be broader.
        local_scale = max(scales[m], 1e-3)
        if OBS_NAMES[m] in {"distance_centerline", "heading_error"}:
            local_scale *= 0.75
        elif OBS_NAMES[m] == "headway":
            local_scale *= 1.25
        logits = -0.5 * ((centers - prefs[m]) / local_scale) ** 2 * sharpness
        C.append(softmax(logits, axis=0))
    return C


def parse_int_grid(s: str) -> List[int]:
    return [int(v.strip()) for v in str(s).split(",") if v.strip()]


def action_features(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float64)
    return np.column_stack([actions[:, 0], actions[:, 1] - actions[:, 2]])


def sanitize_action_features(features: np.ndarray, fill: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(features, dtype=np.float64).copy()
    if fill is None:
        fill = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
        fill = np.where(np.isfinite(fill), fill, 0.0)
    for j in range(x.shape[1]):
        bad = ~np.isfinite(x[:, j])
        if np.any(bad):
            x[bad, j] = fill[j]
    return x, fill.astype(np.float64)


def gmm_action_responsibilities(
    actions: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    weights: np.ndarray,
    means_scaled: np.ndarray,
    covariances_scaled: np.ndarray,
) -> np.ndarray:
    x, _ = sanitize_action_features(action_features(actions), scaler_mean)
    z = (x - scaler_mean[None, :]) / scaler_scale[None, :].clip(min=EPS)
    n = z.shape[0]
    k = means_scaled.shape[0]
    logp = np.zeros((n, k), dtype=np.float64)
    d = z.shape[1]
    const = d * math.log(2.0 * math.pi)
    for c in range(k):
        cov = covariances_scaled[c] + np.eye(d) * 1e-9
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            cov = cov + np.eye(d) * 1e-6
            sign, logdet = np.linalg.slogdet(cov)
        inv = np.linalg.pinv(cov)
        diff = z - means_scaled[c][None, :]
        quad = np.sum((diff @ inv) * diff, axis=1)
        logp[:, c] = math.log(max(float(weights[c]), EPS)) - 0.5 * (const + logdet + quad)
    logp = logp - np.max(logp, axis=1, keepdims=True)
    resp = np.exp(logp)
    resp = resp / resp.sum(axis=1, keepdims=True).clip(min=EPS)
    return resp


def assign_policy(
    actions: np.ndarray,
    policy_set: np.ndarray,
    action_scale: np.ndarray,
    scaler_mean: Optional[np.ndarray] = None,
    scaler_scale: Optional[np.ndarray] = None,
    gmm_weights: Optional[np.ndarray] = None,
    gmm_means_scaled: Optional[np.ndarray] = None,
    gmm_covariances_scaled: Optional[np.ndarray] = None,
) -> np.ndarray:
    if (
        scaler_mean is not None
        and scaler_scale is not None
        and gmm_weights is not None
        and gmm_means_scaled is not None
        and gmm_covariances_scaled is not None
        and len(gmm_weights) > 0
    ):
        resp = gmm_action_responsibilities(
            actions,
            scaler_mean,
            scaler_scale,
            gmm_weights,
            gmm_means_scaled,
            gmm_covariances_scaled,
        )
        return np.argmax(resp, axis=1).astype(np.int64)
    diff = (actions[:, None, :] - policy_set[None, :, :]) / action_scale[None, None, :].clip(min=EPS)
    d2 = np.sum(diff * diff, axis=2)
    return np.argmin(d2, axis=1).astype(np.int64)


def action_component_label(mean_steer: float, mean_lon: float, steer_scale: float) -> str:
    steer_scale = max(float(steer_scale), 1e-6)
    if mean_steer < -1.0 * steer_scale:
        lateral = "strong_left"
    elif mean_steer < -0.25 * steer_scale:
        lateral = "mild_left"
    elif mean_steer > 1.0 * steer_scale:
        lateral = "strong_right"
    elif mean_steer > 0.25 * steer_scale:
        lateral = "mild_right"
    else:
        lateral = "neutral"
    if mean_lon < -0.05:
        longitudinal = "braking"
    elif mean_lon > 0.05:
        longitudinal = "throttle"
    else:
        longitudinal = "coasting"
    return f"{lateral} + {longitudinal}"


def gmm_log_prob_scaled(z: np.ndarray, weights: np.ndarray, means: np.ndarray, covariances: np.ndarray) -> np.ndarray:
    n, d = z.shape
    k = means.shape[0]
    logp = np.zeros((n, k), dtype=np.float64)
    const = d * math.log(2.0 * math.pi)
    for c in range(k):
        cov = covariances[c] + np.eye(d) * 1e-9
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            cov = cov + np.eye(d) * 1e-6
            sign, logdet = np.linalg.slogdet(cov)
        inv = np.linalg.pinv(cov)
        diff = z - means[c][None, :]
        quad = np.sum((diff @ inv) * diff, axis=1)
        logp[:, c] = math.log(max(float(weights[c]), EPS)) - 0.5 * (const + logdet + quad)
    return logp


def fit_full_cov_gmm_em(
    z_all: np.ndarray,
    n_components: int,
    seed: int,
    max_iter: int = 500,
    n_init: int = 5,
    reg_covar: float = 1e-6,
    fit_max_rows: int = 100000,
) -> Dict[str, np.ndarray | float]:
    rng = np.random.default_rng(int(seed))
    if z_all.shape[0] > fit_max_rows:
        fit_idx = rng.choice(z_all.shape[0], size=fit_max_rows, replace=False)
        z = z_all[fit_idx]
    else:
        z = z_all
    n, d = z.shape
    k = int(min(max(n_components, 1), max(n, 1)))
    best: Dict[str, np.ndarray | float] | None = None
    best_ll = -np.inf
    global_cov = np.cov(z.T) if n > 1 else np.eye(d)
    if global_cov.ndim == 0:
        global_cov = np.eye(d) * float(global_cov)
    global_cov = np.asarray(global_cov, dtype=np.float64) + np.eye(d) * reg_covar

    for init in range(int(max(n_init, 1))):
        centers, labels = simple_kmeans(z, k, int(seed) + init, 25)
        weights = np.bincount(labels, minlength=k).astype(np.float64) + EPS
        weights = weights / weights.sum()
        means = centers.astype(np.float64)
        covariances = np.repeat(global_cov[None, :, :], k, axis=0).astype(np.float64)
        for c in range(k):
            mask = labels == c
            if int(np.sum(mask)) > d:
                diff = z[mask] - means[c][None, :]
                covariances[c] = (diff.T @ diff) / max(int(np.sum(mask)), 1) + np.eye(d) * reg_covar

        prev_ll = -np.inf
        for _ in range(int(max_iter)):
            logp = gmm_log_prob_scaled(z, weights, means, covariances)
            row_max = np.max(logp, axis=1, keepdims=True)
            resp = np.exp(logp - row_max)
            resp = resp / resp.sum(axis=1, keepdims=True).clip(min=EPS)
            ll = float(np.mean(row_max[:, 0] + np.log(np.sum(np.exp(logp - row_max), axis=1).clip(min=EPS))))
            nk = resp.sum(axis=0) + EPS
            weights = nk / nk.sum()
            means = (resp.T @ z) / nk[:, None]
            for c in range(k):
                diff = z - means[c][None, :]
                covariances[c] = ((resp[:, c][:, None] * diff).T @ diff) / nk[c] + np.eye(d) * reg_covar
            if abs(ll - prev_ll) < 1e-5 * max(1.0, abs(prev_ll)):
                break
            prev_ll = ll

        total_logp = gmm_log_prob_scaled(z, weights, means, covariances)
        row_max = np.max(total_logp, axis=1)
        ll_sum = float(np.sum(row_max + np.log(np.sum(np.exp(total_logp - row_max[:, None]), axis=1).clip(min=EPS))))
        if ll_sum > best_ll:
            best_ll = ll_sum
            n_params = (k - 1) + k * d + k * d * (d + 1) / 2
            bic = -2.0 * ll_sum + n_params * math.log(max(n, 1))
            best = {
                "weights": weights.copy(),
                "means": means.copy(),
                "covariances": covariances.copy(),
                "bic": float(bic),
                "log_likelihood": float(ll_sum),
            }
    assert best is not None
    return best


def fit_gmm_action_components(actions_train: np.ndarray, args: argparse.Namespace) -> Dict[str, np.ndarray | List[str] | int]:
    features, fill = sanitize_action_features(action_features(actions_train))
    scaler_mean = np.nanmean(features, axis=0)
    scaler_scale = np.nanstd(features, axis=0)
    scaler_scale = np.where(scaler_scale > 1e-9, scaler_scale, 1.0)
    z = (features - scaler_mean[None, :]) / scaler_scale[None, :]
    if bool(getattr(args, "gmm_select_bic", False)):
        candidates = parse_int_grid(getattr(args, "gmm_bic_components", "10,15,20,25"))
    else:
        candidates = [int(getattr(args, "action_gmm_components", 15))]
    best_bic = np.inf
    best_fit = None
    best_k = candidates[0]
    for k in candidates:
        fit = fit_full_cov_gmm_em(z, int(k), int(args.seed), max_iter=500, n_init=5, reg_covar=1e-6)
        bic = float(fit["bic"])
        if bic < best_bic:
            best_bic = bic
            best_fit = fit
            best_k = int(k)
    assert best_fit is not None

    weights = np.asarray(best_fit["weights"], dtype=np.float64)
    means_scaled = np.asarray(best_fit["means"], dtype=np.float64)
    covariances_scaled = np.asarray(best_fit["covariances"], dtype=np.float64)
    resp = gmm_action_responsibilities(
        actions_train,
        scaler_mean,
        scaler_scale,
        weights,
        means_scaled,
        covariances_scaled,
    )
    labels = np.argmax(resp, axis=1).astype(np.int64)
    counts = np.bincount(labels, minlength=best_k).astype(np.int64)
    means_original = means_scaled * scaler_scale[None, :] + scaler_mean[None, :]
    policy_set = np.zeros((best_k, 3), dtype=np.float64)
    steer_min = max(float(np.nanmin(actions_train[:, 0])), -1.0)
    steer_max = min(float(np.nanmax(actions_train[:, 0])), 1.0)
    steer_scale = float(np.nanstd(actions_train[:, 0]))
    labels_text: List[str] = []
    for k in range(best_k):
        mean_steer = float(np.clip(means_original[k, 0], steer_min, steer_max))
        mean_lon = float(means_original[k, 1])
        if mean_lon >= 0.0:
            throttle = float(np.clip(mean_lon, 0.0, 1.0))
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(np.clip(-mean_lon, 0.0, 1.0))
        policy_set[k] = np.array([mean_steer, throttle, brake], dtype=np.float64)
        labels_text.append(action_component_label(mean_steer, mean_lon, steer_scale))

    return {
        "n_components": best_k,
        "bic": best_bic,
        "policy_set": policy_set,
        "labels": labels,
        "counts": counts,
        "labels_text": labels_text,
        "scaler_mean": scaler_mean.astype(np.float64),
        "scaler_scale": scaler_scale.astype(np.float64),
        "fill": fill,
        "gmm_weights": weights.astype(np.float64),
        "gmm_means_scaled": means_scaled.astype(np.float64),
        "gmm_covariances_scaled": covariances_scaled.astype(np.float64),
        "mean_lon": means_original[:, 1].astype(np.float64),
    }


def make_delay_transition(delay_grid_ms: np.ndarray, smooth_ms: float, stickiness: float, power: int = 1) -> np.ndarray:
    if delay_grid_ms.size == 1:
        return np.ones((1, 1), dtype=np.float64)
    sigma = max(float(smooth_ms), 1.0)
    logits = -0.5 * ((delay_grid_ms[:, None] - delay_grid_ms[None, :]) / sigma) ** 2
    smooth = softmax(logits, axis=0)
    eye = np.eye(delay_grid_ms.size)
    rho = float(np.clip(stickiness, 0.0, 1.0))
    B = rho * eye + (1.0 - rho) * smooth
    B = B / B.sum(axis=0, keepdims=True).clip(min=EPS)
    if int(power) > 1:
        # Rescale the per-step delay transition to a coarser decision cadence: composing the
        # reference (20 Hz-tuned) transition 'power' times preserves the real-time delay dynamics
        # when each decision step spans 'power' reference steps (power=10 for a 2 Hz step vs 50 ms).
        B = np.linalg.matrix_power(B, int(power))
        B = B / B.sum(axis=0, keepdims=True).clip(min=EPS)
    return B


# ---------------------------------------------------- from run_unified_aif_batch.py
def fit_global_models(records: List[Dict[str, Any]], args_ns: SimpleNamespace, delay_grid_ms: np.ndarray) -> FittedModels:
    train_records = [r for r in records if r["split"] == "train"]
    if not train_records:
        raise ValueError("Need at least one train file for global fitting.")

    train_obs = np.vstack([r["obs"] for r in train_records])
    train_actions = np.vstack([r["actions"] for r in train_records])

    obs_median = np.nanmedian(train_obs, axis=0)
    obs_scale = robust_scale(train_obs, floor=1e-3)
    obs_z_train = standardize_obs(train_obs, obs_median, obs_scale)
    centers_z, _ = simple_kmeans(obs_z_train, args_ns.num_contexts, args_ns.seed, args_ns.kmeans_iters)
    centers_raw = centers_z * obs_scale[None, :] + obs_median[None, :]

    obs_edges, obs_bin_centers = make_obs_bins(train_obs, args_ns.obs_bins)
    obs_bins_train = discretize_obs(train_obs, obs_edges)
    context_train = assign_nearest_context(obs_z_train, centers_z)
    A = fit_observation_model(obs_bins_train, context_train, args_ns.num_contexts, args_ns.obs_bins, args_ns.obs_alpha)
    C_pref = make_preferences(obs_bin_centers, train_obs)

    action_scale = robust_scale(train_actions, floor=1e-2)
    action_gmm = fit_gmm_action_components(train_actions, args_ns)
    policy_set = np.asarray(action_gmm["policy_set"], dtype=np.float64)
    policy_labels_concat = assign_policy(
        train_actions,
        policy_set,
        action_scale,
        np.asarray(action_gmm["scaler_mean"], dtype=np.float64),
        np.asarray(action_gmm["scaler_scale"], dtype=np.float64),
        np.asarray(action_gmm["gmm_weights"], dtype=np.float64),
        np.asarray(action_gmm["gmm_means_scaled"], dtype=np.float64),
        np.asarray(action_gmm["gmm_covariances_scaled"], dtype=np.float64),
    )

    B_context = np.full(
        (policy_set.shape[0], args_ns.num_contexts, args_ns.num_contexts),
        float(args_ns.transition_alpha),
        dtype=np.float64,
    )
    B_low = np.full_like(B_context, float(args_ns.transition_alpha))    # low-latency context dynamics
    B_high = np.full_like(B_context, float(args_ns.transition_alpha))   # high-latency context dynamics
    LAT_HI_MS = 120.0                                                   # smoothed control-leg latency split
    context_labels_all: List[np.ndarray] = []
    policy_labels_all: List[np.ndarray] = []
    for rec in train_records:
        obs_z = standardize_obs(rec["obs"], obs_median, obs_scale)
        context_labels = assign_nearest_context(obs_z, centers_z)
        policy_labels = assign_policy(
            rec["actions"],
            policy_set,
            action_scale,
            np.asarray(action_gmm["scaler_mean"], dtype=np.float64),
            np.asarray(action_gmm["scaler_scale"], dtype=np.float64),
            np.asarray(action_gmm["gmm_weights"], dtype=np.float64),
            np.asarray(action_gmm["gmm_means_scaled"], dtype=np.float64),
            np.asarray(action_gmm["gmm_covariances_scaled"], dtype=np.float64),
        )
        context_labels_all.append(context_labels)
        policy_labels_all.append(policy_labels)
        _lm = pd.to_numeric(rec["df"]["latency_ms"], errors="coerce").rolling(9, center=True, min_periods=1).median().to_numpy()
        _hi = _lm > LAT_HI_MS
        for t in range(1, len(context_labels)):
            p = int(policy_labels[t - 1])
            c_prev = int(context_labels[t - 1])
            c_next = int(context_labels[t])
            B_context[p, c_next, c_prev] += 1.0
            (B_high if (t - 1 < len(_hi) and bool(_hi[t - 1])) else B_low)[p, c_next, c_prev] += 1.0
    B_context /= B_context.sum(axis=1, keepdims=True).clip(min=EPS)
    B_low /= B_low.sum(axis=1, keepdims=True).clip(min=EPS)
    B_high /= B_high.sum(axis=1, keepdims=True).clip(min=EPS)

    B_delay = make_delay_transition(delay_grid_ms, args_ns.delay_smooth_ms, args_ns.delay_stickiness,
                                        int(getattr(args_ns, "delay_transition_power", 1)))
    context_counts = np.bincount(np.concatenate(context_labels_all), minlength=args_ns.num_contexts).astype(np.float64) + 1.0
    context_prior = context_counts / context_counts.sum()
    delay_prior = np.ones(delay_grid_ms.size, dtype=np.float64) / max(delay_grid_ms.size, 1)
    if args_ns.ablation == "no_latency":
        delay_prior = np.zeros_like(delay_prior)
        delay_prior[0] = 1.0
    elif args_ns.ablation == "fixed_d200":
        delay_prior = np.zeros_like(delay_prior)
        delay_prior[int(np.argmin(np.abs(delay_grid_ms - 200.0)))] = 1.0
    sigma = np.maximum(action_scale * float(args_ns.action_sigma_multiplier), 1e-3)

    # V0_IRL: replace the count-MAP observation model A, context transition B and the
    # hand-set obs-preferences C with the IRL-learned ones (same contexts/policies, so the
    # injection is consistent). The no_latency ablation still overrides delay_prior above;
    # no_risk still zeroes risk in the EFE. Everything else (GMM, centers, B_delay) is shared.
    _ovr = getattr(args_ns, "irl_override", None)
    if _ovr is not None:
        # Renormalize in float64 (the learned arrays are float32 softmaxes; tiny residuals
        # would otherwise break np.random.choice in simulate()). Same stochasticity the
        # count-MAP path guarantees: A columns sum to 1 over obs bins, B over z_next, C over bins.
        A = [np.asarray(a, dtype=np.float64) for a in _ovr["A"]]
        A = [a / a.sum(axis=0, keepdims=True).clip(min=EPS) for a in A]
        C_pref = [np.asarray(c, dtype=np.float64) for c in _ovr["C"]]
        C_pref = [c / c.sum().clip(min=EPS) for c in C_pref]
        B_context = np.asarray(_ovr["B"], dtype=np.float64)
        B_context = B_context / B_context.sum(axis=1, keepdims=True).clip(min=EPS)

    # Latency-conditioned dynamics: tilt the (IRL-learned) base kernel B_context in LOG space by the
    # empirical low/high log-ratio. This preserves the operator's base planning dynamics (tilt=0 ->
    # exactly IRL), lets only the real latency direction modulate them, and keeps the kernels
    # strictly positive (no clipping artifact). Blended at run time by the inferred-latency lambda_t.
    _tau = np.clip(np.log(np.clip(B_high, EPS, None)) - np.log(np.clip(B_low, EPS, None)), -1.5, 1.5)
    _base = np.log(np.clip(B_context, EPS, None))

    def _col_softmax(L):
        L = L - L.max(axis=1, keepdims=True); E = np.exp(L)
        return E / E.sum(axis=1, keepdims=True).clip(min=EPS)
    B_low = _col_softmax(_base - 0.5 * _tau)
    B_high = _col_softmax(_base + 0.5 * _tau)

    return FittedModels(
        obs_median=obs_median,
        obs_scale=obs_scale,
        context_centers_z=centers_z,
        context_centers_raw=centers_raw,
        obs_edges=obs_edges,
        obs_bin_centers=obs_bin_centers,
        A=A,
        C_pref=C_pref,
        B_context_by_policy=B_context,
        B_context_low=B_low,
        B_context_high=B_high,
        B_delay=B_delay,
        context_prior=context_prior,
        delay_prior=delay_prior,
        policy_set=policy_set,
        action_scale=action_scale,
        action_sigma=sigma,
        action_model="gmm_action_components",
        action_feature_scaler_mean=np.asarray(action_gmm["scaler_mean"], dtype=np.float64),
        action_feature_scaler_scale=np.asarray(action_gmm["scaler_scale"], dtype=np.float64),
        action_gmm_weights=np.asarray(action_gmm["gmm_weights"], dtype=np.float64),
        action_gmm_means_scaled=np.asarray(action_gmm["gmm_means_scaled"], dtype=np.float64),
        action_gmm_covariances_scaled=np.asarray(action_gmm["gmm_covariances_scaled"], dtype=np.float64),
        action_component_counts=np.asarray(action_gmm["counts"], dtype=np.int64),
        action_component_labels=list(action_gmm["labels_text"]),
        policy_train_labels=policy_labels_concat,
        context_train_labels=np.concatenate(context_labels_all),
    )


# ---------------------------------------------------- from refit_currentframe.py
def make_args(**o):
    from types import SimpleNamespace
    d = dict(num_contexts=20, delay_grid_ms=DELAY, obs_bins=7, horizon=H, train_fraction=1.0,
             habit_precision=0.30, gamma=1.0, dt=None, dt_effective=0.5, max_rows=None, seed=7,
             kmeans_iters=80, transition_alpha=0.5, obs_alpha=0.5, delay_smooth_ms=100.0,
             delay_stickiness=0.5, delay_transition_power=1, action_sigma_multiplier=0.35, action_gmm_components=15,
             gmm_select_bic=False, gmm_bic_components="10,15,20,25", ablation="full", drop_observation=[],
             save_qpi=False, save_full_state_belief=False, habit_mode="inertia", action_effort_weight=0.0,
             effort_steer_weight=0.0, maintain_speed=False, precision_inference=False, gamma_prior=1.0,
             precision_iters=16, precision_beta_floor=0.05, efe_temperature=1.0, efe_temperature_mode="fixed",
             motor_dynamics=False, motor_B=None, motor_prior=None, motor_switch_cost=0.0, motor_structured_cost=0.0)
    d.update(o); return SimpleNamespace(**d)

def labels_obs2(fitted, recs):
    out = []
    for rec in recs:
        ob = discretize_obs(rec["obs"], fitted.obs_edges)
        obf = discretize_obs(rec["obs_fine"], fitted.obs_edges)
        lab = assign_policy(rec["actions"], fitted.policy_set, fitted.action_scale,
                                fitted.action_feature_scaler_mean, fitted.action_feature_scaler_scale,
                                fitted.action_gmm_weights, fitted.action_gmm_means_scaled, fitted.action_gmm_covariances_scaled)
        out.append((ob, lab, rec["actions"], obf, int(rec["fine_ratio"])))
    return out
