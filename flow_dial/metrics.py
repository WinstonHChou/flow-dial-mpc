"""Velocity-tracking metrics, failure-penalized RMSE, and cluster bootstrap.

Author: Winston Chou (wc2975)
"""

from typing import Dict, Tuple

import numpy as np


def score_episode(
    vb: np.ndarray,
    wb: np.ndarray,
    vel_tar: np.ndarray,
    ang_vel_tar: np.ndarray,
    done: np.ndarray,
    rewards: np.ndarray,
    eps: float = 0.20,
    failure_penalty_mult: float = 2.0,
    yaw_err: np.ndarray = None,
) -> Dict[str, float]:
    """Score a single rollout on planar velocity tracking (vx, vy) and survival (wc2975).

    Args:
        vb, wb: Body linear/angular velocities, shape (T, 3).
        vel_tar, ang_vel_tar: Ramped velocity targets, shape (T, 3).
        done, rewards: Per-step termination flag and reward, shape (T,).
        eps: Tracking RMSE threshold for episode success (m/s).
        failure_penalty_mult: Multiplier on `eps` applied to all steps from the
            first failure onward when computing failure-penalized RMSE.
        yaw_err: Optional wrapped yaw error trajectory, shape (T,).

    Returns:
        Dict of scalar metrics (survived, success, first_fail_step, raw_rmse,
        penalized_rmse, mean_reward, vx/vy/wz/yaw_rmse).

    Outline:
        1. Compute per-step planar MSE: 0.5 * ((vx - vx_tar)^2 + (vy - vy_tar)^2).
        2. Locate first_fail_step where done > 0.5; overwrite post-failure MSE
           steps with (failure_penalty_mult * eps)^2 for penalized_rmse.
        3. Mark episode successful iff it survived all T steps and raw_rmse < eps.
    """
    vb = np.asarray(vb, dtype=np.float64)
    wb = np.asarray(wb, dtype=np.float64)
    vel_tar = np.asarray(vel_tar, dtype=np.float64)
    ang_vel_tar = np.asarray(ang_vel_tar, dtype=np.float64)
    done = np.asarray(done, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)

    T = len(done)
    err_vx = vb[:, 0] - vel_tar[:, 0]
    err_vy = vb[:, 1] - vel_tar[:, 1]
    err_wz = wb[:, 2] - ang_vel_tar[:, 2]

    step_mse_lin = 0.5 * (err_vx**2 + err_vy**2)

    fail_indices = np.where(done > 0.5)[0]
    failed = len(fail_indices) > 0
    first_fail_step = int(fail_indices[0]) if failed else T

    penalized_mse = step_mse_lin.copy()
    if failed:
        penalized_mse[first_fail_step:] = (failure_penalty_mult * eps) ** 2

    raw_rmse = float(np.sqrt(np.mean(step_mse_lin)))
    penalized_rmse = float(np.sqrt(np.mean(penalized_mse)))
    yaw_rmse = (
        float(np.sqrt(np.mean(np.asarray(yaw_err, dtype=np.float64) ** 2)))
        if yaw_err is not None
        else 0.0
    )

    survived = not failed
    success = bool(survived and (raw_rmse < eps))

    return {
        "survived": float(survived),
        "success": float(success),
        "first_fail_step": float(first_fail_step),
        "raw_rmse": raw_rmse,
        "lin_vel_rmse": raw_rmse,
        "penalized_rmse": penalized_rmse,
        "mean_reward": float(np.mean(rewards)),
        "vx_rmse": float(np.sqrt(np.mean(err_vx**2))),
        "vy_rmse": float(np.sqrt(np.mean(err_vy**2))),
        "wz_rmse": float(np.sqrt(np.mean(err_wz**2))),
        "yaw_rmse": yaw_rmse,
    }


def paired_cluster_bootstrap(
    success_cand: np.ndarray,
    rmse_cand: np.ndarray,
    success_ref: np.ndarray,
    rmse_ref: np.ndarray,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> Dict[str, float]:
    """Paired cluster bootstrap over initial-condition units (wc2975).

    Args:
        success_cand, rmse_cand: Candidate grids, shape (N_ic, N_seeds).
        success_ref, rmse_ref: Reference grids, shape (N_ic, N_seeds).
        n_resamples, alpha, seed: Bootstrap sample count, significance level, RNG seed.

    Returns:
        Dict with point estimates, one-sided non-inferiority bounds
        (delta_success_lb95, rmse_ratio_ub95), and two-sided 95% CIs.

    Outline:
        Collapse each (N_ic, N_seeds) grid to per-IC cluster means, draw
        `n_resamples` bootstrap index sets of size N_ic with replacement, and
        take empirical quantiles of the paired success difference and RMSE ratio.
    """
    success_cand = np.asarray(success_cand, dtype=np.float64)
    rmse_cand = np.asarray(rmse_cand, dtype=np.float64)
    success_ref = np.asarray(success_ref, dtype=np.float64)
    rmse_ref = np.asarray(rmse_ref, dtype=np.float64)
    assert success_cand.shape == success_ref.shape == rmse_cand.shape == rmse_ref.shape

    n_ic = success_cand.shape[0]
    sc_ic = success_cand.mean(axis=1)
    sr_ic = success_ref.mean(axis=1)
    rc_ic = rmse_cand.mean(axis=1)
    rr_ic = rmse_ref.mean(axis=1)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_ic, size=(n_resamples, n_ic))

    boot_delta_s = sc_ic[idx].mean(axis=1) - sr_ic[idx].mean(axis=1)
    boot_rmse_ratio = rc_ic[idx].mean(axis=1) / np.maximum(rr_ic[idx].mean(axis=1), 1e-12)

    return {
        "delta_success_point": float(sc_ic.mean() - sr_ic.mean()),
        "delta_success_lb95": float(np.quantile(boot_delta_s, alpha)),
        "delta_success_ci95_low": float(np.quantile(boot_delta_s, alpha / 2.0)),
        "delta_success_ci95_high": float(np.quantile(boot_delta_s, 1.0 - alpha / 2.0)),
        "rmse_ratio_point": float(rc_ic.mean() / max(rr_ic.mean(), 1e-12)),
        "rmse_ratio_ub95": float(np.quantile(boot_rmse_ratio, 1.0 - alpha)),
        "rmse_ratio_ci95_low": float(np.quantile(boot_rmse_ratio, alpha / 2.0)),
        "rmse_ratio_ci95_high": float(np.quantile(boot_rmse_ratio, 1.0 - alpha / 2.0)),
    }


def cluster_mean_ci95(
    values: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 12345,
) -> Tuple[float, float, float]:
    """Two-sided 95% cluster-bootstrap CI over IC means for a (N_ic, N_seeds) grid -> (mean, lo, hi)."""
    values = np.asarray(values, dtype=np.float64)
    ic_means = values.mean(axis=1)
    n_ic = len(ic_means)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_ic, size=(n_resamples, n_ic))
    boot = ic_means[idx].mean(axis=1)
    return (
        float(ic_means.mean()),
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975)),
    )
