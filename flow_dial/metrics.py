"""Velocity-tracking metrics, failure-penalized RMSE, and cluster bootstrap.

Author: Winston Wei-Han Chou (UNI: wc2975)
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
    """Score a single episode on planar velocity tracking (vx, vy) and survival.

    Author: wc2975

    Inputs:
        vb (np.ndarray): Body linear velocity trajectory, shape (T, 3).
        wb (np.ndarray): Body angular velocity trajectory, shape (T, 3).
        vel_tar (np.ndarray): Ramped target linear velocity, shape (T, 3).
        ang_vel_tar (np.ndarray): Ramped target angular velocity, shape (T, 3).
        done (np.ndarray): Per-step termination flags (>0.5 means failed), shape (T,).
        rewards (np.ndarray): Per-step MJX rewards, shape (T,).
        eps (float): Success threshold on raw planar velocity RMSE (default 0.20 m/s).
        failure_penalty_mult (float): Post-failure RMSE penalty multiplier (default 2.0).
        yaw_err (Optional[np.ndarray]): Per-step wrapped yaw error, shape (T,).

    Outputs:
        Dict[str, float]: Episode metrics including survived, success, first_fail_step,
            raw_rmse, penalized_rmse, mean_reward, vx_rmse, vy_rmse, wz_rmse, yaw_rmse.

    Pseudo-code:
        compute per-step planar MSE: 0.5 * ((vx - vx_tar)^2 + (vy - vy_tar)^2)
        find first_fail_step where done > 0.5 (or T if episode survived)
        copy step MSE into penalized_mse; if failed, replace [first_fail_step:]
            with (failure_penalty_mult * eps)^2
        raw_rmse <- sqrt(mean(step_mse)); penalized_rmse <- sqrt(mean(penalized_mse))
        success <- survived AND (raw_rmse < eps)
        return dict of all scalar summary metrics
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
    """Paired cluster bootstrap over initial-condition units (arrays of shape N_ic x N_seeds).

    Author: wc2975

    Inputs:
        success_cand (np.ndarray): Candidate episode success grid, shape (N_ic, N_seeds).
        rmse_cand (np.ndarray): Candidate penalized RMSE grid, shape (N_ic, N_seeds).
        success_ref (np.ndarray): Reference episode success grid, shape (N_ic, N_seeds).
        rmse_ref (np.ndarray): Reference penalized RMSE grid, shape (N_ic, N_seeds).
        n_resamples (int): Number of bootstrap resamples (default 10000).
        alpha (float): Significance level (default 0.05).
        seed (int): Deterministic RNG seed.

    Outputs:
        Dict[str, float]: Point estimates, one-sided non-inferiority bounds
            (delta_success_lb95, rmse_ratio_ub95), and two-sided 95% CIs.

    Pseudo-code:
        average each metric across seeds to obtain per-IC cluster means (length N_ic)
        draw n_resamples index sets of size N_ic with replacement
        for each resample:
            delta_s <- mean(sc_ic[idx]) - mean(sr_ic[idx])
            rmse_ratio <- mean(rc_ic[idx]) / max(mean(rr_ic[idx]), 1e-12)
        return point estimates and empirical quantiles at alpha/2, alpha, 1-alpha, 1-alpha/2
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
    """Two-sided 95% cluster-bootstrap confidence interval for shape (N_ic, N_seeds).

    Author: wc2975

    Inputs:
        values (np.ndarray): Metric grid of shape (N_ic, N_seeds).
        n_resamples (int): Number of bootstrap resamples (default 10000).
        seed (int): Deterministic RNG seed.

    Outputs:
        Tuple[float, float, float]: (point_mean, ci95_low, ci95_high).

    Pseudo-code:
        ic_means <- mean(values, axis=1)
        sample n_resamples sets of N_ic cluster indices with replacement
        boot <- mean(ic_means[idx], axis=1)
        return (mean(ic_means), quantile(boot, 0.025), quantile(boot, 0.975))
    """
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
