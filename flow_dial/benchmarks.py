"""Initial-condition generators for nominal and mass-mismatch evaluations."""

import os
from typing import Dict

import numpy as np

from flow_dial.config import ControlledBenchmarkConfig
from flow_dial.env import make_controlled_go2_env


def _yaw_to_quat(yaw: float) -> np.ndarray:
    half = 0.5 * yaw
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float32)


def sample_initial_conditions(
    n_ics: int,
    seed: int,
    cfg: ControlledBenchmarkConfig,
    init_q: np.ndarray,
    joint_range: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Sample randomized initial poses, velocities, and velocity commands."""
    rng = np.random.default_rng(seed)
    nv = 18

    qpos = np.tile(init_q.astype(np.float32), (n_ics, 1))
    qvel = np.zeros((n_ics, nv), dtype=np.float32)
    cmd_vel = np.zeros((n_ics, 3), dtype=np.float32)
    cmd_ang_vel = np.zeros((n_ics, 3), dtype=np.float32)

    j_lo = joint_range[:, 0] + 0.15
    j_hi = joint_range[:, 1] - 0.15

    for i in range(n_ics):
        yaw0 = rng.uniform(cfg.init_yaw_range[0], cfg.init_yaw_range[1])
        qpos[i, 3:7] = _yaw_to_quat(yaw0)

        dq = rng.normal(0.0, cfg.init_joint_noise_std, size=12)
        qpos[i, 7:] = np.clip(init_q[7:] + dq, j_lo, j_hi)

        qvel[i, 0] = rng.normal(0.0, cfg.init_vel_noise_std)
        qvel[i, 1] = rng.normal(0.0, cfg.init_vel_noise_std)
        qvel[i, 5] = rng.normal(0.0, cfg.init_vel_noise_std)

        cmd_vel[i, 0] = rng.uniform(cfg.vx_range[0], cfg.vx_range[1])
        cmd_vel[i, 1] = rng.uniform(cfg.vy_range[0], cfg.vy_range[1])
        cmd_ang_vel[i, 2] = rng.uniform(cfg.vyaw_range[0], cfg.vyaw_range[1])

    return {
        "qpos": qpos,
        "qvel": qvel,
        "cmd_vel": cmd_vel,
        "cmd_ang_vel": cmd_ang_vel,
        "seed": np.array(seed, dtype=np.int64),
    }


def ensure_benchmark_sets(
    out_dir: str = "data/benchmarks",
    cfg: ControlledBenchmarkConfig = ControlledBenchmarkConfig(),
    overwrite: bool = False,
) -> Dict[str, str]:
    """Generate and save deterministic nominal (50) and mismatch (25) IC sets."""
    os.makedirs(out_dir, exist_ok=True)
    nom_path = os.path.join(out_dir, "nominal_50.npz")
    mis_path = os.path.join(out_dir, "mismatch_25.npz")

    if not overwrite and os.path.exists(nom_path) and os.path.exists(mis_path):
        return {"nominal": nom_path, "mismatch": mis_path}

    env = make_controlled_go2_env(cfg, extra_base_mass_kg=0.0)
    init_q = np.asarray(env._init_q, dtype=np.float32)
    joint_range = np.asarray(env.joint_range, dtype=np.float32)

    nom = sample_initial_conditions(
        cfg.n_nominal_ics, seed=202601, cfg=cfg, init_q=init_q, joint_range=joint_range
    )
    mis = sample_initial_conditions(
        cfg.n_mismatch_ics, seed=202602, cfg=cfg, init_q=init_q, joint_range=joint_range
    )

    np.savez(nom_path, **nom)
    np.savez(mis_path, **mis)
    return {"nominal": nom_path, "mismatch": mis_path}


def load_benchmark_set(path: str) -> Dict[str, np.ndarray]:
    data = np.load(path)
    return {k: data[k] for k in data.files}
