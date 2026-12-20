"""Initial-condition generators for nominal and mass-mismatch evaluations.

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

import os
from typing import Dict

import numpy as np

from flow_dial.config import ControlledBenchmarkConfig
from flow_dial.env import make_controlled_go2_env


def _yaw_to_quat(yaw: float) -> np.ndarray:
    """Convert a planar yaw angle about the z-axis to a unit quaternion [w, x, y, z].

    Author: wc2975

    Inputs:
        yaw (float): Heading angle in radians.

    Outputs:
        np.ndarray: Shape (4,), float32 quaternion [cos(yaw/2), 0, 0, sin(yaw/2)].

    Pseudo-code:
        half <- 0.5 * yaw
        return [cos(half), 0, 0, sin(half)]
    """
    half = 0.5 * yaw
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float32)


def sample_initial_conditions(
    n_ics: int,
    seed: int,
    cfg: ControlledBenchmarkConfig,
    init_q: np.ndarray,
    joint_range: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Sample randomized initial poses, velocities, and velocity commands.

    Author: wc2975

    Inputs:
        n_ics (int): Number of initial conditions to generate.
        seed (int): Deterministic NumPy RNG seed.
        cfg (ControlledBenchmarkConfig): Command and perturbation ranges.
        init_q (np.ndarray): Nominal standing generalized coordinates, shape (19,).
        joint_range (np.ndarray): Joint position limits [lo, hi], shape (12, 2).

    Outputs:
        Dict[str, np.ndarray]: Dictionary with keys:
            - "qpos": (n_ics, 19) initial generalized positions
            - "qvel": (n_ics, 18) initial generalized velocities
            - "cmd_vel": (n_ics, 3) target planar velocity [vx, vy, 0]
            - "cmd_ang_vel": (n_ics, 3) target angular velocity [0, 0, vyaw]
            - "seed": scalar int64 seed used for reproducibility

    Pseudo-code:
        rng <- default_rng(seed)
        tile init_q into qpos[n_ics, 19]; zero-init qvel, cmd_vel, cmd_ang_vel
        shrink joint_range inward by 0.15 rad safety margin
        for i in 0 .. n_ics - 1:
            sample yaw0 ~ Uniform(init_yaw_range); set qpos[i, 3:7] <- yaw_to_quat(yaw0)
            sample joint noise dq ~ Normal(0, init_joint_noise_std); clip to safe limits
            sample base velocity noise (vx, vy, wz) ~ Normal(0, init_vel_noise_std)
            sample command (vx, vy, vyaw) ~ Uniform(vx_range, vy_range, vyaw_range)
        return packed dict of arrays
    """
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
    """Generate and save deterministic nominal (50) and mismatch (25) IC sets.

    Author: wc2975

    Inputs:
        out_dir (str): Directory to store/read nominal_50.npz and mismatch_25.npz.
        cfg (ControlledBenchmarkConfig): Benchmark configuration.
        overwrite (bool): If True, regenerate files even if they already exist.

    Outputs:
        Dict[str, str]: Paths {"nominal": nom_path, "mismatch": mis_path}.

    Pseudo-code:
        create out_dir if missing
        if not overwrite and both .npz files exist:
            return existing paths
        instantiate nominal Go2 env to read init_q and joint_range
        sample 50 nominal ICs with seed=202601 and 25 mismatch ICs with seed=202602
        save both to compressed .npz files and return their paths
    """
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
    """Load a frozen initial-condition benchmark .npz archive into a dict.

    Author: wc2975

    Inputs:
        path (str): Filesystem path to nominal_50.npz or mismatch_25.npz.

    Outputs:
        Dict[str, np.ndarray]: All arrays stored in the .npz file.

    Pseudo-code:
        open npz archive at path
        return {key: archive[key] for each key in archive}
    """
    data = np.load(path)
    return {k: data[k] for k in data.files}
