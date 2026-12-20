"""Offline proposal evaluation comparing flow vs Gaussian draws via MJX rollouts.

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

import argparse
import glob
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.abspath(".jax_cache"))
xla_flags = os.environ.get("XLA_FLAGS", "")
if "--xla_gpu_triton_gemm_any=True" not in xla_flags:
    os.environ["XLA_FLAGS"] = (xla_flags + " --xla_gpu_triton_gemm_any=True").strip()

import jax
import jax.numpy as jnp
import numpy as np

from flow_dial.config import ControlledBenchmarkConfig
from flow_dial.env import make_controlled_go2_env
from flow_dial.features import reconstruct_env_state
from flow_dial.flow_model import build_flow_sampler, load_checkpoint
from flow_dial.planner import HeadlessDIALPlanner, PlannerConfig

SNAPSHOT_KEYS = (
    "qpos",
    "qvel",
    "cmd_vel",
    "cmd_ang_vel",
    "vel_tar",
    "ang_vel_tar",
    "pos_tar",
    "yaw_tar",
    "yaw_err",
    "step",
    "last_contact",
    "feet_air_time",
)


def load_val_probes(probe_dir: str, max_probes: int = 200):
    """Load and deterministically subsample saved validation MJX state snapshots.

    Author: wc2975

    Inputs:
        probe_dir (str): Directory containing probes_*.npz files from collect_data.py.
        max_probes (int): Maximum number of probe states to return (default 200).

    Outputs:
        Dict[str, np.ndarray]: Stacked context, y_ref, y_dial, plan_max_rew, and
            snap_* MJX state arrays for each probe state.

    Pseudo-code:
        load all probes_*.npz files and flatten (E, P, ...) into (N, ...)
        if N > max_probes: deterministically subsample max_probes indices (seed=2026)
        return merged probe dictionary
    """
    paths = sorted(glob.glob(os.path.join(probe_dir, "probes_*.npz")))
    assert paths, f"No validation probes found in {probe_dir}"
    merged = {
        "context": [],
        "y_ref": [],
        "y_dial": [],
        "plan_max_rew": [],
    }
    for k in SNAPSHOT_KEYS:
        merged[f"snap_{k}"] = []

    for p in paths:
        with np.load(p) as d:
            E, P = d["context"].shape[:2]
            merged["context"].append(d["context"].reshape(E * P, -1))
            merged["y_ref"].append(d["y_ref"].reshape(E * P, 4, 12))
            merged["y_dial"].append(d["y_dial"].reshape(E * P, 4, 12))
            merged["plan_max_rew"].append(d["plan_max_rew"].reshape(E * P))
            for k in SNAPSHOT_KEYS:
                arr = d[f"snap_{k}"]
                merged[f"snap_{k}"].append(arr.reshape((E * P,) + arr.shape[2:]))

    out = {k: np.concatenate(v, axis=0) for k, v in merged.items()}
    n_total = len(out["context"])
    if n_total > max_probes:
        rng = np.random.default_rng(2026)
        idx = np.sort(rng.choice(n_total, size=max_probes, replace=False))
        out = {k: v[idx] for k, v in out.items()}
    return out


def main():
    """Benchmark warm/cold flow proposals vs Gaussian proposals on held-out MJX states.

    Author: wc2975

    Inputs (CLI):
        --warm-ckpt (str): Path to warm_residual checkpoint .pkl.
        --cold-ckpt (str): Path to cold_absolute checkpoint .pkl.
        --probe-dir (str): Directory of validation probe .npz files.
        --max-probes (int): Number of held-out states to evaluate (default 200).
        --euler-steps (str): Comma-separated Euler integration steps (default "2,4").
        --n-cands (str): Comma-separated candidate counts N (default "32,64,128,256,512,1024").
        --out-json (str): Destination JSON summary path.

    Outputs:
        Writes offline_eval.json containing inference latencies and best-of-N
        win rates and reward margins over Gaussian proposals for each arm and N.

    Pseudo-code:
        load held-out probes and build JIT samplers for each checkpoint x euler_steps
        measure synchronized flow sampling latency at max(n_cands)
        for each probe state:
            reconstruct exact MJX state via reconstruct_env_state()
            roll out max_cand Gaussian draws and max_cand flow draws per arm
            for each prefix N in n_cands: record best-of-N reward vs Gaussian and teacher
        aggregate win rates, mean/median margins, and write JSON summary
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm-ckpt", type=str, default="checkpoints/flow_warm_residual.pkl")
    parser.add_argument("--cold-ckpt", type=str, default="checkpoints/flow_cold_absolute.pkl")
    parser.add_argument("--probe-dir", type=str, default="data/teacher/val_probes")
    parser.add_argument("--max-probes", type=int, default=200)
    parser.add_argument("--euler-steps", type=str, default="2,4")
    parser.add_argument("--n-cands", type=str, default="32,64,128,256,512,1024")
    parser.add_argument("--out-json", type=str, default="data/results/offline_eval.json")
    args = parser.parse_args()

    bench_cfg = ControlledBenchmarkConfig()
    env = make_controlled_go2_env(bench_cfg, extra_base_mass_kg=0.0)
    probes = load_val_probes(args.probe_dir, max_probes=args.max_probes)
    n_probes = len(probes["context"])
    n_cands_list = [int(x) for x in args.n_cands.split(",")]
    euler_list = [int(x) for x in args.euler_steps.split(",")]
    max_cand = max(n_cands_list)

    print(f"Offline proposal eval: {n_probes} states, max_cand={max_cand}", flush=True)

    pcfg = PlannerConfig(
        nsample=max_cand,
        hsample=bench_cfg.hsample,
        hnode=bench_cfg.hnode,
        ndiffuse=bench_cfg.ndiffuse,
        dt=bench_cfg.dt,
    )
    planner = HeadlessDIALPlanner(pcfg, env)
    noise_scale_iter0 = planner.make_diffuse_factors(bench_cfg.ndiffuse)[0]

    @jax.jit
    def eval_candidates(state, y_ref, deltas):
        Y0s = deltas + y_ref[None, :, :]
        Y0s = Y0s.at[:, 0, :].set(y_ref[0, :])
        Y0s = jnp.clip(Y0s, -1.0, 1.0)
        us = planner.node2u_vvmap(Y0s)
        rewss = planner.rollout_us_vmap(state, us)
        return rewss.mean(axis=-1)

    @jax.jit
    def eval_single_plan(state, Y):
        us = planner.node2u_vmap(jnp.clip(Y, -1.0, 1.0))
        return planner._rollout_rewards_only(state, us).mean()

    @jax.jit
    def sample_gauss_deltas(rng):
        eps = jax.random.normal(rng, (max_cand, planner.n_knots, planner.nu), dtype=jnp.float32)
        return eps * noise_scale_iter0[None, :, None]

    arms = {}
    warm_ckpt = load_checkpoint(args.warm_ckpt)
    for k_e in euler_list:
        sampler = build_flow_sampler(warm_ckpt, n_euler_steps=k_e)
        arms[f"warm_euler{k_e}"] = jax.jit(
            lambda r, c, yr, _s=sampler: _s(r, c, yr, max_cand)
        )
    if args.cold_ckpt and os.path.exists(args.cold_ckpt):
        cold_ckpt = load_checkpoint(args.cold_ckpt)
        for k_e in euler_list:
            sampler = build_flow_sampler(cold_ckpt, n_euler_steps=k_e)
            arms[f"cold_euler{k_e}"] = jax.jit(
                lambda r, c, yr, _s=sampler: _s(r, c, yr, max_cand)
            )

    c0 = jnp.asarray(probes["context"][0])
    yr0 = jnp.asarray(probes["y_ref"][0])
    inference_latency_ms = {}
    for k_e in euler_list:
        sampler = build_flow_sampler(warm_ckpt, n_euler_steps=k_e)
        inference_latency_ms[f"euler{k_e}"] = {}
        for nc in n_cands_list:
            fn = jax.jit(lambda r, c, yr, _s=sampler, _n=nc: _s(r, c, yr, _n))
            for _ in range(5):
                fn(jax.random.PRNGKey(0), c0, yr0).block_until_ready()
            ts = []
            for it in range(30):
                t0 = time.perf_counter()
                fn(jax.random.PRNGKey(it + 10), c0, yr0).block_until_ready()
                ts.append((time.perf_counter() - t0) * 1000.0)
            inference_latency_ms[f"euler{k_e}"][str(nc)] = float(np.median(ts))

    print("Flow inference latency (ms):", json.dumps(inference_latency_ms), flush=True)

    reconstruct_jit = jax.jit(lambda *a: reconstruct_env_state(env, *a))

    gauss_rews = np.zeros((n_probes, max_cand), dtype=np.float32)
    inc_rews = np.zeros(n_probes, dtype=np.float32)
    dial_rews = np.zeros(n_probes, dtype=np.float32)
    arm_rews = {name: np.zeros((n_probes, max_cand), dtype=np.float32) for name in arms}

    t_start = time.perf_counter()
    for i in range(n_probes):
        r_base = jax.random.PRNGKey(777000 + i)
        r_rec, r_g = jax.random.split(r_base)
        state_i = reconstruct_jit(
            jnp.asarray(probes["snap_qpos"][i]),
            jnp.asarray(probes["snap_qvel"][i]),
            jnp.asarray(probes["snap_cmd_vel"][i]),
            jnp.asarray(probes["snap_cmd_ang_vel"][i]),
            jnp.asarray(probes["snap_vel_tar"][i]),
            jnp.asarray(probes["snap_ang_vel_tar"][i]),
            jnp.asarray(probes["snap_pos_tar"][i]),
            jnp.asarray(probes["snap_yaw_tar"][i]),
            jnp.asarray(probes["snap_yaw_err"][i]),
            jnp.asarray(probes["snap_step"][i]),
            jnp.asarray(probes["snap_last_contact"][i]),
            jnp.asarray(probes["snap_feet_air_time"][i]),
            r_rec,
        )
        c_i = jnp.asarray(probes["context"][i])
        yr_i = jnp.asarray(probes["y_ref"][i])
        yd_i = jnp.asarray(probes["y_dial"][i])

        inc_rews[i] = float(eval_single_plan(state_i, yr_i))
        dial_rews[i] = float(eval_single_plan(state_i, yd_i))

        g_deltas = sample_gauss_deltas(r_g)
        gauss_rews[i] = np.asarray(eval_candidates(state_i, yr_i, g_deltas))

        for a_idx, (name, fn) in enumerate(arms.items()):
            r_a = jax.random.PRNGKey(888000 + a_idx * 10000 + i)
            f_deltas = fn(r_a, c_i, yr_i)
            arm_rews[name][i] = np.asarray(eval_candidates(state_i, yr_i, f_deltas))

        if (i + 1) % 50 == 0 or i == 0:
            elapsed = time.perf_counter() - t_start
            print(f"  evaluated {i + 1:3d}/{n_probes} states ({elapsed:.1f}s)", flush=True)

    results = {
        "n_probes": n_probes,
        "incumbent_mean_rew": float(inc_rews.mean()),
        "dial_teacher_mean_rew": float(dial_rews.mean()),
        "inference_latency_ms": inference_latency_ms,
        "gaussian": {},
        "arms": {},
    }

    for nc in n_cands_list:
        g_best = gauss_rews[:, :nc].max(axis=1)
        g_mean = gauss_rews[:, :nc].mean(axis=1)
        results["gaussian"][str(nc)] = {
            "best_rew_mean": float(g_best.mean()),
            "best_rew_median": float(np.median(g_best)),
            "cand_mean_rew": float(g_mean.mean()),
            "beat_incumbent_rate": float((g_best > inc_rews).mean()),
        }

    for name, rews in arm_rews.items():
        results["arms"][name] = {}
        for nc in n_cands_list:
            g_best = gauss_rews[:, :nc].max(axis=1)
            f_best = rews[:, :nc].max(axis=1)
            f_mean = rews[:, :nc].mean(axis=1)
            diff = f_best - g_best
            results["arms"][name][str(nc)] = {
                "best_rew_mean": float(f_best.mean()),
                "best_rew_median": float(np.median(f_best)),
                "cand_mean_rew": float(f_mean.mean()),
                "win_rate_vs_gauss": float((f_best > g_best).mean()),
                "mean_best_improvement": float(diff.mean()),
                "median_best_improvement": float(np.median(diff)),
                "beat_incumbent_rate": float((f_best > inc_rews).mean()),
                "beat_dial_teacher_rate": float((f_best >= dial_rews).mean()),
            }

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nIncumbent={inc_rews.mean():.4f} | DIAL teacher={dial_rews.mean():.4f}")
    header = f"{'Arm':<16}" + "".join(f" | N={nc:<4} win% (dRew)" for nc in n_cands_list)
    print(header)
    for name in arms:
        row = f"{name:<16}"
        for nc in n_cands_list:
            r = results["arms"][name][str(nc)]
            row += f" | {r['win_rate_vs_gauss'] * 100:5.1f}% ({r['mean_best_improvement']:+.4f})"
        print(row)


if __name__ == "__main__":
    main()
