"""Reproduce upstream Unitree Go2 trot and profile per-step compute components.

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

import argparse
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
xla_flags = os.environ.get("XLA_FLAGS", "")
if "--xla_gpu_triton_gemm_any=True" not in xla_flags:
    os.environ["XLA_FLAGS"] = (xla_flags + " --xla_gpu_triton_gemm_any=True").strip()

import jax
import jax.numpy as jnp
import numpy as np

from dial_mpc.utils.function_utils import global_to_body_velocity
from flow_dial.config import NativeReproConfig
from flow_dial.env import make_native_trot_env
from flow_dial.metrics import score_episode
from flow_dial.planner import HeadlessDIALPlanner, PlannerConfig


def get_memory_snapshot():
    """Query host RSS and JAX GPU device memory usage in gigabytes.

    Author: wc2975

    Inputs:
        None.

    Outputs:
        Dict[str, float]: vm_rss_gb, jax_in_use_gb, jax_peak_gb, jax_limit_gb.

    Pseudo-code:
        read jax.devices()[0].memory_stats()
        parse VmRSS from /proc/self/status if available
        return dict of host and GPU memory statistics in GiB
    """
    stats = jax.devices()[0].memory_stats()
    rss_kb = 0
    if os.path.exists("/proc/self/status"):
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                    break
    gb = 1024.0**3
    return {
        "vm_rss_gb": rss_kb / (1024.0**2),
        "jax_in_use_gb": stats["bytes_in_use"] / gb,
        "jax_peak_gb": stats["peak_bytes_in_use"] / gb,
        "jax_limit_gb": stats["bytes_limit"] / gb,
    }


def profile_components(
    planner: HeadlessDIALPlanner, state, rng, Y_ref, n_warmup: int = 5, n_iters: int = 30
):
    """Measure synchronized per-stage latency for a single DIAL-MPC control step.

    Author: wc2975

    Inputs:
        planner (HeadlessDIALPlanner): Configured Go2 DIAL-MPC planner.
        state (State): Steady-state MJX environment state.
        rng (jax.Array): JAX PRNGKey.
        Y_ref (jax.Array): Warm-start knot matrix, shape (n_knots, nu).
        n_warmup (int): Untimed JIT warmup iterations (default 5).
        n_iters (int): Timed synchronized iterations (default 30).

    Outputs:
        Dict[str, float]: Per-component median latencies (spline sampling, MJX
            rollout, softmax update, env step+shift, fused plan), effective Hz,
            and rollout compute share fraction.

    Pseudo-code:
        JIT-compile isolated stages: sample_and_spline, rollout_only,
            weight_and_update, step_and_shift, plus fused plan_gaussian
        run n_warmup synchronized iterations of all stages
        for n_iters: time each stage with block_until_ready()
        aggregate medians scaled by ndiffuse L and compute rollout share
        return profiling dictionary
    """
    @jax.jit
    def sample_and_spline(r, Ybar_i, noise_scale):
        r, eps_rng = jax.random.split(r)
        eps_Y = jax.random.normal(eps_rng, (planner.cfg.nsample, planner.n_knots, planner.nu))
        Y0s = eps_Y * noise_scale[None, :, None] + Ybar_i[None, :, :]
        Y0s = Y0s.at[:, 0, :].set(Ybar_i[0, :])
        Y0s = jnp.concatenate([Y0s, Ybar_i[None, :, :]], axis=0)
        Y0s = jnp.clip(Y0s, -1.0, 1.0)
        us = planner.node2u_vvmap(Y0s)
        return r, Y0s, us

    @jax.jit
    def rollout_only(s, us):
        return planner.rollout_us_vmap(s, us)

    @jax.jit
    def weight_and_update(Y0s, rewss):
        rews = rewss.mean(axis=-1)
        rew_inc = rews[-1]
        logp0 = (rews - rew_inc) / jnp.maximum(rews.std(), 1e-8) / planner.cfg.temp_sample
        weights = jax.nn.softmax(logp0)
        return jnp.einsum("n,nij->ij", weights, Y0s)

    @jax.jit
    def step_and_shift(s, Y):
        s_next = planner.env.step(s, Y[0])
        Y_next = planner.shift(Y)
        return s_next, Y_next

    f0 = planner.make_diffuse_factors(planner.cfg.ndiffuse)[0]

    for _ in range(n_warmup):
        rng, Y0s, us = sample_and_spline(rng, Y_ref, f0)
        us.block_until_ready()
        rewss = rollout_only(state, us)
        rewss.block_until_ready()
        weight_and_update(Y0s, rewss).block_until_ready()
        _, y_tmp = step_and_shift(state, Y_ref)
        y_tmp.block_until_ready()
        rng, y_full, _, _ = planner.plan_gaussian(state, rng, Y_ref, planner.cfg.ndiffuse)
        y_full.block_until_ready()

    t_spline, t_rollout, t_update, t_env_shift, t_full_plan = [], [], [], [], []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        rng, Y0s, us = sample_and_spline(rng, Y_ref, f0)
        us.block_until_ready()
        t_spline.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rewss = rollout_only(state, us)
        rewss.block_until_ready()
        t_rollout.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        weight_and_update(Y0s, rewss).block_until_ready()
        t_update.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _, y_tmp = step_and_shift(state, Y_ref)
        y_tmp.block_until_ready()
        t_env_shift.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rng, y_full, _, _ = planner.plan_gaussian(state, rng, Y_ref, planner.cfg.ndiffuse)
        y_full.block_until_ready()
        t_full_plan.append((time.perf_counter() - t0) * 1000.0)

    L = planner.cfg.ndiffuse
    spline_per_step = float(np.median(t_spline)) * L
    rollout_per_step = float(np.median(t_rollout)) * L
    update_per_step = float(np.median(t_update)) * L
    env_shift_per_step = float(np.median(t_env_shift))
    fused_plan_ms = float(np.median(t_full_plan))
    total_step_ms = fused_plan_ms + env_shift_per_step
    sum_parts_ms = spline_per_step + rollout_per_step + update_per_step + env_shift_per_step

    return {
        "ndiffuse": L,
        "nsample": planner.cfg.nsample,
        "b_step": L * (planner.cfg.nsample + 1),
        "physics_steps_per_control_step": L * (planner.cfg.nsample + 1) * (planner.cfg.hsample + 1),
        "spline_sample_ms_per_iter": float(np.median(t_spline)),
        "rollout_ms_per_iter": float(np.median(t_rollout)),
        "update_ms_per_iter": float(np.median(t_update)),
        "env_step_and_shift_ms": env_shift_per_step,
        "fused_plan_ms_per_step": fused_plan_ms,
        "fused_plan_iqr_ms": float(np.percentile(t_full_plan, 75) - np.percentile(t_full_plan, 25)),
        "total_control_step_ms": total_step_ms,
        "effective_hz": 1000.0 / total_step_ms,
        "rollout_fraction_of_sum": rollout_per_step / sum_parts_ms,
        "rollout_fraction_of_fused_total": min(1.0, rollout_per_step / total_step_ms),
    }


def main():
    """Run upstream Go2 trot episode, profile compute stages, and save outputs.

    Author: wc2975

    Inputs (CLI):
        --out-dir (str): Output directory for native_repro.npz and native_repro_summary.json.

    Outputs:
        Writes native_repro.npz (trajectory & per-step timing) and
        native_repro_summary.json (metrics, component profile, memory snapshot).

    Pseudo-code:
        build upstream NativeReproConfig env and HeadlessDIALPlanner (B_step=4098)
        execute 400-step episode recording per-step wall time, velocities, rewards
        call profile_components() on steady-state snapshot
        score full and post-1s steady-state velocity tracking
        save native_repro.npz and native_repro_summary.json
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = NativeReproConfig()

    print(
        f"Native Go2 trot | device={jax.devices()} | H={cfg.hsample}, knots={cfg.hnode + 1}, "
        f"Nsample={cfg.nsample}, L={cfg.ndiffuse}, L_init={cfg.ndiffuse_init}"
    )

    env = make_native_trot_env(cfg)
    pcfg = PlannerConfig(
        nsample=cfg.nsample,
        hsample=cfg.hsample,
        hnode=cfg.hnode,
        ndiffuse=cfg.ndiffuse,
        ndiffuse_init=cfg.ndiffuse_init,
        temp_sample=cfg.temp_sample,
        horizon_diffuse_factor=cfg.horizon_diffuse_factor,
        traj_diffuse_factor=cfg.traj_diffuse_factor,
        sigma_scale=cfg.sigma_scale,
        dt=cfg.dt,
    )
    planner = HeadlessDIALPlanner(pcfg, env)

    rng = jax.random.PRNGKey(cfg.seed)
    rng, reset_rng = jax.random.split(rng)
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)
    state = reset_fn(reset_rng)
    Y0 = jnp.zeros((pcfg.hnode + 1, planner.nu), dtype=jnp.float32)

    torso_idx = env._torso_idx - 1
    logs = {
        "reward": [],
        "done": [],
        "vb": [],
        "wb": [],
        "vel_tar": [],
        "ang_vel_tar": [],
        "torso_z": [],
        "plan_mean_rew": [],
        "step_ms": [],
    }

    t_init_plan_ms = None
    for t in range(cfg.n_steps):
        t0 = time.perf_counter()
        state = step_fn(state, Y0[0])
        Y_ref = planner.shift(Y0)
        n_diff = cfg.ndiffuse_init if t == 0 else cfg.ndiffuse
        rng, Y0, _, plan_rew = planner.plan_gaussian(state, rng, Y_ref, n_diff)
        Y0.block_until_ready()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if t == 0:
            t_init_plan_ms = dt_ms

        x = state.pipeline_state.x
        xd = state.pipeline_state.xd
        vb = np.asarray(global_to_body_velocity(xd.vel[torso_idx], x.rot[torso_idx]))
        wb = np.asarray(global_to_body_velocity(xd.ang[torso_idx], x.rot[torso_idx]))
        logs["reward"].append(float(state.reward))
        logs["done"].append(float(state.done))
        logs["vb"].append(vb)
        logs["wb"].append(wb)
        logs["vel_tar"].append(np.asarray(state.info["vel_tar"]))
        logs["ang_vel_tar"].append(np.asarray(state.info["ang_vel_tar"]))
        logs["torso_z"].append(float(x.pos[torso_idx, 2]))
        logs["plan_mean_rew"].append(float(plan_rew))
        logs["step_ms"].append(dt_ms)

        if (t + 1) % 100 == 0 or t == 0:
            print(
                f"  step {t+1:3d}/{cfg.n_steps} | vx={vb[0]:+.3f} (tar {state.info['vel_tar'][0]:.2f}) "
                f"| z={x.pos[torso_idx, 2]:.3f} | rew={float(state.reward):+.3f} | {dt_ms:.1f} ms"
            )

    for k in logs:
        logs[k] = np.asarray(logs[k])

    prof = profile_components(planner, state, rng, Y0)
    mem = get_memory_snapshot()

    metrics_full = score_episode(
        logs["vb"], logs["wb"], logs["vel_tar"], logs["ang_vel_tar"],
        logs["done"], logs["reward"], eps=0.20,
    )
    ss = slice(50, cfg.n_steps)  # post 1.0 s command ramp
    metrics_ss = score_episode(
        logs["vb"][ss], logs["wb"][ss], logs["vel_tar"][ss], logs["ang_vel_tar"][ss],
        logs["done"][ss], logs["reward"][ss], eps=0.20,
    )

    steady_step_ms = logs["step_ms"][5:]
    summary = {
        "config": cfg.__dict__,
        "budget": {
            "b_step_ordinary": cfg.ndiffuse * (cfg.nsample + 1),
            "b_init_t0": cfg.ndiffuse_init * (cfg.nsample + 1),
            "total_episode_rollout_evals": (
                cfg.ndiffuse_init * (cfg.nsample + 1)
                + (cfg.n_steps - 1) * cfg.ndiffuse * (cfg.nsample + 1)
            ),
            "physics_steps_per_ordinary_step": (
                cfg.ndiffuse * (cfg.nsample + 1) * (cfg.hsample + 1)
            ),
        },
        "metrics_full_400": metrics_full,
        "metrics_steady_state_after_1s": metrics_ss,
        "episode_timing": {
            "t0_init_plus_jit_ms": t_init_plan_ms,
            "steady_median_ms": float(np.median(steady_step_ms)),
            "steady_mean_ms": float(np.mean(steady_step_ms)),
            "steady_p95_ms": float(np.percentile(steady_step_ms, 95)),
            "steady_hz": float(1000.0 / np.median(steady_step_ms)),
        },
        "component_profile": prof,
        "memory": mem,
    }

    np.savez(os.path.join(args.out_dir, "native_repro.npz"), **logs)
    with open(os.path.join(args.out_dir, "native_repro_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nPlanar RMSE: {metrics_full['raw_rmse']:.4f} m/s "
        f"(vx={metrics_full['vx_rmse']:.4f}, vy={metrics_full['vy_rmse']:.4f})"
    )
    print(
        f"Step latency: {summary['episode_timing']['steady_median_ms']:.2f} ms "
        f"({summary['episode_timing']['steady_hz']:.1f} Hz) | "
        f"rollout share: {prof['rollout_fraction_of_sum'] * 100:.1f}%"
    )
    print(f"Memory: RSS={mem['vm_rss_gb']:.2f} GB, JAX peak={mem['jax_peak_gb']:.3f} GB")


if __name__ == "__main__":
    main()
