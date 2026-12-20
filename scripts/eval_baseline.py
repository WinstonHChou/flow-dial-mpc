"""Evaluate Gaussian DIAL-MPC across the sampling-budget ladder (B32..B4098).

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

import argparse
import glob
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

from flow_dial.benchmarks import ensure_benchmark_sets, load_benchmark_set
from flow_dial.config import BUDGET_LADDER, BudgetSpec, ControlledBenchmarkConfig
from flow_dial.env import make_controlled_go2_env
from flow_dial.metrics import cluster_mean_ci95, paired_cluster_bootstrap, score_episode
from flow_dial.planner import HeadlessDIALPlanner, PlannerConfig

METRICS_KEYS = (
    "survived",
    "success",
    "first_fail_step",
    "raw_rmse",
    "lin_vel_rmse",
    "penalized_rmse",
    "mean_reward",
    "vx_rmse",
    "vy_rmse",
    "wz_rmse",
    "yaw_rmse",
)


def measure_step_latency(
    planner: HeadlessDIALPlanner, state, rng, n_warmup: int = 5, n_iters: int = 25
):
    """Benchmark synchronized single-step wall-clock latency for Gaussian DIAL-MPC.

    Author: wc2975

    Inputs:
        planner (HeadlessDIALPlanner): Configured DIAL-MPC planner.
        state (State): Initial Go2 MJX state.
        rng (jax.Array): JAX PRNGKey.
        n_warmup (int): Untimed JIT warmup steps (default 5).
        n_iters (int): Timed synchronized steps (default 25).

    Outputs:
        Dict[str, float]: median_ms, mean_ms, p95_ms, iqr_ms, effective_hz.

    Pseudo-code:
        JIT-compile one_control_step = env.step + shift + plan_gaussian(ndiffuse)
        run n_warmup steps with block_until_ready()
        time n_iters synchronized steps and return summary latency statistics
    """
    Y_ref = jnp.zeros((planner.n_knots, planner.nu), dtype=jnp.float32)

    @jax.jit
    def one_control_step(s, r, y):
        s_next = planner.env.step(s, y[0])
        y_shift = planner.shift(y)
        r_next, y_next, _, _ = planner.plan_gaussian(
            s_next, r, y_shift, planner.cfg.ndiffuse
        )
        return s_next, r_next, y_next

    s, r, y = state, rng, Y_ref
    for _ in range(n_warmup):
        s, r, y = one_control_step(s, r, y)
        y.block_until_ready()

    times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        s, r, y = one_control_step(s, r, y)
        y.block_until_ready()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "median_ms": float(np.median(times_ms)),
        "mean_ms": float(np.mean(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "iqr_ms": float(np.percentile(times_ms, 75) - np.percentile(times_ms, 25)),
        "effective_hz": float(1000.0 / np.median(times_ms)),
    }


def auto_batch_size(nsample: int, n_eps: int) -> int:
    """Choose largest GPU-safe episode batch size dividing n_eps for a given nsample.

    Author: wc2975

    Inputs:
        nsample (int): Candidate samples per iteration.
        n_eps (int): Total episodes to batch over.

    Outputs:
        int: Batch size bs dividing n_eps (in [1, 25]).

    Pseudo-code:
        pick ceiling bs based on nsample (25/10/5/2 for memory scaling)
        scan downward from min(bs, n_eps) to 1 and return first divisor of n_eps
    """
    if nsample <= 31:
        bs = 25
    elif nsample <= 127:
        bs = 10
    elif nsample <= 511:
        bs = 5
    else:
        bs = 2
    for cand in range(min(bs, n_eps), 0, -1):
        if n_eps % cand == 0:
            return cand
    return 1


def run_budget_shards(
    env,
    bench_cfg: ControlledBenchmarkConfig,
    budget: BudgetSpec,
    ics: dict,
    n_ics: int,
    seeds: tuple,
    shard_dir: str,
    out_name: str,
    execute_best: bool = False,
    batch_size: int = 0,
    overwrite: bool = False,
    ic_start: int = 0,
    ic_end: int = -1,
):
    """Run resumable per-seed Gaussian DIAL-MPC episodes and save metric shards.

    Author: wc2975

    Inputs:
        env (ControlledGo2Env): Nominal (or mass-shifted) Go2 MJX environment.
        bench_cfg (ControlledBenchmarkConfig): Shared benchmark parameters.
        budget (BudgetSpec): Sampling budget specification (nsample, ndiffuse).
        ics (dict): Frozen initial-condition dictionary.
        n_ics (int): Number of ICs to evaluate.
        seeds (tuple): Evaluation seed integers (e.g., (0, 1, 2)).
        shard_dir (str): Directory for per-seed .npz shard files and latency JSON.
        out_name (str): Filename prefix (default "baseline_dial").
        execute_best (bool): If True, execute argmax candidate instead of mean.
        batch_size (int): Explicit batch size (0 = auto_batch_size).
        overwrite (bool): If True, recompute existing shards.
        ic_start (int), ic_end (int): Optional slice over IC indices.

    Outputs:
        None (writes <out_name>__<budget>__seed<k>.npz and latency JSON in shard_dir).

    Pseudo-code:
        filter seeds to pending shards; return if all exist
        build HeadlessDIALPlanner and measure single-step latency if missing
        choose batch size bs dividing n_slice; build batched/single episode runner
        for each pending seed:
            resume from partial shard if present; run IC batches via JIT runner
            score each episode with score_episode() and atomically save seed shard
    """
    if ic_end < 0 or ic_end > n_ics:
        ic_end = n_ics
    n_slice = ic_end - ic_start
    assert n_slice > 0

    pending_seeds = []
    for seed in seeds:
        shard_path = os.path.join(shard_dir, f"{out_name}__{budget.name}__seed{seed}.npz")
        if overwrite or not os.path.exists(shard_path):
            pending_seeds.append(seed)
        else:
            print(f"  [{budget.name} seed={seed}] exists, skipping")

    if not pending_seeds:
        return

    pcfg = PlannerConfig(
        nsample=budget.nsample,
        hsample=bench_cfg.hsample,
        hnode=bench_cfg.hnode,
        ndiffuse=budget.ndiffuse,
        ndiffuse_init=bench_cfg.ndiffuse_init,
        temp_sample=bench_cfg.temp_sample,
        horizon_diffuse_factor=bench_cfg.horizon_diffuse_factor,
        traj_diffuse_factor=bench_cfg.traj_diffuse_factor,
        sigma_scale=bench_cfg.sigma_scale,
        dt=bench_cfg.dt,
        execute_best=execute_best,
    )
    planner = HeadlessDIALPlanner(pcfg, env)
    reset_with_ic = jax.jit(env.reset_with_ic)
    reset_batched = jax.jit(jax.vmap(env.reset_with_ic, in_axes=(0, 0, 0, 0, 0)))

    lat_path = os.path.join(shard_dir, f"{out_name}__{budget.name}__latency.json")
    if overwrite or not os.path.exists(lat_path):
        s0 = reset_with_ic(
            jnp.asarray(ics["qpos"][0]),
            jnp.asarray(ics["qvel"][0]),
            jnp.asarray(ics["cmd_vel"][0]),
            jnp.asarray(ics["cmd_ang_vel"][0]),
            jax.random.PRNGKey(999),
        )
        latency = measure_step_latency(planner, s0, jax.random.PRNGKey(1000))
        with open(lat_path, "w") as f:
            json.dump(latency, f, indent=2)
        print(
            f"  [{budget.name}] latency: {latency['median_ms']:.2f} ms/step "
            f"({latency['effective_hz']:.1f} Hz)"
        )

    bs = auto_batch_size(budget.nsample, n_slice) if batch_size <= 0 else batch_size
    assert n_slice % bs == 0, f"n_slice={n_slice} must be divisible by batch_size={bs}"

    run_batch = (
        planner.make_batched_episode_runner(n_steps=bench_cfg.n_steps) if bs > 1 else None
    )
    run_single = (
        planner.make_episode_runner(n_steps=bench_cfg.n_steps) if bs == 1 else None
    )

    for seed in pending_seeds:
        partial_path = os.path.join(
            shard_dir, f"{out_name}__{budget.name}__seed{seed}.partial.npz"
        )
        if not overwrite and os.path.exists(partial_path):
            prev = np.load(partial_path)
            arrs = {k: prev[k].copy() for k in METRICS_KEYS}
            done_mask = prev["done_mask"].copy()
            prev_wall = float(prev["wall_time_s"])
        else:
            arrs = {k: np.zeros(n_ics, dtype=np.float64) for k in METRICS_KEYS}
            done_mask = np.zeros(n_ics, dtype=bool)
            prev_wall = 0.0

        t_start = time.perf_counter()
        for start in range(ic_start, ic_end, bs):
            ic_ids = list(range(start, start + bs))
            if all(done_mask[i] for i in ic_ids) and not overwrite:
                continue
            if bs == 1:
                ic_idx = ic_ids[0]
                r = jax.random.PRNGKey(seed * 10000 + ic_idx)
                r, rr = jax.random.split(r)
                init_state = reset_with_ic(
                    jnp.asarray(ics["qpos"][ic_idx]),
                    jnp.asarray(ics["qvel"][ic_idx]),
                    jnp.asarray(ics["cmd_vel"][ic_idx]),
                    jnp.asarray(ics["cmd_ang_vel"][ic_idx]),
                    rr,
                )
                logs = run_single(init_state, r)
                jax.block_until_ready(logs["reward"])
                ep_m = score_episode(
                    vb=np.asarray(logs["vb"]),
                    wb=np.asarray(logs["wb"]),
                    vel_tar=np.asarray(logs["vel_tar"]),
                    ang_vel_tar=np.asarray(logs["ang_vel_tar"]),
                    done=np.asarray(logs["done"]),
                    rewards=np.asarray(logs["reward"]),
                    eps=bench_cfg.tracking_eps,
                    failure_penalty_mult=bench_cfg.failure_penalty_mult,
                    yaw_err=np.asarray(logs["yaw_err"]),
                )
                for k in METRICS_KEYS:
                    arrs[k][ic_idx] = ep_m[k]
                done_mask[ic_idx] = True
            else:
                rngs, rrngs = [], []
                for ic_idx in ic_ids:
                    r = jax.random.PRNGKey(seed * 10000 + ic_idx)
                    r, rr = jax.random.split(r)
                    rngs.append(r)
                    rrngs.append(rr)
                init_states = reset_batched(
                    jnp.asarray(ics["qpos"][ic_ids]),
                    jnp.asarray(ics["qvel"][ic_ids]),
                    jnp.asarray(ics["cmd_vel"][ic_ids]),
                    jnp.asarray(ics["cmd_ang_vel"][ic_ids]),
                    jnp.stack(rrngs, axis=0),
                )
                logs = run_batch(init_states, jnp.stack(rngs, axis=0))
                jax.block_until_ready(logs["reward"])
                vb_b = np.asarray(logs["vb"])
                wb_b = np.asarray(logs["wb"])
                vt_b = np.asarray(logs["vel_tar"])
                at_b = np.asarray(logs["ang_vel_tar"])
                dn_b = np.asarray(logs["done"])
                rw_b = np.asarray(logs["reward"])
                ye_b = np.asarray(logs["yaw_err"])
                for j, ic_idx in enumerate(ic_ids):
                    ep_m = score_episode(
                        vb=vb_b[j],
                        wb=wb_b[j],
                        vel_tar=vt_b[j],
                        ang_vel_tar=at_b[j],
                        done=dn_b[j],
                        rewards=rw_b[j],
                        eps=bench_cfg.tracking_eps,
                        failure_penalty_mult=bench_cfg.failure_penalty_mult,
                        yaw_err=ye_b[j],
                    )
                    for k in METRICS_KEYS:
                        arrs[k][ic_idx] = ep_m[k]
                    done_mask[ic_idx] = True

        wall_s = prev_wall + (time.perf_counter() - t_start)
        if bool(np.all(done_mask)):
            shard_path = os.path.join(shard_dir, f"{out_name}__{budget.name}__seed{seed}.npz")
            np.savez(
                shard_path,
                wall_time_s=np.array(wall_s),
                seed=np.array(seed),
                n_ics=np.array(n_ics),
                **arrs,
            )
            if os.path.exists(partial_path):
                os.remove(partial_path)
            print(
                f"  [{budget.name} | seed={seed} | bs={bs}] {n_ics} ICs in {wall_s:.1f}s "
                f"| surv={arrs['survived'].mean() * 100:5.1f}% succ={arrs['success'].mean() * 100:5.1f}% "
                f"| penRMSE={arrs['penalized_rmse'].mean():.4f}"
            )
        else:
            np.savez(
                partial_path,
                wall_time_s=np.array(wall_s),
                seed=np.array(seed),
                n_ics=np.array(n_ics),
                done_mask=done_mask,
                **arrs,
            )
            n_done = int(done_mask.sum())
            print(
                f"  [{budget.name} | seed={seed} | bs={bs}] slice [{ic_start}:{ic_end}] saved "
                f"({n_done}/{n_ics} done, {wall_s:.1f}s)"
            )


def merge_shards(
    bench_cfg: ControlledBenchmarkConfig,
    shard_dir: str,
    out_dir: str,
    out_name: str,
    execute_best: bool = False,
):
    """Aggregate per-seed baseline shards, compute cluster-bootstrap CIs, and save JSON/NPZ.

    Author: wc2975

    Inputs:
        bench_cfg (ControlledBenchmarkConfig): Bootstrap and threshold config.
        shard_dir (str): Directory containing per-seed shard .npz files.
        out_dir (str): Output directory for merged summary JSON and grids NPZ.
        out_name (str): Prefix (e.g., "baseline_dial").
        execute_best (bool): Metadata flag recorded in summary JSON.

    Outputs:
        None (writes <out_dir>/<out_name>.json and <out_dir>/<out_name>_grids.npz).

    Pseudo-code:
        for each budget in BUDGET_LADDER:
            load and stack all seed shards into (N_ic, N_seeds) metric grids
            compute 95% cluster-bootstrap CIs via cluster_mean_ci95()
        if B4098 reference exists, compute paired non-inferiority vs B4098 for each budget
        write merged JSON summary and grids NPZ; print summary table
    """
    all_summaries = {}
    all_grids = {}

    for budget in BUDGET_LADDER:
        pattern = os.path.join(shard_dir, f"{out_name}__{budget.name}__seed*.npz")
        shard_files = sorted(
            p for p in glob.glob(pattern) if not p.endswith(".partial.npz")
        )
        if not shard_files:
            continue

        loaded = [np.load(p) for p in shard_files]
        seeds = [int(d["seed"]) for d in loaded]
        order = np.argsort(seeds)
        loaded = [loaded[i] for i in order]
        seeds = [seeds[i] for i in order]

        n_ics = int(loaded[0]["n_ics"])
        grid = {k: np.stack([d[k] for d in loaded], axis=1) for k in METRICS_KEYS}
        wall_total = float(sum(float(d["wall_time_s"]) for d in loaded))

        lat_path = os.path.join(shard_dir, f"{out_name}__{budget.name}__latency.json")
        if os.path.exists(lat_path):
            with open(lat_path) as f:
                latency = json.load(f)
        else:
            latency = {}

        succ_m, succ_lo, succ_hi = cluster_mean_ci95(grid["success"])
        surv_m, surv_lo, surv_hi = cluster_mean_ci95(grid["survived"])
        prmse_m, prmse_lo, prmse_hi = cluster_mean_ci95(grid["penalized_rmse"])
        rrmse_m, rrmse_lo, rrmse_hi = cluster_mean_ci95(grid["raw_rmse"])
        rew_m, rew_lo, rew_hi = cluster_mean_ci95(grid["mean_reward"])

        all_summaries[budget.name] = {
            "budget_name": budget.name,
            "nsample": budget.nsample,
            "ndiffuse": budget.ndiffuse,
            "b_step": budget.b_step,
            "b_init_t0": bench_cfg.ndiffuse_init * (budget.nsample + 1),
            "physics_steps_per_control_step": budget.physics_steps_per_control_step(
                bench_cfg.hsample
            ),
            "execute_best": execute_best,
            "n_ics": n_ics,
            "seeds": seeds,
            "total_episodes": n_ics * len(seeds),
            "wall_time_s": wall_total,
            "latency": latency,
            "success_rate": {"mean": succ_m, "ci95_low": succ_lo, "ci95_high": succ_hi},
            "survival_rate": {"mean": surv_m, "ci95_low": surv_lo, "ci95_high": surv_hi},
            "penalized_rmse": {"mean": prmse_m, "ci95_low": prmse_lo, "ci95_high": prmse_hi},
            "raw_rmse": {"mean": rrmse_m, "ci95_low": rrmse_lo, "ci95_high": rrmse_hi},
            "mean_reward": {"mean": rew_m, "ci95_low": rew_lo, "ci95_high": rew_hi},
            "vx_rmse_mean": float(grid["vx_rmse"].mean()),
            "vy_rmse_mean": float(grid["vy_rmse"].mean()),
            "wz_rmse_mean": float(grid["wz_rmse"].mean()),
            "yaw_rmse_mean": float(grid["yaw_rmse"].mean()),
        }
        for k, arr in grid.items():
            all_grids[f"{budget.name}__{k}"] = arr

    payload = {
        "benchmark_config": bench_cfg.__dict__,
        "results": all_summaries,
    }

    if "B4098" in all_summaries:
        ref_succ = all_grids["B4098__success"]
        ref_rmse = all_grids["B4098__penalized_rmse"]
        paired_vs_full = {}
        for bname in all_summaries:
            if bname == "B4098":
                continue
            if all_grids[f"{bname}__success"].shape == ref_succ.shape:
                paired_vs_full[bname] = paired_cluster_bootstrap(
                    all_grids[f"{bname}__success"],
                    all_grids[f"{bname}__penalized_rmse"],
                    ref_succ,
                    ref_rmse,
                    n_resamples=bench_cfg.bootstrap_n_resamples,
                    alpha=bench_cfg.bootstrap_alpha,
                )
        payload["paired_vs_B4098"] = paired_vs_full

    out_json = os.path.join(out_dir, f"{out_name}.json")
    out_npz = os.path.join(out_dir, f"{out_name}_grids.npz")
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    np.savez(out_npz, **all_grids)

    print(f"\nMerged summary: {out_json}")
    print(f"{'Budget':<8} {'B_step':>6} {'Eps':>4} {'Surv%':>7} {'Succ%':>7} {'PenRMSE':>9} {'RawRMSE':>9} {'ms/step':>8} {'Hz':>6}")
    for b in BUDGET_LADDER:
        if b.name not in all_summaries:
            continue
        r = all_summaries[b.name]
        lat_ms = r["latency"].get("median_ms", float("nan"))
        hz = r["latency"].get("effective_hz", float("nan"))
        print(
            f"{b.name:<8} {r['b_step']:>6d} {r['total_episodes']:>4d} "
            f"{r['survival_rate']['mean'] * 100:>6.1f}% "
            f"{r['success_rate']['mean'] * 100:>6.1f}% "
            f"{r['penalized_rmse']['mean']:>9.4f} "
            f"{r['raw_rmse']['mean']:>9.4f} "
            f"{lat_ms:>8.2f} {hz:>6.1f}"
        )


def main():
    """CLI entry point for the Gaussian DIAL-MPC nominal budget sweep.

    Author: wc2975

    Inputs (CLI):
        --n-ics, --seeds, --budgets, --out-dir, --out-name, --execute-best,
        --extra-mass, --batch-size, --ic-start, --ic-end, --overwrite, --merge-only.

    Outputs:
        Produces <out-dir>/<out-name>.json and <out-dir>/<out-name>_grids.npz.

    Pseudo-code:
        parse CLI arguments and ensure frozen benchmark IC sets exist
        if not --merge-only: run run_budget_shards() for every requested budget
        call merge_shards() to aggregate statistics and write final outputs
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-ics", type=int, default=50)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument(
        "--budgets",
        type=str,
        default="B32,B64,B128,B256,B512,B1024,B2048,B4098",
    )
    parser.add_argument("--out-dir", type=str, default="data/results")
    parser.add_argument("--out-name", type=str, default="baseline_dial")
    parser.add_argument("--execute-best", action="store_true")
    parser.add_argument("--extra-mass", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--ic-start", type=int, default=0)
    parser.add_argument("--ic-end", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    bench_cfg = ControlledBenchmarkConfig()
    shard_dir = os.path.join(args.out_dir, "shards_baseline")
    os.makedirs(shard_dir, exist_ok=True)

    if args.merge_only:
        merge_shards(bench_cfg, shard_dir, args.out_dir, args.out_name, args.execute_best)
        return

    paths = ensure_benchmark_sets(cfg=bench_cfg)
    ics = load_benchmark_set(paths["nominal"])
    seeds = tuple(int(s) for s in args.seeds.split(","))
    budget_map = {b.name: b for b in BUDGET_LADDER}
    selected_budgets = [budget_map[name.strip()] for name in args.budgets.split(",")]

    env = make_controlled_go2_env(bench_cfg, extra_base_mass_kg=args.extra_mass)
    for budget in selected_budgets:
        print(f"\n[{budget.name}] Nsample={budget.nsample}, B_step={budget.b_step}")
        run_budget_shards(
            env=env,
            bench_cfg=bench_cfg,
            budget=budget,
            ics=ics,
            n_ics=args.n_ics,
            seeds=seeds,
            shard_dir=shard_dir,
            out_name=args.out_name,
            execute_best=args.execute_best,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
            ic_start=args.ic_start,
            ic_end=args.ic_end,
        )

    merge_shards(bench_cfg, shard_dir, args.out_dir, args.out_name, args.execute_best)


if __name__ == "__main__":
    main()
