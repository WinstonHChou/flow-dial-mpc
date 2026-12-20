"""Evaluate Flow-DIAL and nominal ablations on the 50-IC nominal benchmark.

Author: Winston Chou (wc2975)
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

from flow_dial.benchmarks import ensure_benchmark_sets, load_benchmark_set
from flow_dial.config import BUDGET_LADDER, BudgetSpec, ControlledBenchmarkConfig
from flow_dial.env import make_controlled_go2_env
from flow_dial.features import extract_base_state, extract_context
from flow_dial.flow_model import build_flow_sampler, load_checkpoint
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
    "elite_diversity",
    "flow_weight_share",
)


def auto_batch_size(nsample: int, n_eps: int) -> int:
    """Pick the largest GPU-safe episode batch size dividing `n_eps` for a given `nsample`."""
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


def atomic_savez(path: str, **arrays):
    """Write a `.npz` archive via temp file + `os.replace`."""
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def parse_arm_spec(arm: str, rho_override: float):
    """Resolve an arm name (e.g. `flow_rho50`, `direct_flow`, `gauss_best`) into `(kind, rho, execute_best)`."""
    if arm == "gauss_best":
        return "gauss_best", 0.0, True
    if arm == "gauss_div":
        return "flow", 0.0, False
    if arm.startswith("direct_flow"):
        return "direct", 1.0, False
    if rho_override >= 0.0:
        return "flow", rho_override, False
    if "rho25" in arm:
        return "flow", 0.25, False
    if "rho50" in arm:
        return "flow", 0.50, False
    if "rho75" in arm:
        return "flow", 0.75, False
    if "rho100" in arm:
        return "flow", 1.00, False
    raise ValueError(
        f"Cannot infer rho from arm='{arm}'. Pass --rho or include rho25/rho50/rho75/rho100."
    )


def measure_flow_step_latency(
    planner: HeadlessDIALPlanner,
    state,
    rng,
    sample_deltas_fn,
    rho: float,
    n_warmup: int = 5,
    n_iters: int = 25,
):
    """Time one synchronized Flow-DIAL step (env.step + context + flow sampling + DIAL annealing) (wc2975)."""
    torso_idx = planner.env._torso_idx - 1
    dt = planner.cfg.dt
    step_factors = planner.make_diffuse_factors(planner.cfg.ndiffuse)
    n_flow = max(0, min(planner.cfg.nsample, int(round(rho * planner.cfg.nsample))))

    @jax.jit
    def one_step(s, prev_base, r, y):
        action = y[0]
        s_next = planner.env.step(s, action)
        ctx = extract_context(s_next, prev_base, action, torso_idx=torso_idx, dt=dt)
        curr_base = extract_base_state(s_next, torso_idx)
        y_ref = planner.shift(y)

        if n_flow > 0 and sample_deltas_fn is not None:
            r, fr = jax.random.split(r)
            f_deltas = sample_deltas_fn(fr, ctx, y_ref, n_flow)
        else:
            f_deltas = None

        r, y_cur, _, _ = planner._reverse_once_core(
            s_next, r, y_ref, step_factors[0], flow_deltas=f_deltas
        )
        if planner.cfg.ndiffuse > 1:
            def scan_rest(carry, factor):
                rc, yc = carry
                rc, yn, _, _ = planner._reverse_once_core(
                    s_next, rc, yc, factor, flow_deltas=None
                )
                return (rc, yn), None

            (r, y_cur), _ = jax.lax.scan(scan_rest, (r, y_cur), step_factors[1:])
        return s_next, curr_base, r, y_cur

    s = state
    pb = extract_base_state(state, torso_idx)
    r = rng
    y = jnp.zeros((planner.n_knots, planner.nu), dtype=jnp.float32)

    for _ in range(n_warmup):
        s, pb, r, y = one_step(s, pb, r, y)
        y.block_until_ready()

    times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        s, pb, r, y = one_step(s, pb, r, y)
        y.block_until_ready()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "median_ms": float(np.median(times_ms)),
        "mean_ms": float(np.mean(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "iqr_ms": float(np.percentile(times_ms, 75) - np.percentile(times_ms, 25)),
        "effective_hz": float(1000.0 / np.median(times_ms)),
    }


def measure_direct_step_latency(
    planner: HeadlessDIALPlanner,
    state,
    rng,
    sample_deltas_fn,
    n_avg: int = 1,
    n_warmup: int = 5,
    n_iters: int = 25,
):
    """Time one synchronized direct open-loop flow step (`B_step = 0`)."""
    torso_idx = planner.env._torso_idx - 1
    dt = planner.cfg.dt

    @jax.jit
    def one_step(s, prev_base, r, y):
        action = y[0]
        s_next = planner.env.step(s, action)
        ctx = extract_context(s_next, prev_base, action, torso_idx=torso_idx, dt=dt)
        curr_base = extract_base_state(s_next, torso_idx)
        y_ref = planner.shift(y)
        r, fr = jax.random.split(r)
        deltas = sample_deltas_fn(fr, ctx, y_ref, n_avg)
        y_next = jnp.clip(y_ref + jnp.mean(deltas, axis=0), -1.0, 1.0)
        return s_next, curr_base, r, y_next

    s = state
    pb = extract_base_state(state, torso_idx)
    r = rng
    y = jnp.zeros((planner.n_knots, planner.nu), dtype=jnp.float32)

    for _ in range(n_warmup):
        s, pb, r, y = one_step(s, pb, r, y)
        y.block_until_ready()

    times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        s, pb, r, y = one_step(s, pb, r, y)
        y.block_until_ready()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "median_ms": float(np.median(times_ms)),
        "mean_ms": float(np.mean(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "iqr_ms": float(np.percentile(times_ms, 75) - np.percentile(times_ms, 25)),
        "effective_hz": float(1000.0 / np.median(times_ms)),
    }


def score_with_extras(logs_i: dict, bench_cfg: ControlledBenchmarkConfig) -> dict:
    """Run `score_episode` and attach pre-failure mean `elite_diversity` and `flow_weight_share`."""
    ep_m = score_episode(
        vb=logs_i["vb"],
        wb=logs_i["wb"],
        vel_tar=logs_i["vel_tar"],
        ang_vel_tar=logs_i["ang_vel_tar"],
        done=logs_i["done"],
        rewards=logs_i["reward"],
        eps=bench_cfg.tracking_eps,
        failure_penalty_mult=bench_cfg.failure_penalty_mult,
        yaw_err=logs_i["yaw_err"],
    )
    t_end = int(ep_m["first_fail_step"])
    if "elite_diversity" in logs_i and t_end > 1:
        ep_m["elite_diversity"] = float(np.mean(logs_i["elite_diversity"][1:t_end]))
    else:
        ep_m["elite_diversity"] = float("nan")
    if "flow_weight_share" in logs_i and t_end > 1:
        ep_m["flow_weight_share"] = float(np.mean(logs_i["flow_weight_share"][1:t_end]))
    else:
        ep_m["flow_weight_share"] = float("nan")
    return ep_m


def run_arm_budget(
    env,
    bench_cfg: ControlledBenchmarkConfig,
    arm: str,
    kind: str,
    rho: float,
    execute_best: bool,
    budget: BudgetSpec,
    sample_deltas_fn,
    ics: dict,
    n_ics: int,
    seeds: tuple,
    shard_dir: str,
    n_avg_direct: int = 1,
    batch_size: int = 0,
    overwrite: bool = False,
):
    """Run resumable per-seed nominal evaluation for one `(arm, budget)` cell (wc2975).

    Caches single-step latency JSON, builds the matching batched runner (direct,
    best-candidate Gaussian, or Flow-DIAL), runs pending seeds, and writes
    `<arm>__<bname>__seed<k>.npz`.
    """
    bname = "B0" if kind == "direct" else budget.name
    pending_seeds = []
    for seed in seeds:
        sp = os.path.join(shard_dir, f"{arm}__{bname}__seed{seed}.npz")
        if overwrite or not os.path.exists(sp):
            pending_seeds.append(seed)
        else:
            print(f"  [{arm} | {bname} | seed={seed}] exists, skipping")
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

    lat_path = os.path.join(shard_dir, f"{arm}__{bname}__latency.json")
    if overwrite or not os.path.exists(lat_path):
        s0 = reset_with_ic(
            jnp.asarray(ics["qpos"][0]),
            jnp.asarray(ics["qvel"][0]),
            jnp.asarray(ics["cmd_vel"][0]),
            jnp.asarray(ics["cmd_ang_vel"][0]),
            jax.random.PRNGKey(999),
        )
        if kind == "direct":
            lat = measure_direct_step_latency(
                planner, s0, jax.random.PRNGKey(1000), sample_deltas_fn, n_avg=n_avg_direct
            )
        else:
            lat = measure_flow_step_latency(
                planner, s0, jax.random.PRNGKey(1000), sample_deltas_fn, rho=rho
            )
        with open(lat_path, "w") as f:
            json.dump(lat, f, indent=2)
        print(
            f"  [{arm} | {bname}] latency: {lat['median_ms']:.2f} ms/step ({lat['effective_hz']:.1f} Hz)",
            flush=True,
        )

    bs = auto_batch_size(budget.nsample, n_ics) if batch_size <= 0 else batch_size
    assert n_ics % bs == 0, f"n_ics={n_ics} must be divisible by batch_size={bs}"

    if kind == "direct":
        single = planner.make_direct_flow_runner(
            n_steps=bench_cfg.n_steps,
            sample_deltas_fn=sample_deltas_fn,
            n_avg=n_avg_direct,
        )
        run_batch = jax.jit(jax.vmap(single, in_axes=(0, 0)))
    elif kind == "gauss_best":
        run_batch = planner.make_batched_episode_runner(n_steps=bench_cfg.n_steps)
    else:
        run_batch = planner.make_batched_flow_episode_runner(
            n_steps=bench_cfg.n_steps,
            sample_deltas_fn=sample_deltas_fn,
            rho=rho,
        )

    for seed in pending_seeds:
        arrs = {k: np.zeros(n_ics, dtype=np.float64) for k in METRICS_KEYS}
        t0 = time.perf_counter()
        for start in range(0, n_ics, bs):
            ic_ids = list(range(start, start + bs))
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
            logs_np = {k: np.asarray(v) for k, v in logs.items()}
            for j, ic_idx in enumerate(ic_ids):
                logs_j = {k: v[j] for k, v in logs_np.items()}
                ep_m = score_with_extras(logs_j, bench_cfg)
                for k in METRICS_KEYS:
                    arrs[k][ic_idx] = ep_m[k]

        wall_s = time.perf_counter() - t0
        sp = os.path.join(shard_dir, f"{arm}__{bname}__seed{seed}.npz")
        atomic_savez(
            sp,
            wall_time_s=np.array(wall_s),
            seed=np.array(seed),
            n_ics=np.array(n_ics),
            rho=np.array(rho),
            **arrs,
        )
        div_str = (
            f"div={np.nanmean(arrs['elite_diversity']):.3f} fw={np.nanmean(arrs['flow_weight_share']):.2f}"
            if not np.all(np.isnan(arrs["elite_diversity"]))
            else "div=n/a"
        )
        print(
            f"  [{arm} | {bname} | seed={seed} | bs={bs}] {n_ics} ICs in {wall_s:.1f}s "
            f"| surv={arrs['survived'].mean() * 100:5.1f}% succ={arrs['success'].mean() * 100:5.1f}% "
            f"| penRMSE={arrs['penalized_rmse'].mean():.4f} | {div_str}",
            flush=True,
        )


def merge_nominal_shards(
    bench_cfg: ControlledBenchmarkConfig,
    shard_dir: str,
    out_dir: str,
    baseline_grids_path: str,
):
    """Merge nominal shards, run paired cluster-bootstrap + non-inferiority tests vs Gaussian, and save outputs (wc2975)."""
    budget_map = {b.name: b for b in BUDGET_LADDER}
    baseline_grids = (
        np.load(baseline_grids_path) if os.path.exists(baseline_grids_path) else None
    )

    shard_files = sorted(glob.glob(os.path.join(shard_dir, "*__*__seed*.npz")))
    groups = {}
    for p in shard_files:
        base = os.path.basename(p).replace(".npz", "")
        parts = base.split("__")
        if len(parts) != 3:
            continue
        arm, bname, _ = parts
        groups.setdefault((arm, bname), []).append(p)

    summaries = {}
    all_grids = {}
    paired_vs_b4098 = {}
    paired_vs_matched = {}

    for (arm, bname), files in sorted(groups.items()):
        loaded = [np.load(p) for p in files]
        seeds = [int(d["seed"]) for d in loaded]
        order = np.argsort(seeds)
        loaded = [loaded[i] for i in order]
        seeds = [seeds[i] for i in order]
        n_ics = int(loaded[0]["n_ics"])
        rho = float(loaded[0]["rho"])

        grid = {k: np.stack([d[k] for d in loaded], axis=1) for k in METRICS_KEYS}
        wall_total = float(sum(float(d["wall_time_s"]) for d in loaded))

        lat_path = os.path.join(shard_dir, f"{arm}__{bname}__latency.json")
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

        b_step = 0 if bname == "B0" else budget_map[bname].b_step
        nsample = 0 if bname == "B0" else budget_map[bname].nsample

        key = f"{arm}__{bname}"
        summaries[key] = {
            "arm": arm,
            "budget_name": bname,
            "b_step": b_step,
            "nsample": nsample,
            "rho": rho,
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
            "elite_diversity_mean": float(np.nanmean(grid["elite_diversity"])),
            "flow_weight_share_mean": float(np.nanmean(grid["flow_weight_share"])),
            "vx_rmse_mean": float(grid["vx_rmse"].mean()),
            "vy_rmse_mean": float(grid["vy_rmse"].mean()),
            "yaw_rmse_mean": float(grid["yaw_rmse"].mean()),
        }

        for k, arr in grid.items():
            all_grids[f"{key}__{k}"] = arr

        if baseline_grids is not None and "B4098__success" in baseline_grids:
            ref_s = baseline_grids["B4098__success"]
            ref_r = baseline_grids["B4098__penalized_rmse"]
            if grid["success"].shape == ref_s.shape:
                p4_res = paired_cluster_bootstrap(
                    grid["success"],
                    grid["penalized_rmse"],
                    ref_s,
                    ref_r,
                    n_resamples=bench_cfg.bootstrap_n_resamples,
                    alpha=bench_cfg.bootstrap_alpha,
                )
                p4_res["non_inferior"] = bool(
                    p4_res["delta_success_lb95"] >= bench_cfg.min_success_diff
                    and p4_res["rmse_ratio_ub95"] <= bench_cfg.max_rmse_ratio
                )
                paired_vs_b4098[key] = p4_res
            if f"{bname}__success" in baseline_grids:
                ms = baseline_grids[f"{bname}__success"]
                mr = baseline_grids[f"{bname}__penalized_rmse"]
                if grid["success"].shape == ms.shape:
                    paired_vs_matched[key] = paired_cluster_bootstrap(
                        grid["success"],
                        grid["penalized_rmse"],
                        ms,
                        mr,
                        n_resamples=bench_cfg.bootstrap_n_resamples,
                        alpha=bench_cfg.bootstrap_alpha,
                    )

    payload = {
        "benchmark_config": bench_cfg.__dict__,
        "results": summaries,
        "paired_vs_B4098_gaussian": paired_vs_b4098,
        "paired_vs_matched_gaussian": paired_vs_matched,
    }

    out_json = os.path.join(out_dir, "nominal_summary.json")
    out_npz = os.path.join(out_dir, "nominal_grids.npz")
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    np.savez(out_npz, **all_grids)

    print(f"\nMerged summary: {out_json}")
    print(
        f"{'Arm':<16} {'Budget':<7} {'Eps':>4} {'Succ%':>7} {'PenRMSE':>9} "
        f"{'Div':>6} {'FW':>5} {'ms':>7} | {'dSucc vs Match':>15} {'NI vs B4098':>11}"
    )
    for key, r in summaries.items():
        lat_ms = r["latency"].get("median_ms", float("nan"))
        div_v = r["elite_diversity_mean"]
        fw_v = r["flow_weight_share_mean"]
        pm = paired_vs_matched.get(key)
        p4 = paired_vs_b4098.get(key)
        m_str = f"{pm['delta_success_point'] * 100:+6.2f} pp" if pm else "n/a"
        ni_str = "PASS" if (p4 and p4["non_inferior"]) else ("FAIL" if p4 else "n/a")
        print(
            f"{r['arm']:<16} {r['budget_name']:<7} {r['total_episodes']:>4d} "
            f"{r['success_rate']['mean'] * 100:>6.1f}% {r['penalized_rmse']['mean']:>9.4f} "
            f"{div_v:>6.3f} {fw_v:>5.2f} {lat_ms:>7.2f} | {m_str:>15} {ni_str:>11}"
        )


def main():
    """CLI entry point for nominal Flow-DIAL and ablation evaluations."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", type=str, default="flow_rho50")
    parser.add_argument("--rho", type=float, default=-1.0)
    parser.add_argument("--ckpt", type=str, default="checkpoints/flow_warm_residual.pkl")
    parser.add_argument("--euler-steps", type=int, default=4)
    parser.add_argument("--n-avg-direct", type=int, default=1)
    parser.add_argument("--budgets", type=str, default="B64,B128,B256,B512,B1024,B2048")
    parser.add_argument("--n-ics", type=int, default=50)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="data/results")
    parser.add_argument(
        "--baseline-grids", type=str, default="data/results/baseline_dial_grids.npz"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    bench_cfg = ControlledBenchmarkConfig()
    shard_dir = os.path.join(args.out_dir, "shards_nominal")
    os.makedirs(shard_dir, exist_ok=True)
    os.makedirs(os.environ["JAX_COMPILATION_CACHE_DIR"], exist_ok=True)

    if args.merge_only:
        merge_nominal_shards(bench_cfg, shard_dir, args.out_dir, args.baseline_grids)
        return

    kind, rho, execute_best = parse_arm_spec(args.arm, args.rho)
    sample_deltas_fn = None
    if kind == "direct" or (kind == "flow" and rho > 0.0):
        ckpt = load_checkpoint(args.ckpt)
        sample_deltas_fn = build_flow_sampler(ckpt, n_euler_steps=args.euler_steps)
        print(
            f"Loaded {args.ckpt} (mode={ckpt.cfg.mode}, euler={args.euler_steps})",
            flush=True,
        )

    paths = ensure_benchmark_sets(cfg=bench_cfg)
    ics = load_benchmark_set(paths["nominal"])
    seeds = tuple(int(s) for s in args.seeds.split(","))
    budget_map = {b.name: b for b in BUDGET_LADDER}
    selected_budgets = (
        [budget_map["B64"]]
        if kind == "direct"
        else [budget_map[name.strip()] for name in args.budgets.split(",")]
    )

    env = make_controlled_go2_env(bench_cfg, extra_base_mass_kg=0.0)
    print(
        f"Nominal eval: arm={args.arm} (kind={kind}, rho={rho}, exec_best={execute_best})",
        flush=True,
    )
    for b in selected_budgets:
        print(f"\n[{args.arm} @ {'B0' if kind == 'direct' else b.name}]", flush=True)
        run_arm_budget(
            env=env,
            bench_cfg=bench_cfg,
            arm=args.arm,
            kind=kind,
            rho=rho,
            execute_best=execute_best,
            budget=b,
            sample_deltas_fn=sample_deltas_fn,
            ics=ics,
            n_ics=args.n_ics,
            seeds=seeds,
            shard_dir=shard_dir,
            n_avg_direct=args.n_avg_direct,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
        )

    merge_nominal_shards(bench_cfg, shard_dir, args.out_dir, args.baseline_grids)


if __name__ == "__main__":
    main()
