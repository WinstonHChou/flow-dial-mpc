"""Evaluate +5 kg payload robustness under prior_shift and model_error regimes.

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

from flow_dial.benchmarks import ensure_benchmark_sets, load_benchmark_set
from flow_dial.config import BUDGET_LADDER, BudgetSpec, ControlledBenchmarkConfig
from flow_dial.env import make_controlled_go2_env
from flow_dial.flow_model import build_flow_sampler, load_checkpoint
from flow_dial.metrics import cluster_mean_ci95, paired_cluster_bootstrap
from flow_dial.planner import HeadlessDIALPlanner, PlannerConfig
from scripts.eval_nominal import (
    METRICS_KEYS,
    atomic_savez,
    parse_arm_spec,
    score_with_extras,
)


def auto_batch_size_mismatch(nsample: int, n_eps: int) -> int:
    """Choose largest GPU-safe episode batch size dividing n_eps for mismatch eval.

    Author: wc2975

    Inputs:
        nsample (int): Candidate samples per iteration.
        n_eps (int): Number of mismatch ICs (25 in full eval).

    Outputs:
        int: Batch size dividing n_eps.

    Pseudo-code:
        bs <- 25 if nsample <= 127 else 5
        return largest cand <= min(bs, n_eps) dividing n_eps
    """
    bs = 25 if nsample <= 127 else 5
    for cand in range(min(bs, n_eps), 0, -1):
        if n_eps % cand == 0:
            return cand
    return 1


def parse_mismatch_arm(arm: str, rho_override: float):
    """Map mismatch arm name to (kind, rho, execute_best).

    Author: wc2975

    Inputs:
        arm (str): Arm name ("gauss", "flow_rho50", "flow_cold_rho50", "direct_flow*", ...).
        rho_override (float): Explicit rho override if >= 0.

    Outputs:
        Tuple[str, float, bool]: (kind, rho, execute_best).

    Pseudo-code:
        if arm == "gauss": return ("flow", 0.0, False)
        else: delegate to parse_arm_spec(arm, rho_override)
    """
    if arm == "gauss":
        return "flow", 0.0, False
    return parse_arm_spec(arm, rho_override)


def run_regime_arm_budget(
    planner_env,
    exec_env,
    bench_cfg: ControlledBenchmarkConfig,
    regime: str,
    arm: str,
    kind: str,
    rho: float,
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
    """Run resumable per-seed +5 kg payload evaluation for one (regime, arm, budget) cell.

    Author: wc2975

    Inputs:
        planner_env (ControlledGo2Env): Dynamics model used inside MPC rollouts
            (+5 kg for prior_shift, 0 kg for model_error).
        exec_env (ControlledGo2Env): True plant dynamics (+5 kg in both regimes).
        bench_cfg (ControlledBenchmarkConfig): Shared benchmark config.
        regime (str): "prior_shift" or "model_error".
        arm (str), kind (str), rho (float), budget (BudgetSpec): Arm & budget spec.
        sample_deltas_fn (Callable): Nominal-trained flow sampler (zero retraining).
        ics (dict), n_ics (int), seeds (tuple): Frozen mismatch ICs and seeds.
        shard_dir (str): Directory for per-seed mismatch shards.
        n_avg_direct (int), batch_size (int), overwrite (bool): Execution options.

    Outputs:
        None (writes <regime>__<arm>__<bname>__seed<k>.npz in shard_dir).

    Pseudo-code:
        skip completed seed shards unless overwrite=True
        build HeadlessDIALPlanner on planner_env and batched runner executing on exec_env
        for each pending seed: reset exec_env on IC batches, run episodes, score, save shard
    """
    bname = "B0" if kind == "direct" else budget.name
    pending_seeds = []
    for seed in seeds:
        sp = os.path.join(shard_dir, f"{regime}__{arm}__{bname}__seed{seed}.npz")
        if overwrite or not os.path.exists(sp):
            pending_seeds.append(seed)
        else:
            print(f"  [{regime} | {arm} | {bname} | seed={seed}] exists, skipping")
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
        execute_best=False,
    )
    planner = HeadlessDIALPlanner(pcfg, planner_env)
    reset_batched = jax.jit(jax.vmap(exec_env.reset_with_ic, in_axes=(0, 0, 0, 0, 0)))

    bs = auto_batch_size_mismatch(budget.nsample, n_ics) if batch_size <= 0 else batch_size
    assert n_ics % bs == 0, f"n_ics={n_ics} must be divisible by batch_size={bs}"

    if kind == "direct":
        single = planner.make_direct_flow_runner(
            n_steps=bench_cfg.n_steps,
            sample_deltas_fn=sample_deltas_fn,
            n_avg=n_avg_direct,
            exec_env=exec_env,
        )
        run_batch = jax.jit(jax.vmap(single, in_axes=(0, 0)))
    else:
        run_batch = planner.make_batched_flow_episode_runner(
            n_steps=bench_cfg.n_steps,
            sample_deltas_fn=sample_deltas_fn,
            rho=rho,
            exec_env=exec_env,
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
        sp = os.path.join(shard_dir, f"{regime}__{arm}__{bname}__seed{seed}.npz")
        atomic_savez(
            sp,
            wall_time_s=np.array(wall_s),
            seed=np.array(seed),
            n_ics=np.array(n_ics),
            rho=np.array(rho),
            **arrs,
        )
        print(
            f"  [{regime} | {arm} | {bname} | seed={seed} | bs={bs}] {n_ics} ICs in {wall_s:.1f}s "
            f"| surv={arrs['survived'].mean() * 100:5.1f}% succ={arrs['success'].mean() * 100:5.1f}% "
            f"| penRMSE={arrs['penalized_rmse'].mean():.4f} "
            f"| div={np.nanmean(arrs['elite_diversity']):.3f} fw={np.nanmean(arrs['flow_weight_share']):.2f}",
            flush=True,
        )


def merge_mismatch_shards(
    bench_cfg: ControlledBenchmarkConfig, shard_dir: str, out_dir: str
):
    """Merge all mismatch shards, compute paired CIs vs matched Gaussian, and save outputs.

    Author: wc2975

    Inputs:
        bench_cfg (ControlledBenchmarkConfig): Bootstrap and payload parameters.
        shard_dir (str): Directory containing mismatch seed shard .npz files.
        out_dir (str): Output directory for mismatch_summary.json and mismatch_grids.npz.

    Outputs:
        None (writes mismatch_summary.json and mismatch_grids.npz; prints summary table).

    Pseudo-code:
        group shards by (regime, arm, budget); stack seeds into (N_ic, N_seeds) grids
        compute 95% cluster-bootstrap CIs for every cell
        for non-Gaussian arms, run paired cluster bootstrap against same-regime/budget Gaussian
        write mismatch_summary.json and mismatch_grids.npz
    """
    budget_map = {b.name: b for b in BUDGET_LADDER}
    shard_files = sorted(glob.glob(os.path.join(shard_dir, "*__*__*__seed*.npz")))
    groups = {}
    for p in shard_files:
        base = os.path.basename(p).replace(".npz", "")
        parts = base.split("__")
        if len(parts) != 4:
            continue
        regime, arm, bname, _ = parts
        groups.setdefault((regime, arm, bname), []).append(p)

    summaries = {}
    all_grids = {}
    for (regime, arm, bname), files in sorted(groups.items()):
        loaded = [np.load(p) for p in files]
        seeds = [int(d["seed"]) for d in loaded]
        order = np.argsort(seeds)
        loaded = [loaded[i] for i in order]
        seeds = [seeds[i] for i in order]
        n_ics = int(loaded[0]["n_ics"])
        rho = float(loaded[0]["rho"])

        grid = {k: np.stack([d[k] for d in loaded], axis=1) for k in METRICS_KEYS}
        wall_total = float(sum(float(d["wall_time_s"]) for d in loaded))

        succ_m, succ_lo, succ_hi = cluster_mean_ci95(grid["success"])
        surv_m, surv_lo, surv_hi = cluster_mean_ci95(grid["survived"])
        prmse_m, prmse_lo, prmse_hi = cluster_mean_ci95(grid["penalized_rmse"])
        rrmse_m, rrmse_lo, rrmse_hi = cluster_mean_ci95(grid["raw_rmse"])
        rew_m, rew_lo, rew_hi = cluster_mean_ci95(grid["mean_reward"])

        b_step = 0 if bname == "B0" else budget_map[bname].b_step
        key = f"{regime}__{arm}__{bname}"
        summaries[key] = {
            "regime": regime,
            "arm": arm,
            "budget_name": bname,
            "b_step": b_step,
            "rho": rho,
            "n_ics": n_ics,
            "seeds": seeds,
            "total_episodes": n_ics * len(seeds),
            "wall_time_s": wall_total,
            "success_rate": {"mean": succ_m, "ci95_low": succ_lo, "ci95_high": succ_hi},
            "survival_rate": {"mean": surv_m, "ci95_low": surv_lo, "ci95_high": surv_hi},
            "penalized_rmse": {"mean": prmse_m, "ci95_low": prmse_lo, "ci95_high": prmse_hi},
            "raw_rmse": {"mean": rrmse_m, "ci95_low": rrmse_lo, "ci95_high": rrmse_hi},
            "mean_reward": {"mean": rew_m, "ci95_low": rew_lo, "ci95_high": rew_hi},
            "elite_diversity_mean": float(np.nanmean(grid["elite_diversity"])),
            "flow_weight_share_mean": float(np.nanmean(grid["flow_weight_share"])),
        }
        for k, arr in grid.items():
            all_grids[f"{key}__{k}"] = arr

    paired_vs_matched = {}
    paired_vs_b4098 = {}
    for key, r in summaries.items():
        regime, arm, bname = r["regime"], r["arm"], r["budget_name"]
        if arm == "gauss":
            continue
        cur_s = all_grids[f"{key}__success"]
        cur_r = all_grids[f"{key}__penalized_rmse"]

        match_key = f"{regime}__gauss__{bname}"
        if f"{match_key}__success" in all_grids:
            ms = all_grids[f"{match_key}__success"]
            mr = all_grids[f"{match_key}__penalized_rmse"]
            if cur_s.shape == ms.shape:
                paired_vs_matched[key] = paired_cluster_bootstrap(
                    cur_s,
                    cur_r,
                    ms,
                    mr,
                    n_resamples=bench_cfg.bootstrap_n_resamples,
                    alpha=bench_cfg.bootstrap_alpha,
                )

        full_key = f"{regime}__gauss__B4098"
        if f"{full_key}__success" in all_grids:
            fs = all_grids[f"{full_key}__success"]
            fr = all_grids[f"{full_key}__penalized_rmse"]
            if cur_s.shape == fs.shape:
                paired_vs_b4098[key] = paired_cluster_bootstrap(
                    cur_s,
                    cur_r,
                    fs,
                    fr,
                    n_resamples=bench_cfg.bootstrap_n_resamples,
                    alpha=bench_cfg.bootstrap_alpha,
                )

    payload = {
        "benchmark_config": bench_cfg.__dict__,
        "extra_mass_kg": bench_cfg.mismatch_extra_mass_kg,
        "results": summaries,
        "paired_vs_matched_gaussian": paired_vs_matched,
        "paired_vs_B4098_gaussian": paired_vs_b4098,
    }
    out_json = os.path.join(out_dir, "mismatch_summary.json")
    out_npz = os.path.join(out_dir, "mismatch_grids.npz")
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    np.savez(out_npz, **all_grids)

    print(f"\nMismatch summary (+{bench_cfg.mismatch_extra_mass_kg:.1f} kg): {out_json}")
    print(
        f"{'Regime':<12} {'Arm':<16} {'Budget':<7} {'Eps':>4} {'Succ%':>7} {'PenRMSE':>9} "
        f"{'Div':>6} {'FW':>5} | {'dSucc vs Match':>15}"
    )
    for key, r in summaries.items():
        pm = paired_vs_matched.get(key)
        m_str = f"{pm['delta_success_point'] * 100:+6.2f} pp" if pm else "baseline"
        print(
            f"{r['regime']:<12} {r['arm']:<16} {r['budget_name']:<7} {r['total_episodes']:>4d} "
            f"{r['success_rate']['mean'] * 100:>6.1f}% {r['penalized_rmse']['mean']:>9.4f} "
            f"{r['elite_diversity_mean']:>6.3f} {r['flow_weight_share_mean']:>5.2f} | {m_str:>15}"
        )


def main():
    """CLI entry point for zero-retrain +5 kg payload mismatch evaluation.

    Author: wc2975

    Inputs (CLI):
        --regime ("prior_shift" | "model_error"), --arm, --rho, --ckpt,
        --euler-steps, --n-avg-direct, --budgets, --n-ics, --seeds,
        --batch-size, --out-dir, --overwrite, --merge-only.

    Outputs:
        Updates shards in <out-dir>/shards_mismatch/ and writes merged
        mismatch_summary.json and mismatch_grids.npz.

    Pseudo-code:
        parse CLI flags; if --merge-only, merge shards and return
        instantiate exec_env (+5 kg) and planner_env (+5 kg if prior_shift else 0 kg)
        load nominal flow checkpoint unchanged if needed
        run run_regime_arm_budget() across requested budgets, then merge all shards
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--regime", type=str, choices=["prior_shift", "model_error"], default="prior_shift"
    )
    parser.add_argument("--arm", type=str, default="gauss")
    parser.add_argument("--rho", type=float, default=-1.0)
    parser.add_argument("--ckpt", type=str, default="checkpoints/flow_warm_residual.pkl")
    parser.add_argument("--euler-steps", type=int, default=4)
    parser.add_argument("--n-avg-direct", type=int, default=1)
    parser.add_argument("--budgets", type=str, default="B64,B128,B256,B512,B1024,B2048,B4098")
    parser.add_argument("--n-ics", type=int, default=25)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="data/results")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    bench_cfg = ControlledBenchmarkConfig()
    shard_dir = os.path.join(args.out_dir, "shards_mismatch")
    os.makedirs(shard_dir, exist_ok=True)
    os.makedirs(os.environ["JAX_COMPILATION_CACHE_DIR"], exist_ok=True)

    if args.merge_only:
        merge_mismatch_shards(bench_cfg, shard_dir, args.out_dir)
        return

    kind, rho, _ = parse_mismatch_arm(args.arm, args.rho)
    sample_deltas_fn = None
    if kind == "direct" or (kind == "flow" and rho > 0.0):
        ckpt = load_checkpoint(args.ckpt)
        sample_deltas_fn = build_flow_sampler(ckpt, n_euler_steps=args.euler_steps)
        print(
            f"Loaded {args.ckpt} (mode={ckpt.cfg.mode}, euler={args.euler_steps})",
            flush=True,
        )

    paths = ensure_benchmark_sets(cfg=bench_cfg)
    ics = load_benchmark_set(paths["mismatch"])
    seeds = tuple(int(s) for s in args.seeds.split(","))
    budget_map = {b.name: b for b in BUDGET_LADDER}
    selected_budgets = (
        [budget_map["B64"]]
        if kind == "direct"
        else [budget_map[name.strip()] for name in args.budgets.split(",")]
    )

    extra_kg = bench_cfg.mismatch_extra_mass_kg
    exec_env = make_controlled_go2_env(bench_cfg, extra_base_mass_kg=extra_kg)
    planner_env = (
        exec_env
        if args.regime == "prior_shift"
        else make_controlled_go2_env(bench_cfg, extra_base_mass_kg=0.0)
    )

    planner_mass = f"+{extra_kg}" if args.regime == "prior_shift" else "0.0"
    print(
        f"Mismatch eval ({args.regime}, exec=+{extra_kg} kg, planner={planner_mass} kg): arm={args.arm}",
        flush=True,
    )
    for b in selected_budgets:
        print(f"\n[{args.regime} | {args.arm} @ {'B0' if kind == 'direct' else b.name}]", flush=True)
        run_regime_arm_budget(
            planner_env=planner_env,
            exec_env=exec_env,
            bench_cfg=bench_cfg,
            regime=args.regime,
            arm=args.arm,
            kind=kind,
            rho=rho,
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

    merge_mismatch_shards(bench_cfg, shard_dir, args.out_dir)


if __name__ == "__main__":
    main()
