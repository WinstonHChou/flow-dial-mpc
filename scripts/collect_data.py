"""Collect full-budget (B4098) DIAL-MPC teacher trajectories for flow training.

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

from flow_dial.benchmarks import sample_initial_conditions
from flow_dial.config import ControlledBenchmarkConfig
from flow_dial.env import make_controlled_go2_env
from flow_dial.metrics import score_episode
from flow_dial.planner import HeadlessDIALPlanner, PlannerConfig

VAL_PROBE_STEPS = np.array([25, 65, 105, 145, 185], dtype=np.int32)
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


def atomic_savez(path: str, **arrays):
    """Write a NumPy .npz archive atomically via temporary file rename.

    Author: wc2975

    Inputs:
        path (str): Final destination .npz path.
        **arrays: Named NumPy arrays to serialize.

    Outputs:
        None (creates/replaces file at path).

    Pseudo-code:
        save arrays to path + ".tmp.npz"
        os.replace(tmp_path, path)
    """
    tmp_path = path + ".tmp.npz"
    np.savez(tmp_path, **arrays)
    os.replace(tmp_path, path)


def scan_existing_shards(shard_dir: str):
    """Inspect existing shard_*.npz files to resume teacher data collection.

    Author: wc2975

    Inputs:
        shard_dir (str): Directory containing previously collected shard_*.npz files.

    Outputs:
        Dict[str, int]: next_shard_idx, total_attempted, total_success,
            total_train_eps, total_val_eps.

    Pseudo-code:
        find sorted shard_*.npz files in shard_dir
        accumulate attempted, successful, train, and val episode counts
        return next shard index and aggregate counts
    """
    shard_paths = sorted(glob.glob(os.path.join(shard_dir, "shard_*.npz")))
    total_attempted = 0
    total_success = 0
    total_train_eps = 0
    total_val_eps = 0
    max_shard_idx = -1
    for p in shard_paths:
        base = os.path.basename(p)
        idx = int(base.replace("shard_", "").replace(".npz", ""))
        max_shard_idx = max(max_shard_idx, idx)
        with np.load(p) as d:
            total_attempted += int(d["n_attempted"])
            ep_ids = d["ep_ids"]
            total_success += len(ep_ids)
            is_val = d["is_val"]
            total_val_eps += int(np.sum(is_val))
            total_train_eps += int(np.sum(~is_val))
    return {
        "next_shard_idx": max_shard_idx + 1,
        "total_attempted": total_attempted,
        "total_success": total_success,
        "total_train_eps": total_train_eps,
        "total_val_eps": total_val_eps,
    }


def main():
    """Collect resumable sharded teacher episodes and validation state probes.

    Author: wc2975

    Inputs (CLI):
        --target-success (int): Number of successful episodes to collect (default 1000).
        --max-shards (int): Optional cap on new shards per invocation (0 = unlimited).
        --batch-size (int): Parallel episodes per shard (default 5).
        --nsample (int): Teacher candidates per iteration (default 2048 -> B_step=4098).
        --base-seed (int): Starting deterministic IC/planning seed (default 300000).
        --out-dir (str): Output directory for shards/, val_probes/, collection_status.json.

    Outputs:
        Writes shards/shard_XXXX.npz (199 transitions/ep), val_probes/probes_XXXX.npz
        (5 MJX snapshots per val episode), and collection_status.json.

    Pseudo-code:
        scan existing shards for resume state; return early if target reached
        build nominal Go2 env and batched collection runner with snapshot recording
        while total_success < target_success:
            sample batch_size fresh ICs (disjoint from benchmark seeds) and run teacher
            score each episode; filter to successful episodes (survived & RMSE < 0.20)
            assign val split by deterministic rule (ep_id % 10 == 9)
            save shard_XXXX.npz (excluding t=0 init step) and val probe snapshots
            update collection_status.json with throughput and ETA
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-success", type=int, default=1000)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--nsample", type=int, default=2048)
    parser.add_argument("--base-seed", type=int, default=300000)
    parser.add_argument("--out-dir", type=str, default="data/teacher")
    args = parser.parse_args()

    shard_dir = os.path.join(args.out_dir, "shards")
    probe_dir = os.path.join(args.out_dir, "val_probes")
    os.makedirs(shard_dir, exist_ok=True)
    os.makedirs(probe_dir, exist_ok=True)
    os.makedirs(os.environ["JAX_COMPILATION_CACHE_DIR"], exist_ok=True)

    bench_cfg = ControlledBenchmarkConfig()
    status = scan_existing_shards(shard_dir)
    print(
        f"Collecting teacher episodes (Nsample={args.nsample}, B_step={2 * (args.nsample + 1)}) | "
        f"shard={status['next_shard_idx']}, existing={status['total_success']}/{args.target_success}",
        flush=True,
    )

    if status["total_success"] >= args.target_success:
        print("Target episode count already reached.", flush=True)
        return

    env = make_controlled_go2_env(bench_cfg, extra_base_mass_kg=0.0)
    init_q = np.asarray(env._init_q, dtype=np.float32)
    joint_range = np.asarray(env.joint_range, dtype=np.float32)

    pcfg = PlannerConfig(
        nsample=args.nsample,
        hsample=bench_cfg.hsample,
        hnode=bench_cfg.hnode,
        ndiffuse=bench_cfg.ndiffuse,
        ndiffuse_init=bench_cfg.ndiffuse_init,
        temp_sample=bench_cfg.temp_sample,
        horizon_diffuse_factor=bench_cfg.horizon_diffuse_factor,
        traj_diffuse_factor=bench_cfg.traj_diffuse_factor,
        sigma_scale=bench_cfg.sigma_scale,
        dt=bench_cfg.dt,
        execute_best=False,
    )
    planner = HeadlessDIALPlanner(pcfg, env)
    reset_batched = jax.jit(jax.vmap(env.reset_with_ic, in_axes=(0, 0, 0, 0, 0)))
    run_collect_batch = planner.make_batched_collection_runner(
        n_steps=bench_cfg.n_steps, record_snapshots=True
    )

    shard_idx = status["next_shard_idx"]
    total_attempted = status["total_attempted"]
    total_success = status["total_success"]
    total_train_eps = status["total_train_eps"]
    total_val_eps = status["total_val_eps"]
    shards_run = 0
    bs = args.batch_size
    t_session_start = time.perf_counter()
    eps_session = 0

    while total_success < args.target_success:
        if args.max_shards > 0 and shards_run >= args.max_shards:
            break

        t0 = time.perf_counter()
        ep_id_start = shard_idx * bs
        ics = sample_initial_conditions(
            n_ics=bs,
            seed=args.base_seed + shard_idx,
            cfg=bench_cfg,
            init_q=init_q,
            joint_range=joint_range,
        )

        rngs, rrngs = [], []
        for j in range(bs):
            r = jax.random.PRNGKey(args.base_seed * 10 + ep_id_start + j)
            r, rr = jax.random.split(r)
            rngs.append(r)
            rrngs.append(rr)

        init_states = reset_batched(
            jnp.asarray(ics["qpos"]),
            jnp.asarray(ics["qvel"]),
            jnp.asarray(ics["cmd_vel"]),
            jnp.asarray(ics["cmd_ang_vel"]),
            jnp.stack(rrngs, axis=0),
        )
        logs = run_collect_batch(init_states, jnp.stack(rngs, axis=0))
        jax.block_until_ready(logs["reward"])

        context_b = np.asarray(logs["context"], dtype=np.float32)
        y_ref_b = np.asarray(logs["y_ref"], dtype=np.float32)
        y_dial_b = np.asarray(logs["y_dial"], dtype=np.float32)
        pmax_b = np.asarray(logs["plan_max_rew"], dtype=np.float32)
        vb_b = np.asarray(logs["vb"], dtype=np.float32)
        wb_b = np.asarray(logs["wb"], dtype=np.float32)
        vt_b = np.asarray(logs["vel_tar"], dtype=np.float32)
        at_b = np.asarray(logs["ang_vel_tar"], dtype=np.float32)
        dn_b = np.asarray(logs["done"], dtype=np.float32)
        rw_b = np.asarray(logs["reward"], dtype=np.float32)
        ye_b = np.asarray(logs["yaw_err"], dtype=np.float32)
        snaps_b = {k: np.asarray(logs["snapshot"][k]) for k in SNAPSHOT_KEYS}

        keep_idx = []
        ep_ids_keep = []
        is_val_keep = []
        ep_rmses_keep = []
        ep_rews_keep = []

        for j in range(bs):
            ep_id = ep_id_start + j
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
            if ep_m["success"] > 0.5:
                keep_idx.append(j)
                ep_ids_keep.append(ep_id)
                is_val_keep.append((ep_id % 10) == 9)
                ep_rmses_keep.append(ep_m["raw_rmse"])
                ep_rews_keep.append(ep_m["mean_reward"])

        # Exclude t=0 initialization step (which uses ndiffuse_init=10).
        if keep_idx:
            ctx_out = context_b[keep_idx, 1:, :]
            yref_out = y_ref_b[keep_idx, 1:, :, :]
            ydial_out = y_dial_b[keep_idx, 1:, :, :]
            pmax_out = pmax_b[keep_idx, 1:]
        else:
            T_ord = bench_cfg.n_steps - 1
            ctx_out = np.zeros((0, T_ord, context_b.shape[-1]), dtype=np.float32)
            yref_out = np.zeros((0, T_ord, 4, 12), dtype=np.float32)
            ydial_out = np.zeros((0, T_ord, 4, 12), dtype=np.float32)
            pmax_out = np.zeros((0, T_ord), dtype=np.float32)

        shard_path = os.path.join(shard_dir, f"shard_{shard_idx:04d}.npz")
        atomic_savez(
            shard_path,
            n_attempted=np.array(bs, dtype=np.int32),
            ep_ids=np.array(ep_ids_keep, dtype=np.int32),
            is_val=np.array(is_val_keep, dtype=np.bool_),
            ep_raw_rmse=np.array(ep_rmses_keep, dtype=np.float32),
            ep_mean_rew=np.array(ep_rews_keep, dtype=np.float32),
            context=ctx_out,
            y_ref=yref_out,
            y_dial=ydial_out,
            plan_max_rew=pmax_out,
        )

        val_local = [j for j, is_v in zip(keep_idx, is_val_keep) if is_v]
        if val_local:
            probe_payload = {
                "ep_ids": np.array([ep_id_start + j for j in val_local], dtype=np.int32),
                "probe_steps": VAL_PROBE_STEPS,
                "context": context_b[val_local][:, VAL_PROBE_STEPS, :],
                "y_ref": y_ref_b[val_local][:, VAL_PROBE_STEPS, :, :],
                "y_dial": y_dial_b[val_local][:, VAL_PROBE_STEPS, :, :],
                "plan_max_rew": pmax_b[val_local][:, VAL_PROBE_STEPS],
            }
            for k in SNAPSHOT_KEYS:
                probe_payload[f"snap_{k}"] = snaps_b[k][val_local][:, VAL_PROBE_STEPS]
            probe_path = os.path.join(probe_dir, f"probes_{shard_idx:04d}.npz")
            atomic_savez(probe_path, **probe_payload)

        dt_s = time.perf_counter() - t0
        total_attempted += bs
        total_success += len(keep_idx)
        n_val_new = sum(is_val_keep)
        total_val_eps += n_val_new
        total_train_eps += len(keep_idx) - n_val_new
        shards_run += 1
        eps_session += bs
        shard_idx += 1

        sec_per_ep = (
            dt_s / bs
            if shards_run == 1
            else (time.perf_counter() - t_session_start) / eps_session
        )
        succ_rate = total_success / max(total_attempted, 1)
        rem_eps = max(0, (args.target_success - total_success) / max(succ_rate, 0.5))
        eta_min = (rem_eps * sec_per_ep) / 60.0

        status_obj = {
            "nsample": args.nsample,
            "b_step": 2 * (args.nsample + 1),
            "target_success": args.target_success,
            "total_attempted": total_attempted,
            "total_success": total_success,
            "total_train_eps": total_train_eps,
            "total_val_eps": total_val_eps,
            "success_rate": succ_rate,
            "transitions_per_ep": bench_cfg.n_steps - 1,
            "total_transitions": total_success * (bench_cfg.n_steps - 1),
            "last_shard_idx": shard_idx - 1,
            "last_shard_s": dt_s,
            "sec_per_ep_avg": sec_per_ep,
            "eta_min": eta_min,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(args.out_dir, "collection_status.json"), "w") as f:
            json.dump(status_obj, f, indent=2)

        print(
            f"[shard {shard_idx - 1:04d}] +{len(keep_idx)}/{bs} ok ({dt_s:.1f}s) | "
            f"total={total_success}/{args.target_success} ({succ_rate * 100:.1f}%, "
            f"train={total_train_eps}, val={total_val_eps}) | ETA={eta_min:.1f} min",
            flush=True,
        )

    print(
        f"Collected {total_success} successful episodes "
        f"({total_success * (bench_cfg.n_steps - 1):,} transitions).",
        flush=True,
    )


if __name__ == "__main__":
    main()
