"""Train warm-start residual or cold-start absolute OT-CFM proposal models.

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

import argparse
import glob
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import optax

from flow_dial.flow_model import (
    FlowCheckpoint,
    FlowModelConfig,
    VelocityMLP,
    cfm_loss_fn,
    save_checkpoint,
)


def load_episode_dataset(shard_dir: str, mode: str, max_shards: int = 0):
    """Load sharded teacher trajectories and construct train/val OT-CFM pairs.

    Author: wc2975

    Inputs:
        shard_dir (str): Directory containing shard_*.npz files from collect_data.py.
        mode (str): "warm_residual" (cond=[ctx, y_ref], targ=y_dial[1:]-y_ref[1:])
            or "cold_absolute" (cond=ctx, targ=y_dial[1:]).
        max_shards (int): Optional cap on number of shards to load (0 = all).

    Outputs:
        Dict[str, Any]: X_train, Y_train, X_val, Y_val (float32 arrays) plus
            n_train_eps, n_val_eps, n_shards counts.

    Pseudo-code:
        iterate over sorted shard_*.npz files:
            extract context (E, T, 89), y_ref (E, T, 4, 12), y_dial (E, T, 4, 12), is_val
            construct conditioning and 36-D free-knot target arrays according to mode
            split episodes cleanly by is_val mask (no episode leakage across train/val)
        concatenate across shards and return dataset dictionary
    """
    shard_paths = sorted(glob.glob(os.path.join(shard_dir, "shard_*.npz")))
    if max_shards > 0:
        shard_paths = shard_paths[:max_shards]
    assert shard_paths, f"No shards found in {shard_dir}"

    tr_cond, tr_targ = [], []
    va_cond, va_targ = [], []
    n_train_eps = 0
    n_val_eps = 0

    for p in shard_paths:
        with np.load(p) as d:
            if len(d["ep_ids"]) == 0:
                continue
            ctx = d["context"]
            y_ref = d["y_ref"]
            y_dial = d["y_dial"]
            is_val = d["is_val"]

            E, T = ctx.shape[:2]
            if mode == "warm_residual":
                cond = np.concatenate([ctx, y_ref.reshape(E, T, -1)], axis=-1)
                targ = (y_dial[:, :, 1:, :] - y_ref[:, :, 1:, :]).reshape(E, T, 36)
            elif mode == "cold_absolute":
                cond = ctx
                targ = y_dial[:, :, 1:, :].reshape(E, T, 36)
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            tr_mask = ~is_val
            va_mask = is_val
            if np.any(tr_mask):
                n_train_eps += int(np.sum(tr_mask))
                tr_cond.append(cond[tr_mask].reshape(-1, cond.shape[-1]))
                tr_targ.append(targ[tr_mask].reshape(-1, 36))
            if np.any(va_mask):
                n_val_eps += int(np.sum(va_mask))
                va_cond.append(cond[va_mask].reshape(-1, cond.shape[-1]))
                va_targ.append(targ[va_mask].reshape(-1, 36))

    return {
        "X_train": np.concatenate(tr_cond, axis=0).astype(np.float32),
        "Y_train": np.concatenate(tr_targ, axis=0).astype(np.float32),
        "X_val": np.concatenate(va_cond, axis=0).astype(np.float32),
        "Y_val": np.concatenate(va_targ, axis=0).astype(np.float32),
        "n_train_eps": n_train_eps,
        "n_val_eps": n_val_eps,
        "n_shards": len(shard_paths),
    }


def main():
    """Train conditional VelocityMLP with AdamW + cosine schedule and save checkpoint.

    Author: wc2975

    Inputs (CLI):
        --mode (str): "warm_residual" or "cold_absolute".
        --shard-dir (str): Directory of teacher shards (default data/teacher/shards).
        --out-dir (str): Checkpoint output directory (default checkpoints).
        --tag (str): Optional filename suffix tag.
        --max-shards (int): Optional shard limit.
        --hidden-dim (int), --num-layers (int): VelocityMLP architecture (512, 3).
        --epochs (int), --batch-size (int), --lr (float), --weight-decay (float), --seed (int).

    Outputs:
        Writes flow_<mode>.pkl (best-val FlowCheckpoint) and
        train_summary_<mode>.json (loss history and metadata) in out_dir.

    Pseudo-code:
        load train/val dataset via load_episode_dataset()
        compute feature/target mean and std strictly on X_train, Y_train and normalize
        initialize VelocityMLP params and AdamW optimizer with warmup cosine schedule
        for epoch = 1 .. epochs:
            shuffle training transitions and run JIT-scanned mini-batch OT-CFM steps
            evaluate 4-draw validation OT-CFM loss; track best_params
        save best FlowCheckpoint (.pkl) and JSON training summary
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default="warm_residual",
        choices=["warm_residual", "cold_absolute"],
    )
    parser.add_argument("--shard-dir", type=str, default="data/teacher/shards")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.perf_counter()
    ds = load_episode_dataset(args.shard_dir, mode=args.mode, max_shards=args.max_shards)
    X_tr, Y_tr = ds["X_train"], ds["Y_train"]
    X_va, Y_va = ds["X_val"], ds["Y_val"]

    print(
        f"Training OT-CFM ({args.mode}) | train={ds['n_train_eps']} eps ({len(X_tr):,}) | "
        f"val={ds['n_val_eps']} eps ({len(X_va):,}) | dims={X_tr.shape[1]}->{Y_tr.shape[1]}",
        flush=True,
    )

    c_mean = X_tr.mean(axis=0)
    c_std = np.maximum(X_tr.std(axis=0), 1e-4)
    y_mean = Y_tr.mean(axis=0)
    y_std = np.maximum(Y_tr.std(axis=0), 1e-4)

    X_tr_n = jnp.asarray((X_tr - c_mean) / c_std, dtype=jnp.float32)
    Y_tr_n = jnp.asarray((Y_tr - y_mean) / y_std, dtype=jnp.float32)
    X_va_n = jnp.asarray((X_va - c_mean) / c_std, dtype=jnp.float32)
    Y_va_n = jnp.asarray((Y_va - y_mean) / y_std, dtype=jnp.float32)

    cfg = FlowModelConfig(
        cond_dim=int(X_tr.shape[1]),
        target_dim=int(Y_tr.shape[1]),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        time_embed_dim=64,
        mode=args.mode,
    )
    model = VelocityMLP(
        target_dim=cfg.target_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        time_embed_dim=cfg.time_embed_dim,
    )

    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    params = model.init(
        init_rng,
        jnp.zeros((1, cfg.target_dim), dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.float32),
        jnp.zeros((1, cfg.cond_dim), dtype=jnp.float32),
    )
    n_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
    print(f"Parameters: {n_params:,} ({n_params * 4 / 1e6:.2f} MB fp32)", flush=True)

    steps_per_epoch = max(1, len(X_tr) // args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * 0.1,
        peak_value=args.lr,
        warmup_steps=min(500, total_steps // 10),
        decay_steps=total_steps,
        end_value=args.lr * 0.02,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=schedule, weight_decay=args.weight_decay),
    )
    opt_state = tx.init(params)

    @jax.jit
    def train_epoch(params, opt_state, rng_ep):
        n_tr = X_tr_n.shape[0]
        rng_perm, rng_steps = jax.random.split(rng_ep)
        perm = jax.random.permutation(rng_perm, n_tr)[: steps_per_epoch * args.batch_size]
        perm = perm.reshape((steps_per_epoch, args.batch_size))
        step_rngs = jax.random.split(rng_steps, steps_per_epoch)

        def step_fn(carry, inp):
            p, os_c = carry
            idx, r_s = inp
            xb = X_tr_n[idx]
            yb = Y_tr_n[idx]
            loss, grads = jax.value_and_grad(
                lambda pp: cfm_loss_fn(model, pp, r_s, xb, yb)
            )(p)
            updates, os_next = tx.update(grads, os_c, p)
            p_next = optax.apply_updates(p, updates)
            return (p_next, os_next), loss

        (p_out, os_out), losses = jax.lax.scan(step_fn, (params, opt_state), (perm, step_rngs))
        return p_out, os_out, jnp.mean(losses)

    @jax.jit
    def eval_val(params, rng_val):
        rngs = jax.random.split(rng_val, 4)
        losses = jax.vmap(lambda r: cfm_loss_fn(model, params, r, X_va_n, Y_va_n))(rngs)
        return jnp.mean(losses)

    best_val = float("inf")
    best_params = params
    history = {"epoch": [], "train_loss": [], "val_loss": []}

    for ep in range(1, args.epochs + 1):
        rng, ep_rng = jax.random.split(rng)
        params, opt_state, tr_loss = train_epoch(params, opt_state, ep_rng)
        val_loss = eval_val(params, jax.random.PRNGKey(99999))
        tr_f = float(tr_loss)
        va_f = float(val_loss)
        history["epoch"].append(ep)
        history["train_loss"].append(tr_f)
        history["val_loss"].append(va_f)

        if va_f < best_val:
            best_val = va_f
            best_params = params

        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(
                f"  epoch {ep:3d}/{args.epochs} | train={tr_f:.4f} | val={va_f:.4f} (best={best_val:.4f})",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t0
    suffix = f"_{args.tag}" if args.tag else ""
    ckpt_path = os.path.join(args.out_dir, f"flow_{args.mode}{suffix}.pkl")

    train_metrics = {
        "mode": args.mode,
        "n_params": n_params,
        "n_train_eps": ds["n_train_eps"],
        "n_val_eps": ds["n_val_eps"],
        "n_train_transitions": int(len(X_tr)),
        "n_val_transitions": int(len(X_va)),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "best_val_loss": best_val,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "train_wall_s": train_wall_s,
        "history": history,
    }
    ckpt = FlowCheckpoint(
        cfg=cfg,
        params=best_params,
        cond_mean=c_mean,
        cond_std=c_std,
        target_mean=y_mean,
        target_std=y_std,
        train_metrics=train_metrics,
    )
    save_checkpoint(ckpt_path, ckpt)

    summary_path = os.path.join(args.out_dir, f"train_summary_{args.mode}{suffix}.json")
    with open(summary_path, "w") as f:
        json.dump(train_metrics, f, indent=2)

    print(f"Saved {ckpt_path} (best val={best_val:.4f}, {train_wall_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
