"""Conditional OT-CFM flow model and Euler sampler in JAX/Flax."""

from dataclasses import dataclass
import pickle
from typing import Any, Dict

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class FlowModelConfig:
    cond_dim: int = 137  # 89 (context) + 48 (y_ref) for warm_residual; 89 for cold_absolute
    target_dim: int = 36  # 3 free spline knots x 12 joints
    hidden_dim: int = 512
    num_layers: int = 3
    time_embed_dim: int = 64
    mode: str = "warm_residual"


class SinusoidalTimeEmbedding(nn.Module):
    dim: int = 64

    @nn.compact
    def __call__(self, t: jax.Array) -> jax.Array:
        half = self.dim // 2
        freqs = jnp.exp(
            -jnp.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * (2.0 * jnp.pi)
        return jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)


class VelocityMLP(nn.Module):
    """Residual MLP predicting conditional flow velocity v(z_s, s | cond)."""

    target_dim: int = 36
    hidden_dim: int = 512
    num_layers: int = 3
    time_embed_dim: int = 64

    @nn.compact
    def __call__(self, z: jax.Array, s: jax.Array, cond: jax.Array) -> jax.Array:
        t_emb = SinusoidalTimeEmbedding(self.time_embed_dim)(s)
        t_emb = nn.silu(nn.Dense(self.time_embed_dim)(t_emb))

        h = jnp.concatenate([z, cond, t_emb], axis=-1)
        h = nn.Dense(self.hidden_dim)(h)
        h = nn.LayerNorm()(h)
        h = nn.silu(h)

        for _ in range(self.num_layers - 1):
            residual = h
            h = nn.Dense(self.hidden_dim)(h)
            h = nn.LayerNorm()(h)
            h = nn.silu(h)
            h = h + residual

        return nn.Dense(self.target_dim)(h)


@dataclass
class FlowCheckpoint:
    cfg: FlowModelConfig
    params: Any
    cond_mean: np.ndarray
    cond_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    train_metrics: Dict[str, Any]


def save_checkpoint(path: str, ckpt: FlowCheckpoint) -> None:
    payload = {
        "cfg": ckpt.cfg.__dict__,
        "params": jax.device_get(ckpt.params),
        "cond_mean": np.asarray(ckpt.cond_mean, dtype=np.float32),
        "cond_std": np.asarray(ckpt.cond_std, dtype=np.float32),
        "target_mean": np.asarray(ckpt.target_mean, dtype=np.float32),
        "target_std": np.asarray(ckpt.target_std, dtype=np.float32),
        "train_metrics": ckpt.train_metrics,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_checkpoint(path: str) -> FlowCheckpoint:
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return FlowCheckpoint(
        cfg=FlowModelConfig(**payload["cfg"]),
        params=jax.device_put(payload["params"]),
        cond_mean=payload["cond_mean"].astype(np.float32),
        cond_std=payload["cond_std"].astype(np.float32),
        target_mean=payload["target_mean"].astype(np.float32),
        target_std=payload["target_std"].astype(np.float32),
        train_metrics=payload.get("train_metrics", {}),
    )


def build_flow_sampler(ckpt: FlowCheckpoint, n_euler_steps: int = 4):
    """Build a JIT-compatible sampler returning knot residuals of shape (n_samples, 4, 12)."""
    model = VelocityMLP(
        target_dim=ckpt.cfg.target_dim,
        hidden_dim=ckpt.cfg.hidden_dim,
        num_layers=ckpt.cfg.num_layers,
        time_embed_dim=ckpt.cfg.time_embed_dim,
    )
    params = jax.device_put(ckpt.params)
    c_mean = jnp.asarray(ckpt.cond_mean, dtype=jnp.float32)
    c_std = jnp.asarray(ckpt.cond_std, dtype=jnp.float32)
    y_mean = jnp.asarray(ckpt.target_mean, dtype=jnp.float32)
    y_std = jnp.asarray(ckpt.target_std, dtype=jnp.float32)
    mode = ckpt.cfg.mode
    dt_euler = 1.0 / float(n_euler_steps)

    def sample_free_raw(
        rng: jax.Array,
        cond_single: jax.Array,
        n_samples: int,
    ) -> jax.Array:
        cond_norm = (cond_single - c_mean) / c_std
        cond_batch = jnp.broadcast_to(cond_norm[None, :], (n_samples, cond_norm.shape[0]))
        z = jax.random.normal(rng, (n_samples, ckpt.cfg.target_dim), dtype=jnp.float32)

        def euler_step(i, z_cur):
            s = jnp.full((n_samples,), i * dt_euler, dtype=jnp.float32)
            v = model.apply(params, z_cur, s, cond_batch)
            return z_cur + dt_euler * v

        z_final = jax.lax.fori_loop(0, n_euler_steps, euler_step, z)
        return z_final * y_std[None, :] + y_mean[None, :]

    def sample_deltas(
        rng: jax.Array,
        context: jax.Array,
        y_ref: jax.Array,
        n_samples: int,
    ) -> jax.Array:
        if mode == "warm_residual":
            cond = jnp.concatenate([context, y_ref.reshape(-1)], axis=-1)
            free_deltas = sample_free_raw(rng, cond, n_samples).reshape((n_samples, 3, 12))
        elif mode == "cold_absolute":
            cond = context
            free_abs = sample_free_raw(rng, cond, n_samples).reshape((n_samples, 3, 12))
            free_deltas = free_abs - y_ref[None, 1:, :]
        else:
            raise ValueError(f"Unknown flow mode: {mode}")

        zero_k0 = jnp.zeros((n_samples, 1, 12), dtype=jnp.float32)
        return jnp.concatenate([zero_k0, free_deltas], axis=1)

    return sample_deltas


def cfm_loss_fn(
    model: VelocityMLP,
    params: Any,
    rng: jax.Array,
    cond_norm: jax.Array,
    target_norm: jax.Array,
    sigma_min: float = 1e-4,
) -> jax.Array:
    """Straight-line OT-CFM velocity regression loss."""
    bs = target_norm.shape[0]
    rng_z, rng_s = jax.random.split(rng)
    z0 = jax.random.normal(rng_z, target_norm.shape, dtype=jnp.float32)
    s = jax.random.uniform(rng_s, (bs,), minval=0.0, maxval=1.0, dtype=jnp.float32)
    z_s = (1.0 - (1.0 - sigma_min) * s[:, None]) * z0 + s[:, None] * target_norm
    u_target = target_norm - (1.0 - sigma_min) * z0
    v_pred = model.apply(params, z_s, s, cond_norm)
    return jnp.mean((v_pred - u_target) ** 2)
