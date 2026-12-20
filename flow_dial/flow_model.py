"""Conditional OT-CFM flow model and Euler sampler in JAX/Flax.

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

from dataclasses import dataclass
import pickle
from typing import Any, Dict

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class FlowModelConfig:
    """Architecture and conditioning configuration for the OT-CFM velocity network.

    Author: wc2975

    Inputs (fields):
        cond_dim (int): 137 for warm_residual (89 ctx + 48 y_ref), 89 for cold_absolute.
        target_dim (int): 36 (3 free future spline knots x 12 joints).
        hidden_dim (int): Residual MLP width (512).
        num_layers (int): Number of MLP blocks (3).
        time_embed_dim (int): Sinusoidal flow-time embedding dimension (64).
        mode (str): Either "warm_residual" or "cold_absolute".
    """

    cond_dim: int = 137  # 89 (context) + 48 (y_ref) for warm_residual; 89 for cold_absolute
    target_dim: int = 36  # 3 free spline knots x 12 joints
    hidden_dim: int = 512
    num_layers: int = 3
    time_embed_dim: int = 64
    mode: str = "warm_residual"


class SinusoidalTimeEmbedding(nn.Module):
    """Fourier sinusoidal embedding for continuous flow time s in [0, 1].

    Author: wc2975
    """

    dim: int = 64

    @nn.compact
    def __call__(self, t: jax.Array) -> jax.Array:
        """Author: wc2975.

        Inputs:
            t (jax.Array): Batch of flow times s in [0, 1], shape (B,).

        Outputs:
            jax.Array: Sinusoidal embeddings [sin, cos], shape (B, dim).

        Pseudo-code:
            freqs <- log-spaced frequencies from 1 to 1/10000 over dim/2 channels
            args <- 2 * pi * t[:, None] * freqs[None, :]
            return concat([sin(args), cos(args)], axis=-1)
        """
        half = self.dim // 2
        freqs = jnp.exp(
            -jnp.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * (2.0 * jnp.pi)
        return jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)


class VelocityMLP(nn.Module):
    """Residual MLP predicting conditional flow velocity v(z_s, s | cond).

    Author: wc2975
    """

    target_dim: int = 36
    hidden_dim: int = 512
    num_layers: int = 3
    time_embed_dim: int = 64

    @nn.compact
    def __call__(self, z: jax.Array, s: jax.Array, cond: jax.Array) -> jax.Array:
        """Author: wc2975.

        Inputs:
            z (jax.Array): Interpolated latent knot vector z_s, shape (B, target_dim).
            s (jax.Array): Flow time scalar per sample in [0, 1], shape (B,).
            cond (jax.Array): Normalized conditioning features, shape (B, cond_dim).

        Outputs:
            jax.Array: Predicted OT-CFM velocity field v(z_s, s | cond), shape (B, target_dim).

        Pseudo-code:
            t_emb <- SiLU(Dense(SinusoidalTimeEmbedding(s)))
            h <- SiLU(LayerNorm(Dense(concat([z, cond, t_emb]))))
            repeat (num_layers - 1) times:
                h <- h + SiLU(LayerNorm(Dense(h)))
            return Dense_target(h)
        """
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
    """Serialized bundle of model config, Flax weights, normalization stats, and metrics.

    Author: wc2975
    """

    cfg: FlowModelConfig
    params: Any
    cond_mean: np.ndarray
    cond_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    train_metrics: Dict[str, Any]


def save_checkpoint(path: str, ckpt: FlowCheckpoint) -> None:
    """Serialize a FlowCheckpoint to disk as a pickle file.

    Author: wc2975

    Inputs:
        path (str): Destination .pkl file path.
        ckpt (FlowCheckpoint): Trained model weights, config, and normalization stats.

    Outputs:
        None (writes pickle file to path).

    Pseudo-code:
        move JAX params to host memory via jax.device_get
        pack config dict, params, float32 mean/std arrays, and metrics
        dump payload to path using pickle
    """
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
    """Load a FlowCheckpoint pickle file and transfer parameters to the active JAX device.

    Author: wc2975

    Inputs:
        path (str): Path to saved .pkl checkpoint.

    Outputs:
        FlowCheckpoint: Restored checkpoint with device-placed Flax params.

    Pseudo-code:
        unpickle payload from path
        reconstruct FlowModelConfig and put params onto GPU/active device
        return FlowCheckpoint
    """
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
    """Build a JIT-compatible sampler returning knot residuals of shape (n_samples, 4, 12).

    Author: wc2975

    Inputs:
        ckpt (FlowCheckpoint): Loaded flow checkpoint (warm_residual or cold_absolute).
        n_euler_steps (int): Number of explicit Euler ODE integration steps (default 4).

    Outputs:
        Callable: sample_deltas(rng, context, y_ref, n_samples) -> jax.Array of shape
            (n_samples, 4, 12) representing additive spline knot proposals relative to y_ref
            with knot 0 anchored to zero.

    Pseudo-code:
        bind Flax VelocityMLP, device params, normalization stats, and dt = 1/n_euler_steps
        define sample_free_raw(rng, cond, n_samples):
            z <- Normal(0, I) of shape (n_samples, 36)
            for i = 0 .. n_euler_steps - 1:
                z <- z + dt * v_theta(z, i * dt, normalize(cond))
            return unnormalize(z)
        define sample_deltas(rng, context, y_ref, n_samples):
            if mode == "warm_residual":
                free_deltas <- sample_free_raw(rng, concat(context, y_ref), n_samples)
            else (mode == "cold_absolute"):
                free_abs <- sample_free_raw(rng, context, n_samples)
                free_deltas <- free_abs - y_ref[1:]
            prepend zero knot-0 slice -> return shape (n_samples, 4, 12)
    """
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
    """Straight-line OT-CFM velocity regression loss.

    Author: wc2975

    Inputs:
        model (VelocityMLP): Flax velocity network module.
        params (Any): Network parameter PyTree.
        rng (jax.Array): JAX PRNGKey for sampling z0 and time s.
        cond_norm (jax.Array): Standardized conditioning batch, shape (B, cond_dim).
        target_norm (jax.Array): Standardized target batch z1, shape (B, 36).
        sigma_min (float): Minimum OT interpolation noise floor (default 1e-4).

    Outputs:
        jax.Array: Scalar MSE loss between predicted velocity and OT conditional target.

    Pseudo-code:
        sample z0 ~ Normal(0, I) and s ~ Uniform(0, 1)
        z_s <- (1 - (1 - sigma_min) * s) * z0 + s * z1
        u_target <- z1 - (1 - sigma_min) * z0
        v_pred <- model.apply(params, z_s, s, cond_norm)
        return mean((v_pred - u_target)^2)
    """
    bs = target_norm.shape[0]
    rng_z, rng_s = jax.random.split(rng)
    z0 = jax.random.normal(rng_z, target_norm.shape, dtype=jnp.float32)
    s = jax.random.uniform(rng_s, (bs,), minval=0.0, maxval=1.0, dtype=jnp.float32)
    z_s = (1.0 - (1.0 - sigma_min) * s[:, None]) * z0 + s[:, None] * target_norm
    u_target = target_norm - (1.0 - sigma_min) * z0
    v_pred = model.apply(params, z_s, s, cond_norm)
    return jnp.mean((v_pred - u_target) ** 2)
