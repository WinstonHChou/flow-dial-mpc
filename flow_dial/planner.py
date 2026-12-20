"""Headless JAX DIAL-MPC and Flow-DIAL planner.

Author: Winston Chou (wc2975)
"""

from dataclasses import dataclass
import functools
from typing import Any, Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from jax_cosmo.scipy.interpolate import InterpolatedUnivariateSpline

from dial_mpc.utils.function_utils import global_to_body_velocity
from flow_dial.features import extract_base_state, extract_context, pack_state_snapshot


@dataclass(frozen=True)
class PlannerConfig:
    """Hyperparameters for HeadlessDIALPlanner (wc2975).

    `nsample` is the number of stochastic candidates per annealing iteration
    (total rollouts per iteration = nsample + 1 including the incumbent).
    """

    nsample: int = 2048
    hsample: int = 20
    hnode: int = 3
    ndiffuse: int = 2
    ndiffuse_init: int = 10
    temp_sample: float = 0.05
    horizon_diffuse_factor: float = 0.9
    traj_diffuse_factor: float = 0.5
    sigma_scale: float = 1.0
    dt: float = 0.02
    execute_best: bool = False


class HeadlessDIALPlanner:
    """Low-memory JAX DIAL-MPC planner with optional iteration-0 flow proposals (wc2975).

    Rollouts return only per-step scalar rewards rather than full MJX pipeline
    states so large candidate batches stay well within GPU memory.
    """

    def __init__(self, cfg: PlannerConfig, env: Any):
        """Precompute spline knot grids, horizon noise schedule, and vmapped rollout helpers."""
        self.cfg = cfg
        self.env = env
        self.nu = env.action_size
        self.n_knots = cfg.hnode + 1

        self.sigma_control = (
            cfg.horizon_diffuse_factor ** jnp.arange(self.n_knots)[::-1]
        ) * cfg.sigma_scale

        self.ctrl_dt = cfg.dt
        self.step_us = jnp.linspace(0.0, self.ctrl_dt * cfg.hsample, cfg.hsample + 1)
        self.step_nodes = jnp.linspace(0.0, self.ctrl_dt * cfg.hsample, self.n_knots)

        self.node2u_vmap = jax.vmap(self._node2u, in_axes=1, out_axes=1)
        self.u2node_vmap = jax.vmap(self._u2node, in_axes=1, out_axes=1)
        self.node2u_vvmap = jax.vmap(self.node2u_vmap, in_axes=0)
        self.rollout_us_vmap = jax.vmap(self._rollout_rewards_only, in_axes=(None, 0))

    def _node2u(self, nodes: jax.Array) -> jax.Array:
        """Interpolate one joint's spline knots `(n_knots,)` onto `(hsample + 1,)`."""
        spline = InterpolatedUnivariateSpline(self.step_nodes, nodes, k=2)
        return spline(self.step_us)

    def _u2node(self, us: jax.Array) -> jax.Array:
        """Project a dense single-joint trajectory `(hsample + 1,)` back onto `(n_knots,)`."""
        spline = InterpolatedUnivariateSpline(self.step_us, us, k=2)
        return spline(self.step_nodes)

    def _rollout_rewards_only(self, state: Any, us: jax.Array) -> jax.Array:
        """Scan `env.step` over horizon controls `(H+1, nu)` and return only per-step rewards."""
        def step_fn(s, u):
            s_next = self.env.step(s, u)
            return s_next, s_next.reward

        _, rews = jax.lax.scan(step_fn, state, us)
        return rews

    @functools.partial(jax.jit, static_argnums=(0,))
    def shift(self, Y: jax.Array) -> jax.Array:
        """Shift spline knots `(n_knots, nu)` forward by one control step (zero-padded at the tail)."""
        u = self.node2u_vmap(Y)
        u = jnp.roll(u, -1, axis=0)
        u = u.at[-1].set(jnp.zeros(self.nu))
        return self.u2node_vmap(u)

    def _reverse_once_core(
        self,
        state: Any,
        rng: jax.Array,
        Ybar_i: jax.Array,
        noise_scale: jax.Array,
        flow_deltas: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Single DIAL annealing step with optional 1-for-1 flow proposal replacement (wc2975).

        Args:
            state: Current planning MJX state.
            rng: JAX PRNGKey.
            Ybar_i: Incumbent spline knots, shape (n_knots, nu).
            noise_scale: Per-knot Gaussian stds, shape (n_knots,).
            flow_deltas: Optional flow knot deltas of shape (n_flow, n_knots, nu).

        Returns:
            (rng_next, Ybar_next, best_Y, rews) where `rews` has shape (nsample + 1,).

        Steps:
            1. Replace `n_flow` of the `nsample` Gaussian draws with `Ybar_i + flow_deltas`.
            2. Pin knot 0 to `Ybar_i[0]`, append the incumbent, clip to [-1, 1].
            3. Interpolate to dense controls, roll out all (nsample + 1) candidates in MJX,
               and form the softmax-weighted knot average around the incumbent reward.
        """
        rng, eps_rng = jax.random.split(rng)
        n_flow = 0 if flow_deltas is None else flow_deltas.shape[0]
        n_gauss = self.cfg.nsample - n_flow

        if n_gauss > 0:
            eps_Y = jax.random.normal(eps_rng, (n_gauss, self.n_knots, self.nu))
            gauss_Y0s = eps_Y * noise_scale[None, :, None] + Ybar_i[None, :, :]
        else:
            gauss_Y0s = jnp.zeros((0, self.n_knots, self.nu), dtype=Ybar_i.dtype)

        if flow_deltas is not None and n_flow > 0:
            flow_Y0s = flow_deltas + Ybar_i[None, :, :]
            cand_Y0s = jnp.concatenate([flow_Y0s, gauss_Y0s], axis=0)
        else:
            cand_Y0s = gauss_Y0s

        # Keep first knot fixed and append incumbent (total nsample + 1 evaluations).
        cand_Y0s = cand_Y0s.at[:, 0, :].set(Ybar_i[0, :])
        Y0s = jnp.concatenate([cand_Y0s, Ybar_i[None, :, :]], axis=0)
        Y0s = jnp.clip(Y0s, -1.0, 1.0)

        us = self.node2u_vvmap(Y0s)
        rewss = self.rollout_us_vmap(state, us)
        rews = rewss.mean(axis=-1)
        rew_incumbent = rews[-1]

        rew_std = jnp.maximum(rews.std(), 1e-8)
        logp0 = (rews - rew_incumbent) / rew_std / self.cfg.temp_sample
        weights = jax.nn.softmax(logp0)

        Ybar_next = jnp.einsum("n,nij->ij", weights, Y0s)
        best_Y = Y0s[jnp.argmax(rews)]
        return rng, Ybar_next, best_Y, rews

    def make_diffuse_factors(self, n_diffuse: int) -> jax.Array:
        """Build the `(n_diffuse, n_knots)` annealing schedule `beta_2^i * sigma_control`."""
        return (
            self.sigma_control[None, :]
            * (self.cfg.traj_diffuse_factor ** jnp.arange(n_diffuse))[:, None]
        )

    @functools.partial(jax.jit, static_argnums=(0, 4))
    def plan_gaussian(
        self,
        state: Any,
        rng: jax.Array,
        Y_ref: jax.Array,
        n_diffuse: int,
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Run `n_diffuse` Gaussian DIAL-MPC iterations from `Y_ref` -> `(rng, Y_out, Y_exec, mean_rew)`."""
        factors = self.make_diffuse_factors(n_diffuse)

        def scan_body(carry, factor):
            rng_c, Y_c = carry
            rng_c, Y_next, best_Y, rews = self._reverse_once_core(
                state, rng_c, Y_c, factor, flow_deltas=None
            )
            return (rng_c, Y_next), (best_Y, rews.mean(), rews.max())

        (rng_out, Y_out), (best_Ys, mean_rews, _) = jax.lax.scan(
            scan_body, (rng, Y_ref), factors
        )
        Y_exec = best_Ys[-1] if self.cfg.execute_best else Y_out
        return rng_out, Y_out, Y_exec, mean_rews[-1]

    def make_episode_runner(
        self,
        n_steps: int,
        exec_env: Optional[Any] = None,
        record_qpos: bool = False,
    ) -> Callable:
        """Build a JIT-compiled closed-loop Gaussian DIAL-MPC episode runner (wc2975).

        Args:
            n_steps: Episode length T in control steps.
            exec_env: Optional separate plant env for dynamics-mismatch evaluation.

        Returns:
            `run_episode(init_state, rng)` -> dict of stacked per-step trajectory logs.

        At each step `t`: apply `Y_exec[0]` to the plant, shift the previous plan to
        `Y_ref`, run `ndiffuse_init` iterations at `t=0` (or `ndiffuse` thereafter),
        and log body velocities, commands, reward, done, and planning stats.
        """
        step_env = self.env.step if exec_env is None else exec_env.step
        init_factors = self.make_diffuse_factors(self.cfg.ndiffuse_init)
        step_factors = self.make_diffuse_factors(self.cfg.ndiffuse)
        torso_idx = self.env._torso_idx - 1

        @jax.jit
        def run_episode(init_state: Any, rng: jax.Array) -> Dict[str, jax.Array]:
            Y0 = jnp.zeros((self.n_knots, self.nu), dtype=jnp.float32)

            def diffuse(state, rng_in, Y_ref, factors):
                def scan_body(carry, factor):
                    r_c, y_c = carry
                    r_c, y_next, best_y, rews = self._reverse_once_core(
                        state, r_c, y_c, factor, flow_deltas=None
                    )
                    return (r_c, y_next), (best_y, rews.mean(), rews.max())

                (r_out, y_out), (best_ys, mean_rews, max_rews) = jax.lax.scan(
                    scan_body, (rng_in, Y_ref), factors
                )
                y_exec = best_ys[-1] if self.cfg.execute_best else y_out
                return r_out, y_out, y_exec, mean_rews[-1], max_rews[-1]

            def env_step_scan(carry, t):
                state, rng_c, Y_plan, Y_exec = carry
                action = Y_exec[0]
                state_next = step_env(state, action)

                x = state_next.pipeline_state.x
                xd = state_next.pipeline_state.xd
                vb = global_to_body_velocity(xd.vel[torso_idx], x.rot[torso_idx])
                wb = global_to_body_velocity(xd.ang[torso_idx], x.rot[torso_idx])
                vel_tar = state_next.info["vel_tar"]
                ang_vel_tar = state_next.info["ang_vel_tar"]
                torso_z = x.pos[torso_idx, 2]

                Y_ref = self.shift(Y_plan)

                rng_c, Y_next, Y_exec_next, plan_mean_rew, plan_max_rew = jax.lax.cond(
                    t == 0,
                    lambda args: diffuse(args[0], args[1], args[2], init_factors),
                    lambda args: diffuse(args[0], args[1], args[2], step_factors),
                    (state_next, rng_c, Y_ref),
                )

                step_log = {
                    "reward": state_next.reward,
                    "done": state_next.done,
                    "vb": vb,
                    "wb": wb,
                    "vel_tar": vel_tar,
                    "ang_vel_tar": ang_vel_tar,
                    "yaw_err": state_next.info.get(
                        "yaw_err", jnp.array(0.0, dtype=jnp.float32)
                    ),
                    "torso_z": torso_z,
                    "plan_mean_rew": plan_mean_rew,
                    "plan_max_rew": plan_max_rew,
                }
                if record_qpos:
                    step_log["qpos"] = state_next.pipeline_state.q
                    step_log["qvel"] = state_next.pipeline_state.qd
                return (state_next, rng_c, Y_next, Y_exec_next), step_log

            _, logs = jax.lax.scan(
                env_step_scan,
                (init_state, rng, Y0, Y0),
                jnp.arange(n_steps, dtype=jnp.int32),
            )
            return logs

        return run_episode

    def make_batched_episode_runner(
        self,
        n_steps: int,
        exec_env: Optional[Any] = None,
    ) -> Callable:
        """Vmap and JIT `make_episode_runner` across batches of `(init_state, rng)`."""
        single_runner = self.make_episode_runner(n_steps=n_steps, exec_env=exec_env)
        return jax.jit(jax.vmap(single_runner, in_axes=(0, 0)))

    def make_collection_runner(
        self, n_steps: int, record_snapshots: bool = False
    ) -> Callable:
        """Build a JIT runner that logs `(context, y_ref, y_dial)` teacher tuples per step (wc2975).

        Args:
            n_steps: Episode length T.
            record_snapshots: If True, also pack MJX state snapshots for offline probe evaluation.

        Returns:
            `run_collect(init_state, rng)` -> dict of stacked features, knot plans,
            metrics, and optional state snapshots.
        """
        step_env = self.env.step
        init_factors = self.make_diffuse_factors(self.cfg.ndiffuse_init)
        step_factors = self.make_diffuse_factors(self.cfg.ndiffuse)
        torso_idx = self.env._torso_idx - 1
        dt = self.cfg.dt

        @jax.jit
        def run_collect(init_state: Any, rng: jax.Array) -> Dict[str, Any]:
            Y0 = jnp.zeros((self.n_knots, self.nu), dtype=jnp.float32)
            init_base = extract_base_state(init_state, torso_idx)

            def diffuse(state, rng_in, Y_ref, factors):
                def scan_body(carry, factor):
                    r_c, y_c = carry
                    r_c, y_next, _, rews = self._reverse_once_core(
                        state, r_c, y_c, factor, flow_deltas=None
                    )
                    return (r_c, y_next), rews.max()

                (r_out, y_out), max_rews = jax.lax.scan(
                    scan_body, (rng_in, Y_ref), factors
                )
                return r_out, y_out, max_rews[-1]

            def env_step_scan(carry, t):
                state, prev_base, rng_c, Y_plan = carry
                action = Y_plan[0]
                state_next = step_env(state, action)

                context = extract_context(
                    state_next, prev_base, action, torso_idx=torso_idx, dt=dt
                )
                curr_base = extract_base_state(state_next, torso_idx)
                Y_ref = self.shift(Y_plan)

                rng_c, Y_next, plan_max_rew = jax.lax.cond(
                    t == 0,
                    lambda args: diffuse(args[0], args[1], args[2], init_factors),
                    lambda args: diffuse(args[0], args[1], args[2], step_factors),
                    (state_next, rng_c, Y_ref),
                )

                x = state_next.pipeline_state.x
                xd = state_next.pipeline_state.xd
                vb = global_to_body_velocity(xd.vel[torso_idx], x.rot[torso_idx])
                wb = global_to_body_velocity(xd.ang[torso_idx], x.rot[torso_idx])

                out = {
                    "context": context.astype(jnp.float32),
                    "y_ref": Y_ref.astype(jnp.float32),
                    "y_dial": Y_next.astype(jnp.float32),
                    "plan_max_rew": plan_max_rew.astype(jnp.float32),
                    "reward": state_next.reward.astype(jnp.float32),
                    "done": state_next.done.astype(jnp.float32),
                    "vb": vb.astype(jnp.float32),
                    "wb": wb.astype(jnp.float32),
                    "vel_tar": state_next.info["vel_tar"].astype(jnp.float32),
                    "ang_vel_tar": state_next.info["ang_vel_tar"].astype(jnp.float32),
                    "yaw_err": state_next.info["yaw_err"].astype(jnp.float32),
                }
                if record_snapshots:
                    out["snapshot"] = pack_state_snapshot(state_next)
                return (state_next, curr_base, rng_c, Y_next), out

            _, logs = jax.lax.scan(
                env_step_scan,
                (init_state, init_base, rng, Y0),
                jnp.arange(n_steps, dtype=jnp.int32),
            )
            return logs

        return run_collect

    def make_batched_collection_runner(
        self, n_steps: int, record_snapshots: bool = False
    ) -> Callable:
        """Vmap and JIT `make_collection_runner` over parallel teacher episodes."""
        single = self.make_collection_runner(
            n_steps=n_steps, record_snapshots=record_snapshots
        )
        return jax.jit(jax.vmap(single, in_axes=(0, 0)))

    def _reverse_once_with_metrics(
        self,
        state: Any,
        rng: jax.Array,
        Ybar_i: jax.Array,
        noise_scale: jax.Array,
        flow_deltas: Optional[jax.Array] = None,
        diversity_topk: int = 16,
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Same as `_reverse_once_core`, plus top-K elite knot diversity and flow weight share (wc2975).

        Returns `(rng, Ybar_next, best_Y, rews, elite_div, flow_weight_sum)`, where
        `elite_div` is the mean pairwise L2 distance among the top-K candidates on the
        3 free knots and `flow_weight_sum` is the total softmax weight placed on flow draws.
        """
        rng, eps_rng = jax.random.split(rng)
        n_flow = 0 if flow_deltas is None else flow_deltas.shape[0]
        n_gauss = self.cfg.nsample - n_flow

        if n_gauss > 0:
            eps_Y = jax.random.normal(eps_rng, (n_gauss, self.n_knots, self.nu))
            gauss_Y0s = eps_Y * noise_scale[None, :, None] + Ybar_i[None, :, :]
        else:
            gauss_Y0s = jnp.zeros((0, self.n_knots, self.nu), dtype=Ybar_i.dtype)

        if flow_deltas is not None and n_flow > 0:
            flow_Y0s = flow_deltas + Ybar_i[None, :, :]
            cand_Y0s = jnp.concatenate([flow_Y0s, gauss_Y0s], axis=0)
        else:
            cand_Y0s = gauss_Y0s

        cand_Y0s = cand_Y0s.at[:, 0, :].set(Ybar_i[0, :])
        Y0s = jnp.concatenate([cand_Y0s, Ybar_i[None, :, :]], axis=0)
        Y0s = jnp.clip(Y0s, -1.0, 1.0)

        us = self.node2u_vvmap(Y0s)
        rewss = self.rollout_us_vmap(state, us)
        rews = rewss.mean(axis=-1)
        rew_incumbent = rews[-1]

        rew_std = jnp.maximum(rews.std(), 1e-8)
        logp0 = (rews - rew_incumbent) / rew_std / self.cfg.temp_sample
        weights = jax.nn.softmax(logp0)

        Ybar_next = jnp.einsum("n,nij->ij", weights, Y0s)
        best_Y = Y0s[jnp.argmax(rews)]

        k = min(diversity_topk, Y0s.shape[0])
        _, top_idx = jax.lax.top_k(rews, k)
        top_flat = Y0s[top_idx, 1:, :].reshape((k, -1))
        diffs = top_flat[:, None, :] - top_flat[None, :, :]
        dists = jnp.sqrt(jnp.sum(diffs**2, axis=-1) + 1e-12)
        mask = 1.0 - jnp.eye(k, dtype=jnp.float32)
        elite_div = jnp.sum(dists * mask) / jnp.maximum(jnp.sum(mask), 1.0)

        flow_weight_sum = (
            jnp.sum(weights[:n_flow])
            if (flow_deltas is not None and n_flow > 0)
            else jnp.array(0.0, dtype=jnp.float32)
        )
        return rng, Ybar_next, best_Y, rews, elite_div, flow_weight_sum

    def make_flow_episode_runner(
        self,
        n_steps: int,
        sample_deltas_fn: Callable,
        rho: float = 0.5,
        exec_env: Optional[Any] = None,
        record_qpos: bool = False,
    ) -> Callable:
        """Build a Flow-DIAL episode runner replacing fraction `rho` of iter-0 draws (wc2975).

        Args:
            n_steps: Episode length T.
            sample_deltas_fn: Flow sampler `(rng, ctx, Y_ref, n_flow) -> (n_flow, 4, 12)`.
            rho: Fraction of iteration-0 proposals drawn from the flow model in [0, 1].
            exec_env: Optional separate plant env for model-error evaluation.

        Returns:
            `run_episode(init_state, rng)` -> dict of trajectory logs including
            `elite_diversity` and `flow_weight_share`.

        Steps per control step:
            At t=0, run standard `ndiffuse_init` Gaussian warm-up. For t >= 1, sample
            `n_flow = round(rho * nsample)` flow deltas for iteration 0 (keeping total
            rollouts fixed at `nsample + 1`), then run the remaining `ndiffuse - 1`
            annealing iterations with standard Gaussian perturbations.
        """
        step_env = self.env.step if exec_env is None else exec_env.step
        init_factors = self.make_diffuse_factors(self.cfg.ndiffuse_init)
        step_factors = self.make_diffuse_factors(self.cfg.ndiffuse)
        torso_idx = self.env._torso_idx - 1
        dt = self.cfg.dt
        n_flow = max(0, min(self.cfg.nsample, int(round(rho * self.cfg.nsample))))

        @jax.jit
        def run_episode(init_state: Any, rng: jax.Array) -> Dict[str, jax.Array]:
            Y0 = jnp.zeros((self.n_knots, self.nu), dtype=jnp.float32)
            init_base = extract_base_state(init_state, torso_idx)

            def diffuse_init(args):
                state, rng_in, Y_ref, _ctx = args

                def scan_body(carry, factor):
                    r_c, y_c = carry
                    r_c, y_next, best_y, rews, div, fw = self._reverse_once_with_metrics(
                        state, r_c, y_c, factor, flow_deltas=None
                    )
                    return (r_c, y_next), (best_y, rews.mean(), rews.max(), div, fw)

                (r_out, y_out), (best_ys, m_rews, x_rews, divs, fws) = jax.lax.scan(
                    scan_body, (rng_in, Y_ref), init_factors
                )
                y_exec = best_ys[-1] if self.cfg.execute_best else y_out
                return r_out, y_out, y_exec, m_rews[-1], x_rews[-1], divs[0], fws[0]

            def diffuse_flow_step(args):
                state, rng_in, Y_ref, ctx = args
                if n_flow > 0:
                    rng_in, flow_rng = jax.random.split(rng_in)
                    flow_deltas = sample_deltas_fn(flow_rng, ctx, Y_ref, n_flow)
                else:
                    flow_deltas = None

                rng_in, y_cur, best_y0, rews0, div0, fw0 = self._reverse_once_with_metrics(
                    state, rng_in, Y_ref, step_factors[0], flow_deltas=flow_deltas
                )

                if self.cfg.ndiffuse > 1:
                    def scan_rest(carry, factor):
                        r_c, y_c = carry
                        r_c, y_next, best_y, rews, _, _ = self._reverse_once_with_metrics(
                            state, r_c, y_c, factor, flow_deltas=None
                        )
                        return (r_c, y_next), (best_y, rews.mean(), rews.max())

                    (rng_in, y_out), (best_ys, m_rews, x_rews) = jax.lax.scan(
                        scan_rest, (rng_in, y_cur), step_factors[1:]
                    )
                    y_exec = best_ys[-1] if self.cfg.execute_best else y_out
                    return rng_in, y_out, y_exec, m_rews[-1], x_rews[-1], div0, fw0

                y_exec = best_y0 if self.cfg.execute_best else y_cur
                return rng_in, y_cur, y_exec, rews0.mean(), rews0.max(), div0, fw0

            def env_step_scan(carry, t):
                state, prev_base, rng_c, Y_plan, Y_exec = carry
                action = Y_exec[0]
                state_next = step_env(state, action)

                ctx = extract_context(
                    state_next, prev_base, action, torso_idx=torso_idx, dt=dt
                )
                curr_base = extract_base_state(state_next, torso_idx)
                Y_ref = self.shift(Y_plan)

                rng_c, Y_next, Y_exec_next, m_rew, x_rew, div0, fw0 = jax.lax.cond(
                    t == 0,
                    diffuse_init,
                    diffuse_flow_step,
                    (state_next, rng_c, Y_ref, ctx),
                )

                x = state_next.pipeline_state.x
                xd = state_next.pipeline_state.xd
                vb = global_to_body_velocity(xd.vel[torso_idx], x.rot[torso_idx])
                wb = global_to_body_velocity(xd.ang[torso_idx], x.rot[torso_idx])

                step_log = {
                    "reward": state_next.reward,
                    "done": state_next.done,
                    "vb": vb,
                    "wb": wb,
                    "vel_tar": state_next.info["vel_tar"],
                    "ang_vel_tar": state_next.info["ang_vel_tar"],
                    "yaw_err": state_next.info.get(
                        "yaw_err", jnp.array(0.0, dtype=jnp.float32)
                    ),
                    "torso_z": x.pos[torso_idx, 2],
                    "plan_mean_rew": m_rew,
                    "plan_max_rew": x_rew,
                    "elite_diversity": div0,
                    "flow_weight_share": fw0,
                }
                if record_qpos:
                    step_log["qpos"] = state_next.pipeline_state.q
                    step_log["qvel"] = state_next.pipeline_state.qd
                return (state_next, curr_base, rng_c, Y_next, Y_exec_next), step_log

            _, logs = jax.lax.scan(
                env_step_scan,
                (init_state, init_base, rng, Y0, Y0),
                jnp.arange(n_steps, dtype=jnp.int32),
            )
            return logs

        return run_episode

    def make_batched_flow_episode_runner(
        self,
        n_steps: int,
        sample_deltas_fn: Callable,
        rho: float = 0.5,
        exec_env: Optional[Any] = None,
    ) -> Callable:
        """Vmap and JIT `make_flow_episode_runner` across batches of episodes."""
        single = self.make_flow_episode_runner(
            n_steps=n_steps,
            sample_deltas_fn=sample_deltas_fn,
            rho=rho,
            exec_env=exec_env,
        )
        return jax.jit(jax.vmap(single, in_axes=(0, 0)))

    def make_direct_flow_runner(
        self,
        n_steps: int,
        sample_deltas_fn: Callable,
        n_avg: int = 1,
        exec_env: Optional[Any] = None,
        record_qpos: bool = False,
    ) -> Callable:
        """Execute flow proposals directly without online rollouts (`B_step = 0`) (wc2975).

        Uses `ndiffuse_init` Gaussian warm-up at t=0, then for t >= 1 averages `n_avg`
        flow draws and applies `clip(Y_ref + mean_delta, -1, 1)` directly.
        """
        step_env = self.env.step if exec_env is None else exec_env.step
        init_factors = self.make_diffuse_factors(self.cfg.ndiffuse_init)
        torso_idx = self.env._torso_idx - 1
        dt = self.cfg.dt

        @jax.jit
        def run_episode(init_state: Any, rng: jax.Array) -> Dict[str, jax.Array]:
            Y0 = jnp.zeros((self.n_knots, self.nu), dtype=jnp.float32)
            init_base = extract_base_state(init_state, torso_idx)

            def diffuse_init(args):
                state, rng_in, Y_ref, _ctx = args

                def scan_body(carry, factor):
                    r_c, y_c = carry
                    r_c, y_next, _, _ = self._reverse_once_core(
                        state, r_c, y_c, factor, flow_deltas=None
                    )
                    return (r_c, y_next), None

                (r_out, y_out), _ = jax.lax.scan(scan_body, (rng_in, Y_ref), init_factors)
                return r_out, y_out

            def direct_flow_step(args):
                _state, rng_in, Y_ref, ctx = args
                rng_in, flow_rng = jax.random.split(rng_in)
                deltas = sample_deltas_fn(flow_rng, ctx, Y_ref, n_avg)
                mean_delta = jnp.mean(deltas, axis=0)
                y_out = jnp.clip(Y_ref + mean_delta, -1.0, 1.0)
                return rng_in, y_out

            def env_step_scan(carry, t):
                state, prev_base, rng_c, Y_plan = carry
                action = Y_plan[0]
                state_next = step_env(state, action)
                ctx = extract_context(
                    state_next, prev_base, action, torso_idx=torso_idx, dt=dt
                )
                curr_base = extract_base_state(state_next, torso_idx)
                Y_ref = self.shift(Y_plan)

                rng_c, Y_next = jax.lax.cond(
                    t == 0,
                    diffuse_init,
                    direct_flow_step,
                    (state_next, rng_c, Y_ref, ctx),
                )

                x = state_next.pipeline_state.x
                xd = state_next.pipeline_state.xd
                vb = global_to_body_velocity(xd.vel[torso_idx], x.rot[torso_idx])
                wb = global_to_body_velocity(xd.ang[torso_idx], x.rot[torso_idx])
                step_log = {
                    "reward": state_next.reward,
                    "done": state_next.done,
                    "vb": vb,
                    "wb": wb,
                    "vel_tar": state_next.info["vel_tar"],
                    "ang_vel_tar": state_next.info["ang_vel_tar"],
                    "yaw_err": state_next.info.get(
                        "yaw_err", jnp.array(0.0, dtype=jnp.float32)
                    ),
                    "torso_z": x.pos[torso_idx, 2],
                }
                if record_qpos:
                    step_log["qpos"] = state_next.pipeline_state.q
                    step_log["qvel"] = state_next.pipeline_state.qd
                return (state_next, curr_base, rng_c, Y_next), step_log

            _, logs = jax.lax.scan(
                env_step_scan,
                (init_state, init_base, rng, Y0),
                jnp.arange(n_steps, dtype=jnp.int32),
            )
            return logs

        return run_episode
