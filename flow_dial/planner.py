"""Headless JAX DIAL-MPC and Flow-DIAL planner.

Author: Winston Wei-Han Chou (UNI: wc2975)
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
    """Hyperparameters for HeadlessDIALPlanner.

    Author: wc2975

    Inputs (fields):
        nsample (int): Stochastic candidates per iteration (total evals = nsample + 1).
        hsample (int): Horizon length H in control steps.
        hnode (int): Number of spline intervals (n_knots = hnode + 1).
        ndiffuse (int): Annealing iterations L per ordinary control step.
        ndiffuse_init (int): Annealing iterations L_init at t=0.
        temp_sample (float): Softmax temperature lambda for MPPI/DIAL weighting.
        horizon_diffuse_factor (float): Beta_1 horizon noise decay across knots.
        traj_diffuse_factor (float): Beta_2 iteration noise decay across L steps.
        sigma_scale (float): Global Gaussian proposal noise scale.
        dt (float): Control timestep in seconds.
        execute_best (bool): If True, execute argmax candidate instead of weighted mean.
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
    """Low-memory JAX DIAL-MPC planner with optional iteration-0 flow proposals.

    Author: wc2975

    Returns only per-step rewards from candidate rollouts rather than full MJX
    pipeline states to keep device memory bounded across large batch evaluations.
    """

    def __init__(self, cfg: PlannerConfig, env: Any):
        """Author: wc2975.

        Inputs:
            cfg (PlannerConfig): Planner and annealing hyperparameters.
            env (Any): MJX/Brax Go2 environment used as the planning dynamics model.

        Outputs:
            None (precomputes spline knot grids, horizon noise schedule, and vmaps).

        Pseudo-code:
            store cfg, env, action_dim nu, n_knots = hnode + 1
            compute sigma_control[k] = sigma_scale * horizon_diffuse_factor^(n_knots-1-k)
            build uniform time grids step_us (H+1) and step_nodes (n_knots)
            construct vmapped spline interpolation and reward-only rollout callables
        """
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
        """Interpolate a single joint's spline knots onto the dense horizon grid.

        Author: wc2975

        Inputs:
            nodes (jax.Array): Knot values for one joint, shape (n_knots,).

        Outputs:
            jax.Array: Dense control sequence, shape (hsample + 1,).

        Pseudo-code:
            fit quadratic spline through (step_nodes, nodes)
            evaluate spline at step_us
        """
        spline = InterpolatedUnivariateSpline(self.step_nodes, nodes, k=2)
        return spline(self.step_us)

    def _u2node(self, us: jax.Array) -> jax.Array:
        """Project a dense single-joint control sequence back onto spline knots.

        Author: wc2975

        Inputs:
            us (jax.Array): Dense control sequence, shape (hsample + 1,).

        Outputs:
            jax.Array: Knot values, shape (n_knots,).

        Pseudo-code:
            fit quadratic spline through (step_us, us)
            evaluate spline at step_nodes
        """
        spline = InterpolatedUnivariateSpline(self.step_us, us, k=2)
        return spline(self.step_nodes)

    def _rollout_rewards_only(self, state: Any, us: jax.Array) -> jax.Array:
        """Roll out one action trajectory through MJX and return only per-step rewards.

        Author: wc2975

        Inputs:
            state (State): Starting MJX environment state.
            us (jax.Array): Control sequence over horizon, shape (hsample + 1, nu).

        Outputs:
            jax.Array: Per-step scalar rewards, shape (hsample + 1,).

        Pseudo-code:
            scan env.step(s, u) across us, emitting only s_next.reward
            return reward array
        """
        def step_fn(s, u):
            s_next = self.env.step(s, u)
            return s_next, s_next.reward

        _, rews = jax.lax.scan(step_fn, state, us)
        return rews

    @functools.partial(jax.jit, static_argnums=(0,))
    def shift(self, Y: jax.Array) -> jax.Array:
        """Warm-start shift of spline knots forward by one control timestep.

        Author: wc2975

        Inputs:
            Y (jax.Array): Current spline knot matrix, shape (n_knots, nu).

        Outputs:
            jax.Array: Shifted warm-start knot matrix Y_ref, shape (n_knots, nu).

        Pseudo-code:
            u <- node2u(Y)              # expand knots to (H+1, nu)
            u <- roll(u, -1, axis=0)    # advance by one step
            u[-1] <- 0                  # zero-pad terminal control
            return u2node(u)            # refit knots
        """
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
        """Run one annealing iteration with optional 1-for-1 flow candidate injection.

        Author: wc2975

        Inputs:
            state (State): Current planning MJX state.
            rng (jax.Array): JAX PRNGKey.
            Ybar_i (jax.Array): Incumbent spline knots, shape (n_knots, nu).
            noise_scale (jax.Array): Per-knot Gaussian stds, shape (n_knots,).
            flow_deltas (Optional[jax.Array]): Optional flow knot deltas, shape (n_flow, n_knots, nu).

        Outputs:
            Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                (rng_next, Ybar_next, best_Y, rews) where rews has shape (nsample + 1,).

        Pseudo-code:
            n_flow <- len(flow_deltas) if provided else 0; n_gauss <- nsample - n_flow
            sample n_gauss Gaussian perturbations around Ybar_i scaled by noise_scale
            concatenate flow proposals (Ybar_i + flow_deltas) with Gaussian proposals
            anchor knot 0 to Ybar_i[0], append incumbent Ybar_i, clip to [-1, 1]
            expand all (nsample+1) candidates via node2u and roll out in MJX
            normalize mean rewards relative to incumbent and compute softmax(logp0 / temp)
            return weighted mean Ybar_next, argmax best_Y, and candidate rewards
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
        """Compute the (n_diffuse, n_knots) noise-schedule matrix for DIAL annealing.

        Author: wc2975

        Inputs:
            n_diffuse (int): Number of diffusion iterations L.

        Outputs:
            jax.Array: Shape (n_diffuse, n_knots), sigma_control * traj_diffuse_factor^i.

        Pseudo-code:
            return outer_product(traj_diffuse_factor^[0..L-1], sigma_control)
        """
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
        """Run n_diffuse pure Gaussian DIAL-MPC iterations from warm-start Y_ref.

        Author: wc2975

        Inputs:
            state (State): Current MJX state.
            rng (jax.Array): JAX PRNGKey.
            Y_ref (jax.Array): Shifted warm-start spline knots, shape (n_knots, nu).
            n_diffuse (int): Static number of diffusion iterations L.

        Outputs:
            Tuple: (rng_out, Y_out, Y_exec, final_mean_reward).

        Pseudo-code:
            factors <- make_diffuse_factors(n_diffuse)
            scan _reverse_once_core(flow_deltas=None) over factors starting at Y_ref
            select Y_exec = best_Y if execute_best else Y_out
            return (rng_out, Y_out, Y_exec, mean_rews[-1])
        """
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
    ) -> Callable:
        """Build a JIT-compiled closed-loop Gaussian DIAL-MPC episode runner.

        Author: wc2975

        Inputs:
            n_steps (int): Episode length T in control steps.
            exec_env (Optional[Any]): Optional separate execution plant (for mismatch tests).

        Outputs:
            Callable: run_episode(init_state, rng) -> Dict[str, jax.Array] of logged
                trajectories (reward, done, vb, wb, vel_tar, ang_vel_tar, yaw_err, etc.).

        Pseudo-code:
            initialize Y_plan = Y_exec = 0
            for t = 0 .. n_steps - 1 (via jax.lax.scan):
                state_next <- step_env(state, Y_exec[0])
                Y_ref <- shift(Y_plan)
                run L_init Gaussian iterations if t == 0 else L iterations -> (Y_next, Y_exec_next)
                record velocities, targets, rewards, done, and planning reward stats
            return stacked episode log dictionary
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
        """Vmap and JIT-compile make_episode_runner over batches of (init_state, rng).

        Author: wc2975

        Inputs:
            n_steps (int): Episode length T.
            exec_env (Optional[Any]): Optional separate plant environment.

        Outputs:
            Callable: Batched episode runner taking (batched_init_state, batched_rng).

        Pseudo-code:
            single <- make_episode_runner(n_steps, exec_env)
            return jax.jit(jax.vmap(single, in_axes=(0, 0)))
        """
        single_runner = self.make_episode_runner(n_steps=n_steps, exec_env=exec_env)
        return jax.jit(jax.vmap(single_runner, in_axes=(0, 0)))

    def make_collection_runner(
        self, n_steps: int, record_snapshots: bool = False
    ) -> Callable:
        """Build a JIT runner recording (context, y_ref, y_dial) per control step.

        Author: wc2975

        Inputs:
            n_steps (int): Episode length T.
            record_snapshots (bool): If True, also store MJX state snapshots for offline probes.

        Outputs:
            Callable: run_collect(init_state, rng) -> Dict of teacher transitions
                (context, y_ref, y_dial, rewards, velocities, optional snapshot).

        Pseudo-code:
            init Y_plan = 0, prev_base = extract_base_state(init_state)
            for t = 0 .. n_steps - 1 (via jax.lax.scan):
                state_next <- step_env(state, Y_plan[0])
                context <- extract_context(state_next, prev_base, Y_plan[0])
                Y_ref <- shift(Y_plan)
                Y_next <- Gaussian DIAL-MPC(state_next, Y_ref, L_init if t==0 else L)
                log (context, Y_ref, Y_next, metrics, optional state snapshot)
            return stacked trajectory logs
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
        """Vmap and JIT-compile make_collection_runner across parallel teacher episodes.

        Author: wc2975

        Inputs:
            n_steps (int): Episode length T.
            record_snapshots (bool): Whether to capture MJX state snapshots.

        Outputs:
            Callable: Batched teacher collection runner over (init_states, rngs).

        Pseudo-code:
            single <- make_collection_runner(n_steps, record_snapshots)
            return jax.jit(jax.vmap(single, in_axes=(0, 0)))
        """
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
        """Single annealing iteration also returning top-K knot diversity and flow weight.

        Author: wc2975

        Inputs:
            state (State): Current MJX planning state.
            rng (jax.Array): JAX PRNGKey.
            Ybar_i (jax.Array): Incumbent spline knots, shape (n_knots, nu).
            noise_scale (jax.Array): Per-knot Gaussian stds, shape (n_knots,).
            flow_deltas (Optional[jax.Array]): Flow deltas of shape (n_flow, n_knots, nu).
            diversity_topk (int): Elite subset size K for pairwise L2 diversity (default 16).

        Outputs:
            Tuple: (rng_next, Ybar_next, best_Y, rews, elite_div, flow_weight_sum).

        Pseudo-code:
            generate mixed flow + Gaussian candidates (total nsample + 1 incl. incumbent)
            roll out all candidates in MJX and compute softmax weights and Ybar_next
            select top-K candidates by reward; compute mean pairwise L2 distance on free knots
            sum softmax weights assigned to flow candidates -> flow_weight_sum
            return updated state, knots, rewards, elite_div, and flow_weight_sum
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
    ) -> Callable:
        """Build a Flow-DIAL episode runner replacing fraction rho of iter-0 draws.

        Author: wc2975

        Inputs:
            n_steps (int): Episode length T.
            sample_deltas_fn (Callable): Flow sampler (rng, ctx, Y_ref, n_flow) -> (n_flow, 4, 12).
            rho (float): Fraction of iteration-0 proposals drawn from the flow model in [0, 1].
            exec_env (Optional[Any]): Optional plant env differing from planning env (model error).

        Outputs:
            Callable: run_episode(init_state, rng) -> Dict of closed-loop logs including
                elite_diversity and flow_weight_share at iteration 0.

        Pseudo-code:
            n_flow <- round(rho * nsample)
            for t = 0 .. n_steps - 1 (via jax.lax.scan):
                state_next <- step_env(state, Y_exec[0])
                ctx <- extract_context(state_next, prev_base, Y_exec[0]); Y_ref <- shift(Y_plan)
                if t == 0:
                    run L_init Gaussian iterations (warm-up)
                else:
                    draw n_flow flow_deltas <- sample_deltas_fn(rng, ctx, Y_ref, n_flow)
                    run iter 0 with (n_flow flow + n_gauss Gaussian + incumbent) -> Y_cur, div0, fw0
                    run remaining (L - 1) iterations with pure Gaussian annealing -> Y_next
                log tracking metrics, elite_diversity, and flow_weight_share
            return stacked episode log dictionary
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
        """Vmap and JIT-compile make_flow_episode_runner over batches of episodes.

        Author: wc2975

        Inputs:
            n_steps (int): Episode length T.
            sample_deltas_fn (Callable): Flow proposal sampler.
            rho (float): Flow mixture fraction at iteration 0.
            exec_env (Optional[Any]): Optional separate plant environment.

        Outputs:
            Callable: Batched Flow-DIAL episode runner taking (init_states, rngs).

        Pseudo-code:
            single <- make_flow_episode_runner(n_steps, sample_deltas_fn, rho, exec_env)
            return jax.jit(jax.vmap(single, in_axes=(0, 0)))
        """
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
    ) -> Callable:
        """Execute flow proposals directly without online rollouts (B_step = 0).

        Author: wc2975

        Inputs:
            n_steps (int): Episode length T.
            sample_deltas_fn (Callable): Flow sampler (rng, ctx, Y_ref, n_avg) -> (n_avg, 4, 12).
            n_avg (int): Number of flow draws averaged per step (default 1).
            exec_env (Optional[Any]): Optional separate plant environment.

        Outputs:
            Callable: run_episode(init_state, rng) -> Dict of closed-loop logs at B_step=0.

        Pseudo-code:
            for t = 0 .. n_steps - 1 (via jax.lax.scan):
                state_next <- step_env(state, Y_plan[0])
                ctx <- extract_context(...); Y_ref <- shift(Y_plan)
                if t == 0:
                    Y_next <- L_init Gaussian warm-up
                else:
                    deltas <- sample_deltas_fn(rng, ctx, Y_ref, n_avg)
                    Y_next <- clip(Y_ref + mean(deltas, axis=0), -1, 1)
                log reward, done, velocities, and targets
            return stacked episode log dictionary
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
                return (state_next, curr_base, rng_c, Y_next), step_log

            _, logs = jax.lax.scan(
                env_step_scan,
                (init_state, init_base, rng, Y0),
                jnp.arange(n_steps, dtype=jnp.int32),
            )
            return logs

        return run_episode
