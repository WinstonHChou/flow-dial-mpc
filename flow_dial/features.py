"""Proprioceptive context features and MJX state snapshot utilities.

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

from typing import Any, Dict

import jax
import jax.numpy as jnp
from brax import math
from brax.envs.base import State

from dial_mpc.utils.function_utils import global_to_body_velocity

BASE_STATE_DIM = 34
CONTEXT_DIM = 89
KNOT_DIM = 4 * 12
FREE_KNOT_DIM = 3 * 12


def extract_base_state(state: State, torso_idx: int) -> jax.Array:
    """Return 34-dim yaw/translation-invariant state [z, g_body, vb, wb, qj, qdj].

    Author: wc2975

    Inputs:
        state (State): Current Brax/MJX environment state.
        torso_idx (int): Zero-based torso body index in pipeline_state.x.

    Outputs:
        jax.Array: Shape (34,), float32 proprioceptive vector:
            [torso_z(1), g_body(3), vb(3), wb(3), joint_pos(12), joint_vel(12)].

    Pseudo-code:
        read torso orientation quaternion rot and torso height z
        project world gravity [0, 0, -1] into body frame -> g_body
        transform world torso linear/angular velocities into body frame -> vb, wb
        slice 12 joint angles qpos[7:19] and 12 joint velocities qvel[6:18]
        return concat([z, g_body, vb, wb, qj, qdj])
    """
    ps = state.pipeline_state
    x = ps.x
    xd = ps.xd
    rot = x.rot[torso_idx]
    torso_z = x.pos[torso_idx, 2:3]
    g_body = math.inv_rotate(jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32), rot)
    vb = global_to_body_velocity(xd.vel[torso_idx], rot)
    wb = global_to_body_velocity(xd.ang[torso_idx], rot)
    qj = ps.qpos[7:19]
    qdj = ps.qvel[6:18]
    return jnp.concatenate([torso_z, g_body, vb, wb, qj, qdj], axis=-1)


def extract_context(
    state_curr: State,
    prev_base: jax.Array,
    prev_action: jax.Array,
    torso_idx: int,
    dt: float = 0.02,
    gait_cadence_hz: float = 2.0,
) -> jax.Array:
    """Build 89-dim conditioning context [curr, prev, prev_act, tar, cmd, yaw_err, clock].

    Author: wc2975

    Inputs:
        state_curr (State): Current MJX environment state.
        prev_base (jax.Array): Previous-step 34-dim base state.
        prev_action (jax.Array): Previous-step 12-dim joint action.
        torso_idx (int): Zero-based torso body index.
        dt (float): Control timestep in seconds (0.02).
        gait_cadence_hz (float): Trot gait cadence in Hz (2.0).

    Outputs:
        jax.Array: Shape (89,), float32 conditioning feature vector.

    Pseudo-code:
        curr_base <- extract_base_state(state_curr, torso_idx)
        tar_vec <- [vel_tar_x, vel_tar_y, ang_vel_tar_z]
        cmd_vec <- [cmd_vel_x, cmd_vel_y, cmd_ang_vel_z]
        yaw_err <- [state_curr.info["yaw_err"]]
        phase <- 2 * pi * gait_cadence_hz * step * dt
        gait_clock <- [sin(phase), cos(phase)]
        return concat([curr_base(34), prev_base(34), prev_action(12),
                       tar_vec(3), cmd_vec(3), yaw_err(1), gait_clock(2)])
    """
    curr_base = extract_base_state(state_curr, torso_idx)
    vel_tar = state_curr.info["vel_tar"]
    ang_vel_tar = state_curr.info["ang_vel_tar"]
    cmd_vel = state_curr.info["cmd_vel"]
    cmd_ang_vel = state_curr.info["cmd_ang_vel"]

    tar_vec = jnp.array([vel_tar[0], vel_tar[1], ang_vel_tar[2]], dtype=jnp.float32)
    cmd_vec = jnp.array([cmd_vel[0], cmd_vel[1], cmd_ang_vel[2]], dtype=jnp.float32)
    yaw_err = jnp.reshape(state_curr.info["yaw_err"].astype(jnp.float32), (1,))

    phase_rad = (
        2.0 * jnp.pi * gait_cadence_hz * state_curr.info["step"].astype(jnp.float32) * dt
    )
    gait_clock = jnp.array([jnp.sin(phase_rad), jnp.cos(phase_rad)], dtype=jnp.float32)

    return jnp.concatenate(
        [curr_base, prev_base, prev_action, tar_vec, cmd_vec, yaw_err, gait_clock],
        axis=-1,
    )


def pack_state_snapshot(state: State) -> Dict[str, jax.Array]:
    """Pack minimal MJX state fields needed to restore a state for offline rollouts.

    Author: wc2975

    Inputs:
        state (State): Current Brax/MJX environment state.

    Outputs:
        Dict[str, jax.Array]: Serializable dict of qpos, qvel, targets, commands,
            yaw state, step counter, and foot contact trackers.

    Pseudo-code:
        extract float32/int32/bool arrays from state.pipeline_state and state.info
        return dictionary suitable for saving to .npz validation probes
    """
    ps = state.pipeline_state
    return {
        "qpos": ps.qpos.astype(jnp.float32),
        "qvel": ps.qvel.astype(jnp.float32),
        "cmd_vel": state.info["cmd_vel"].astype(jnp.float32),
        "cmd_ang_vel": state.info["cmd_ang_vel"].astype(jnp.float32),
        "vel_tar": state.info["vel_tar"].astype(jnp.float32),
        "ang_vel_tar": state.info["ang_vel_tar"].astype(jnp.float32),
        "pos_tar": state.info["pos_tar"].astype(jnp.float32),
        "yaw_tar": state.info["yaw_tar"].astype(jnp.float32),
        "yaw_err": state.info["yaw_err"].astype(jnp.float32),
        "step": state.info["step"].astype(jnp.int32),
        "last_contact": state.info["last_contact"].astype(jnp.bool_),
        "feet_air_time": state.info["feet_air_time"].astype(jnp.float32),
    }


def reconstruct_env_state(
    env: Any,
    qpos: jax.Array,
    qvel: jax.Array,
    cmd_vel: jax.Array,
    cmd_ang_vel: jax.Array,
    vel_tar: jax.Array,
    ang_vel_tar: jax.Array,
    pos_tar: jax.Array,
    yaw_tar: jax.Array,
    yaw_err: jax.Array,
    step: jax.Array,
    last_contact: jax.Array,
    feet_air_time: jax.Array,
    rng: jax.Array,
) -> State:
    """Restore a ControlledGo2Env State from a snapshot dictionary.

    Author: wc2975

    Inputs:
        env (ControlledGo2Env): Target MJX environment.
        qpos, qvel, cmd_vel, cmd_ang_vel, vel_tar, ang_vel_tar, pos_tar,
        yaw_tar, yaw_err, step, last_contact, feet_air_time (jax.Array):
            Saved state fields from pack_state_snapshot.
        rng (jax.Array): JAX PRNGKey.

    Outputs:
        State: Reconstructed Brax State ready for exact MJX horizon rollouts.

    Pseudo-code:
        pipeline_state <- env.pipeline_init(qpos, qvel)
        rebuild state_info dict with saved targets, yaw, step, and contact fields
        obs <- env._get_obs(pipeline_state, state_info)
        return State(pipeline_state, obs, reward=0, done=0, metrics={}, info=state_info)
    """
    pipeline_state = env.pipeline_init(qpos, qvel)
    state_info = {
        "rng": rng,
        "pos_tar": pos_tar,
        "vel_tar": vel_tar,
        "ang_vel_tar": ang_vel_tar,
        "cmd_vel": cmd_vel,
        "cmd_ang_vel": cmd_ang_vel,
        "yaw_tar": yaw_tar,
        "yaw_err": yaw_err,
        "step": step.astype(jnp.int32),
        "z_feet": jnp.zeros(4, dtype=jnp.float32),
        "z_feet_tar": jnp.zeros(4, dtype=jnp.float32),
        "randomize_target": jnp.array(False),
        "last_contact": last_contact.astype(jnp.bool_),
        "feet_air_time": feet_air_time.astype(jnp.float32),
    }
    obs = env._get_obs(pipeline_state, state_info)
    reward, done = jnp.zeros(2, dtype=jnp.float32)
    return State(pipeline_state, obs, reward, done, {}, state_info)
