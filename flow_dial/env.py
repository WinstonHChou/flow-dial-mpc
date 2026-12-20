"""Unitree Go2 MJX environment wrappers built on upstream dial-mpc.

Author: Winston Chou (wc2975)
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import mujoco
import yaml
from brax import envs as brax_envs
from brax import math
from brax.base import System
from brax.envs.base import State
from brax.io import mjcf

import dial_mpc.envs as dial_envs
from dial_mpc.envs.unitree_go2_env import UnitreeGo2Env, UnitreeGo2EnvConfig
from dial_mpc.utils.function_utils import get_foot_step, global_to_body_velocity
from dial_mpc.utils.io_utils import get_example_path, get_model_path, load_dataclass_from_dict

from flow_dial.config import ControlledBenchmarkConfig, NativeReproConfig


def make_native_trot_env(cfg: Optional[NativeReproConfig] = None) -> UnitreeGo2Env:
    """Instantiate the unmodified upstream unitree_go2_trot env from its YAML (wc2975)."""
    if cfg is None:
        cfg = NativeReproConfig()
    with open(get_example_path("unitree_go2_trot.yaml")) as f:
        raw = yaml.safe_load(f)
    env_cfg_type = dial_envs.get_config(cfg.env_name)
    env_cfg = load_dataclass_from_dict(env_cfg_type, raw, convert_list_to_array=True)
    return brax_envs.get_environment(cfg.env_name, config=env_cfg)


@dataclass
class ControlledGo2EnvConfig(UnitreeGo2EnvConfig):
    """UnitreeGo2EnvConfig with an optional torso payload mass in kg (wc2975)."""

    extra_base_mass_kg: float = 0.0


class ControlledGo2Env(UnitreeGo2Env):
    """Go2 velocity-tracking env supporting per-episode commands and torso payload (wc2975).

    Subclasses upstream UnitreeGo2Env without modifying dial-mpc source files.
    Adds configurable torso mass injection, explicit-IC resets, yaw error
    tracking, and physical joint-limit termination checks.
    """

    def __init__(self, config: ControlledGo2EnvConfig):
        self._extra_base_mass_kg = float(config.extra_base_mass_kg)
        super().__init__(config)

    def make_system(self, config: ControlledGo2EnvConfig) -> System:
        """Load Go2 MJCF and optionally add torso payload mass before Brax conversion (wc2975).

        Reads mjx_scene_force.xml, adds `extra_base_mass_kg` to the "base" body,
        recomputes MuJoCo inertia/mass constants via mj_setConst, and returns
        the resulting Brax System.
        """
        model_path = get_model_path("unitree_go2", "mjx_scene_force.xml")
        mj_model = mujoco.MjModel.from_xml_path(str(model_path))
        mj_model.opt.timestep = config.timestep
        if abs(self._extra_base_mass_kg) > 0.0:
            base_id = mujoco.mj_name2id(
                mj_model, mujoco.mjtObj.mjOBJ_BODY.value, "base"
            )
            assert base_id > 0, "Could not find 'base' body in Go2 MJCF."
            mj_model.body_mass[base_id] += self._extra_base_mass_kg
            mj_data = mujoco.MjData(mj_model)
            mujoco.mj_setConst(mj_model, mj_data)
        return mjcf.load_model(mj_model)

    def reset_with_ic(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
        cmd_vel: jax.Array,
        cmd_ang_vel: jax.Array,
        rng: jax.Array,
    ) -> State:
        """Reset MJX state from explicit (qpos, qvel) and per-episode velocity commands (wc2975).

        Args:
            qpos: Initial generalized positions (19,).
            qvel: Initial generalized velocities (18,).
            cmd_vel: Target linear velocity [vx, vy, 0] (3,).
            cmd_ang_vel: Target angular velocity [0, 0, vyaw] (3,).
            rng: JAX PRNGKey.

        Returns:
            Initialized Brax State with zeroed step/contact trackers and initial yaw_tar.
        """
        pipeline_state = self.pipeline_init(qpos, qvel)
        init_yaw = math.quat_to_euler(pipeline_state.x.rot[self._torso_idx - 1])[2]
        init_pos = pipeline_state.x.pos[self._torso_idx - 1]
        state_info = {
            "rng": rng,
            "pos_tar": jnp.array([init_pos[0] + 0.282, init_pos[1], 0.3]),
            "vel_tar": jnp.zeros(3),
            "ang_vel_tar": jnp.zeros(3),
            "cmd_vel": cmd_vel,
            "cmd_ang_vel": cmd_ang_vel,
            "yaw_tar": init_yaw,
            "yaw_err": jnp.array(0.0, dtype=jnp.float32),
            "step": jnp.array(0, dtype=jnp.int32),
            "z_feet": jnp.zeros(4),
            "z_feet_tar": jnp.zeros(4),
            "randomize_target": jnp.array(False),
            "last_contact": jnp.zeros(4, dtype=jnp.bool_),
            "feet_air_time": jnp.zeros(4),
        }
        obs = self._get_obs(pipeline_state, state_info)
        reward, done = jnp.zeros(2)
        return State(pipeline_state, obs, reward, done, {}, state_info)

    def reset(self, rng: jax.Array) -> State:
        """Reset to the nominal standing pose with default config velocity commands."""
        cmd_vel = jnp.array(
            [self._config.default_vx, self._config.default_vy, 0.0], dtype=jnp.float32
        )
        cmd_ang_vel = jnp.array(
            [0.0, 0.0, self._config.default_vyaw], dtype=jnp.float32
        )
        return self.reset_with_ic(
            self._init_q, jnp.zeros(self._nv), cmd_vel, cmd_ang_vel, rng
        )

    def step(self, state: State, action: jax.Array) -> State:
        """Step MJX dynamics by dt=0.02s and evaluate Go2 trot tracking reward/done (wc2975).

        Args:
            state: Current Brax/MJX State.
            action: Normalized 12-DoF joint action in [-1, 1], shape (12,).

        Returns:
            Updated Brax State with reward, binary termination flag, and updated info.

        Steps:
            1. Map action to joint targets or PD torques and step MJX physics.
            2. Linearly ramp (vel_tar, ang_vel_tar) over ramp_up_time.
            3. Evaluate upstream reward terms (gait foot height, uprightness,
               integrated yaw, body linear/angular velocity, torso height).
            4. Check termination against inversion, physical_joint_range, and z < 0.18 m.
            5. Advance step counter, yaw_tar, wrapped yaw_err, and foot contact state.
        """
        rng, _ = jax.random.split(state.info["rng"], 2)

        joint_targets = self.act2joint(action)
        if self._config.leg_control == "position":
            ctrl = joint_targets
        elif self._config.leg_control == "torque":
            ctrl = self.act2tau(action, state.pipeline_state)
        else:
            raise ValueError(f"Unsupported leg_control: {self._config.leg_control}")
        pipeline_state = self.pipeline_step(state.pipeline_state, ctrl)
        x, xd = pipeline_state.x, pipeline_state.xd

        info = dict(state.info)

        alpha = jnp.minimum(
            info["step"].astype(jnp.float32) * self.dt / self._config.ramp_up_time,
            1.0,
        )
        vel_tar = info["cmd_vel"] * alpha
        ang_vel_tar = info["cmd_ang_vel"] * alpha
        info["vel_tar"] = vel_tar
        info["ang_vel_tar"] = ang_vel_tar

        obs = self._get_obs(pipeline_state, info)

        z_feet = pipeline_state.site_xpos[self._feet_site_id][:, 2]
        duty_ratio, cadence, amplitude = self._gait_params[self._gait]
        phases = self._gait_phase[self._gait]
        z_feet_tar = get_foot_step(
            duty_ratio, cadence, amplitude, phases, info["step"] * self.dt
        )
        reward_gaits = -jnp.sum(((z_feet_tar - z_feet) / 0.05) ** 2)

        foot_pos = pipeline_state.site_xpos[self._feet_site_id]
        foot_contact_z = foot_pos[:, 2] - self._foot_radius
        contact = foot_contact_z < 1e-3
        contact_filt_mm = contact | info["last_contact"]
        first_contact = (info["feet_air_time"] > 0) * contact_filt_mm
        feet_air_time = info["feet_air_time"] + self.dt
        reward_air_time = jnp.sum((feet_air_time - 0.1) * first_contact)

        vec_tar = jnp.array([0.0, 0.0, 1.0])
        vec = math.rotate(vec_tar, x.rot[0])
        reward_upright = -jnp.sum(jnp.square(vec - vec_tar))

        yaw_tar = info["yaw_tar"] + ang_vel_tar[2] * self.dt
        yaw = math.quat_to_euler(x.rot[self._torso_idx - 1])[2]
        d_yaw = yaw - yaw_tar
        reward_yaw = -jnp.square(jnp.atan2(jnp.sin(d_yaw), jnp.cos(d_yaw)))

        vb = global_to_body_velocity(
            xd.vel[self._torso_idx - 1], x.rot[self._torso_idx - 1]
        )
        # Keep upstream UnitreeGo2Env angular velocity scaling intact.
        ab_upstream = global_to_body_velocity(
            xd.ang[self._torso_idx - 1] * jnp.pi / 180.0, x.rot[self._torso_idx - 1]
        )
        reward_vel = -jnp.sum((vb[:2] - vel_tar[:2]) ** 2)
        reward_ang_vel = -jnp.sum((ab_upstream[2] - ang_vel_tar[2]) ** 2)

        reward_height = -jnp.sum(
            (x.pos[self._torso_idx - 1, 2] - info["pos_tar"][2]) ** 2
        )

        reward = (
            reward_gaits * 0.1
            + reward_air_time * 0.0
            + reward_upright * 0.5
            + reward_yaw * 0.3
            + reward_vel * 1.0
            + reward_ang_vel * 1.0
            + reward_height * 1.0
        )

        # Check physical joint limits rather than the narrower action-box bounds.
        up = jnp.array([0.0, 0.0, 1.0])
        joint_angles = pipeline_state.q[7:]
        done = jnp.dot(math.rotate(up, x.rot[self._torso_idx - 1]), up) < 0.0
        done = done | jnp.any(joint_angles < self.physical_joint_range[:, 0])
        done = done | jnp.any(joint_angles > self.physical_joint_range[:, 1])
        done = done | (pipeline_state.x.pos[self._torso_idx - 1, 2] < 0.18)
        done = done.astype(jnp.float32)

        info["step"] = info["step"] + 1
        info["rng"] = rng
        info["yaw_tar"] = yaw_tar
        info["yaw_err"] = jnp.atan2(jnp.sin(d_yaw), jnp.cos(d_yaw))
        info["z_feet"] = z_feet
        info["z_feet_tar"] = z_feet_tar
        info["feet_air_time"] = feet_air_time * (~contact_filt_mm)
        info["last_contact"] = contact

        return state.replace(
            pipeline_state=pipeline_state, obs=obs, reward=reward, done=done, info=info
        )


def make_controlled_go2_env(
    cfg: Optional[ControlledBenchmarkConfig] = None,
    extra_base_mass_kg: float = 0.0,
) -> ControlledGo2Env:
    """Build a ControlledGo2Env from benchmark config and optional torso payload mass."""
    if cfg is None:
        cfg = ControlledBenchmarkConfig()
    env_cfg = ControlledGo2EnvConfig(
        dt=cfg.dt,
        timestep=cfg.timestep,
        leg_control=cfg.leg_control,
        action_scale=cfg.action_scale,
        ramp_up_time=cfg.ramp_up_time,
        gait=cfg.gait,
        default_vx=0.8,
        default_vy=0.0,
        default_vyaw=0.0,
        extra_base_mass_kg=extra_base_mass_kg,
    )
    return ControlledGo2Env(env_cfg)


def extract_body_velocities(env: UnitreeGo2Env, state: State) -> Tuple[jax.Array, jax.Array]:
    """Rotate world torso linear and angular velocities into the robot body frame -> (vb, wb)."""
    x = state.pipeline_state.x
    xd = state.pipeline_state.xd
    idx = env._torso_idx - 1
    vb = global_to_body_velocity(xd.vel[idx], x.rot[idx])
    wb = global_to_body_velocity(xd.ang[idx], x.rot[idx])
    return vb, wb
