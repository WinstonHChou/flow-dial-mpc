"""Unitree Go2 environment wrappers built on dial-mpc."""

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
    """Create the upstream unitree_go2_trot environment."""
    if cfg is None:
        cfg = NativeReproConfig()
    with open(get_example_path("unitree_go2_trot.yaml")) as f:
        raw = yaml.safe_load(f)
    env_cfg_type = dial_envs.get_config(cfg.env_name)
    env_cfg = load_dataclass_from_dict(env_cfg_type, raw, convert_list_to_array=True)
    return brax_envs.get_environment(cfg.env_name, config=env_cfg)


@dataclass
class ControlledGo2EnvConfig(UnitreeGo2EnvConfig):
    extra_base_mass_kg: float = 0.0


class ControlledGo2Env(UnitreeGo2Env):
    """Go2 velocity-tracking env supporting per-episode commands and torso payload."""

    def __init__(self, config: ControlledGo2EnvConfig):
        self._extra_base_mass_kg = float(config.extra_base_mass_kg)
        super().__init__(config)

    def make_system(self, config: ControlledGo2EnvConfig) -> System:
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
    """Return body-frame linear velocity [vx, vy, vz] and angular velocity [wx, wy, wz]."""
    x = state.pipeline_state.x
    xd = state.pipeline_state.xd
    idx = env._torso_idx - 1
    vb = global_to_body_velocity(xd.vel[idx], x.rot[idx])
    wb = global_to_body_velocity(xd.ang[idx], x.rot[idx])
    return vb, wb
