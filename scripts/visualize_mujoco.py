"""Interactive MuJoCo viewer for inspecting all Flow-DIAL and baseline policies on benchmark ICs.

Author: Winston Chou (wc2975)
"""

import argparse
from dataclasses import dataclass
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.abspath(".jax_cache"))
xla_flags = os.environ.get("XLA_FLAGS", "")
if "--xla_gpu_triton_gemm_any=True" not in xla_flags:
    os.environ["XLA_FLAGS"] = (xla_flags + " --xla_gpu_triton_gemm_any=True").strip()

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dial_mpc.utils.io_utils import get_model_path
from flow_dial.benchmarks import ensure_benchmark_sets, load_benchmark_set
from flow_dial.config import BUDGET_LADDER, BudgetSpec, ControlledBenchmarkConfig
from flow_dial.env import make_controlled_go2_env
from flow_dial.flow_model import build_flow_sampler, load_checkpoint
from flow_dial.metrics import score_episode
from flow_dial.planner import HeadlessDIALPlanner, PlannerConfig


@dataclass(frozen=True)
class PolicySpec:
    """Metadata describing a selectable policy arm in the visualizer."""

    name: str
    kind: str  # "gauss", "gauss_best", "flow", "direct"
    rho: float
    ckpt_kind: Optional[str]  # None, "warm", "cold"
    label: str


POLICY_CATALOG: Dict[str, PolicySpec] = {
    "gauss": PolicySpec("gauss", "gauss", 0.0, None, "Gaussian DIAL (baseline)"),
    "gauss_best": PolicySpec("gauss_best", "gauss_best", 0.0, None, "Gaussian DIAL (best-cand)"),
    "flow_rho25": PolicySpec("flow_rho25", "flow", 0.25, "warm", "Flow-DIAL warm (rho=0.25)"),
    "flow_rho50": PolicySpec("flow_rho50", "flow", 0.50, "warm", "Flow-DIAL warm (rho=0.50)"),
    "flow_rho75": PolicySpec("flow_rho75", "flow", 0.75, "warm", "Flow-DIAL warm (rho=0.75)"),
    "flow_rho100": PolicySpec("flow_rho100", "flow", 1.00, "warm", "Flow-DIAL warm (rho=1.00)"),
    "flow_cold_rho50": PolicySpec(
        "flow_cold_rho50", "flow", 0.50, "cold", "Flow-DIAL cold (rho=0.50)"
    ),
    "direct_flow": PolicySpec(
        "direct_flow", "direct", 1.0, "warm", "Direct Flow warm (B_step=0)"
    ),
    "direct_flow_cold": PolicySpec(
        "direct_flow_cold", "direct", 1.0, "cold", "Direct Flow cold (B_step=0)"
    ),
}

DEFAULT_POLICY_LIST = (
    "gauss",
    "flow_rho50",
    "flow_cold_rho50",
    "direct_flow",
    "direct_flow_cold",
)
SPEED_PRESETS = (0.25, 0.5, 1.0, 1.5, 2.0)


@dataclass
class EpisodeRollout:
    """Cached MJX trajectory and tracking metrics for one (policy, IC) pair."""

    policy: PolicySpec
    ic_idx: int
    budget_label: str
    qpos: np.ndarray  # (T + 1, 19)
    qvel: np.ndarray  # (T + 1, 18)
    vb: np.ndarray  # (T, 3)
    vel_tar: np.ndarray  # (T, 3)
    done: np.ndarray  # (T,)
    reward: np.ndarray  # (T,)
    metrics: Dict[str, float]
    rollout_s: float


def parse_policy_list(spec: str) -> List[PolicySpec]:
    """Expand `default`, `all`, or a comma-separated policy list into `PolicySpec`s."""
    s = spec.strip()
    if s == "default":
        names = list(DEFAULT_POLICY_LIST)
    elif s == "all":
        names = list(POLICY_CATALOG.keys())
    else:
        names = [x.strip() for x in s.split(",") if x.strip()]
    unknown = [n for n in names if n not in POLICY_CATALOG]
    if unknown:
        raise ValueError(
            f"Unknown policy name(s): {unknown}. Available: {list(POLICY_CATALOG.keys())}"
        )
    return [POLICY_CATALOG[n] for n in names]


def print_ic_table(ics: dict, suite_name: str):
    """Print available benchmark initial conditions with target velocity commands."""
    n = len(ics["qpos"])
    print(f"\nBenchmark suite '{suite_name}' ({n} initial conditions):")
    print(f"{'IC':>4} | {'cmd_vx (m/s)':>12} {'cmd_vy (m/s)':>12} {'cmd_wz (rad/s)':>14} | {'init_z (m)':>10}")
    print("-" * 64)
    for i in range(n):
        vx, vy, _ = ics["cmd_vel"][i]
        wz = ics["cmd_ang_vel"][i, 2]
        z0 = ics["qpos"][i, 2]
        print(f"{i:4d} | {vx:+12.3f} {vy:+12.3f} {wz:+14.3f} | {z0:10.3f}")


class PolicyRolloutEngine:
    """Lazy-compiling MJX episode runner and rollout cache across policies and ICs (wc2975).

    Uses the exact same `ControlledGo2Env`, `HeadlessDIALPlanner`, and deterministic
    PRNG seeding (`seed * 10000 + ic_idx`) as the benchmark evaluation scripts.
    """

    def __init__(
        self,
        bench_cfg: ControlledBenchmarkConfig,
        budget: BudgetSpec,
        regime: str,
        ics: dict,
        seed: int,
        warm_ckpt_path: str,
        cold_ckpt_path: str,
        euler_steps: int,
        n_avg_direct: int,
    ):
        self.bench_cfg = bench_cfg
        self.budget = budget
        self.regime = regime
        self.ics = ics
        self.seed = seed
        self.warm_ckpt_path = warm_ckpt_path
        self.cold_ckpt_path = cold_ckpt_path
        self.euler_steps = euler_steps
        self.n_avg_direct = n_avg_direct

        self.extra_mass_kg = (
            bench_cfg.mismatch_extra_mass_kg if regime in ("prior_shift", "model_error") else 0.0
        )
        self.exec_env = make_controlled_go2_env(bench_cfg, extra_base_mass_kg=self.extra_mass_kg)
        if regime == "model_error":
            self.planner_env = make_controlled_go2_env(bench_cfg, extra_base_mass_kg=0.0)
        else:
            self.planner_env = self.exec_env

        self._reset_jit = jax.jit(self.exec_env.reset_with_ic)
        self._samplers: Dict[str, Callable] = {}
        self._runners: Dict[str, Callable] = {}
        self._cache: Dict[Tuple[str, int], EpisodeRollout] = {}

    def _get_sampler(self, ckpt_kind: str) -> Callable:
        if ckpt_kind not in self._samplers:
            path = self.warm_ckpt_path if ckpt_kind == "warm" else self.cold_ckpt_path
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"Checkpoint not found for '{ckpt_kind}' flow policy: {path}"
                )
            ckpt = load_checkpoint(path)
            self._samplers[ckpt_kind] = build_flow_sampler(
                ckpt, n_euler_steps=self.euler_steps
            )
        return self._samplers[ckpt_kind]

    def _get_runner(self, policy: PolicySpec) -> Callable:
        if policy.name in self._runners:
            return self._runners[policy.name]

        pcfg = PlannerConfig(
            nsample=self.budget.nsample,
            hsample=self.bench_cfg.hsample,
            hnode=self.bench_cfg.hnode,
            ndiffuse=self.budget.ndiffuse,
            ndiffuse_init=self.bench_cfg.ndiffuse_init,
            temp_sample=self.bench_cfg.temp_sample,
            horizon_diffuse_factor=self.bench_cfg.horizon_diffuse_factor,
            traj_diffuse_factor=self.bench_cfg.traj_diffuse_factor,
            sigma_scale=self.bench_cfg.sigma_scale,
            dt=self.bench_cfg.dt,
            execute_best=(policy.kind == "gauss_best"),
        )
        planner = HeadlessDIALPlanner(pcfg, self.planner_env)
        exec_override = None if self.planner_env is self.exec_env else self.exec_env

        if policy.kind in ("gauss", "gauss_best"):
            runner = planner.make_episode_runner(
                n_steps=self.bench_cfg.n_steps,
                exec_env=exec_override,
                record_qpos=True,
            )
        elif policy.kind == "flow":
            sampler = self._get_sampler(policy.ckpt_kind)
            runner = planner.make_flow_episode_runner(
                n_steps=self.bench_cfg.n_steps,
                sample_deltas_fn=sampler,
                rho=policy.rho,
                exec_env=exec_override,
                record_qpos=True,
            )
        elif policy.kind == "direct":
            sampler = self._get_sampler(policy.ckpt_kind)
            runner = planner.make_direct_flow_runner(
                n_steps=self.bench_cfg.n_steps,
                sample_deltas_fn=sampler,
                n_avg=self.n_avg_direct,
                exec_env=exec_override,
                record_qpos=True,
            )
        else:
            raise ValueError(f"Unsupported policy kind: {policy.kind}")

        self._runners[policy.name] = runner
        return runner

    def get_rollout(self, policy: PolicySpec, ic_idx: int) -> EpisodeRollout:
        """Return a cached episode rollout for `(policy, ic_idx)`, running MJX if needed (wc2975)."""
        key = (policy.name, ic_idx)
        if key in self._cache:
            return self._cache[key]

        b_label = "B0" if policy.kind == "direct" else self.budget.name
        first_compile = policy.name not in self._runners
        tag = "compiling + rolling out" if first_compile else "rolling out"
        print(f"  [{policy.name} @ {b_label} | IC #{ic_idx}] {tag}...", end="", flush=True)

        t0 = time.perf_counter()
        runner = self._get_runner(policy)

        r = jax.random.PRNGKey(self.seed * 10000 + ic_idx)
        r, rr = jax.random.split(r)
        init_qpos = np.asarray(self.ics["qpos"][ic_idx], dtype=np.float32)
        init_qvel = np.asarray(self.ics["qvel"][ic_idx], dtype=np.float32)
        init_state = self._reset_jit(
            jnp.asarray(init_qpos),
            jnp.asarray(init_qvel),
            jnp.asarray(self.ics["cmd_vel"][ic_idx]),
            jnp.asarray(self.ics["cmd_ang_vel"][ic_idx]),
            rr,
        )
        logs = runner(init_state, r)
        jax.block_until_ready(logs["qpos"])
        elapsed = time.perf_counter() - t0

        vb = np.asarray(logs["vb"], dtype=np.float32)
        wb = np.asarray(logs["wb"], dtype=np.float32)
        vel_tar = np.asarray(logs["vel_tar"], dtype=np.float32)
        ang_vel_tar = np.asarray(logs["ang_vel_tar"], dtype=np.float32)
        done = np.asarray(logs["done"], dtype=np.float32)
        reward = np.asarray(logs["reward"], dtype=np.float32)
        yaw_err = np.asarray(logs["yaw_err"], dtype=np.float32)

        qpos_steps = np.asarray(logs["qpos"], dtype=np.float64)
        qvel_steps = np.asarray(logs["qvel"], dtype=np.float64)
        qpos = np.concatenate([init_qpos[None, :].astype(np.float64), qpos_steps], axis=0)
        qvel = np.concatenate([init_qvel[None, :].astype(np.float64), qvel_steps], axis=0)

        metrics = score_episode(
            vb=vb,
            wb=wb,
            vel_tar=vel_tar,
            ang_vel_tar=ang_vel_tar,
            done=done,
            rewards=reward,
            eps=self.bench_cfg.tracking_eps,
            failure_penalty_mult=self.bench_cfg.failure_penalty_mult,
            yaw_err=yaw_err,
        )
        ep = EpisodeRollout(
            policy=policy,
            ic_idx=ic_idx,
            budget_label=b_label,
            qpos=qpos,
            qvel=qvel,
            vb=vb,
            vel_tar=vel_tar,
            done=done,
            reward=reward,
            metrics=metrics,
            rollout_s=elapsed,
        )
        self._cache[key] = ep
        status = "PASS" if metrics["success"] > 0.5 else ("SURV" if metrics["survived"] > 0.5 else f"FAIL@{int(metrics['first_fail_step'])}")
        print(
            f" done ({elapsed:.2f}s) | {status} | rawRMSE={metrics['raw_rmse']:.3f} "
            f"penRMSE={metrics['penalized_rmse']:.3f} rew={metrics['mean_reward']:.3f}",
            flush=True,
        )
        return ep


def update_scene_overlays(
    scn: mujoco.MjvScene,
    mj_data: mujoco.MjData,
    base_id: int,
    ep: EpisodeRollout,
    frame: int,
    extra_mass_kg: float,
    show_arrows: bool,
    clear: bool = True,
):
    """Populate a MuJoCo scene with velocity arrows, payload box, and failure marker (wc2975)."""
    if clear:
        scn.ngeom = 0
    torso_pos = mj_data.xpos[base_id].astype(np.float64)
    torso_mat = mj_data.xmat[base_id].reshape(3, 3).astype(np.float64)
    ident_mat = np.eye(3, dtype=np.float64).ravel()

    # Visual +5 kg payload block mounted on the torso when running mismatch regimes.
    if extra_mass_kg > 0.0 and scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        box_pos = torso_pos + torso_mat @ np.array([0.0, 0.0, 0.095], dtype=np.float64)
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_BOX,
            np.array([0.11, 0.08, 0.04], dtype=np.float64),
            box_pos,
            torso_mat.ravel(),
            np.array([0.95, 0.45, 0.10, 0.90], dtype=np.float32),
        )
        scn.ngeom += 1

    step_idx = min(max(frame - 1, 0), len(ep.vb) - 1)
    if show_arrows:
        # Green arrow: target planar velocity (rotated from body frame into world frame).
        v_tar_w = torso_mat @ np.array(
            [ep.vel_tar[step_idx, 0], ep.vel_tar[step_idx, 1], 0.0], dtype=np.float64
        )
        v_tar_w[2] = 0.0
        if np.linalg.norm(v_tar_w) > 1e-3 and scn.ngeom < scn.maxgeom:
            p0 = torso_pos + np.array([0.0, 0.0, 0.28], dtype=np.float64)
            p1 = p0 + 0.75 * v_tar_w
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_ARROW,
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                ident_mat,
                np.array([0.15, 0.90, 0.25, 0.90], dtype=np.float32),
            )
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.018, p0, p1)
            scn.ngeom += 1

        # Cyan arrow: actual body planar velocity in world frame.
        v_act_w = torso_mat @ np.array(
            [ep.vb[step_idx, 0], ep.vb[step_idx, 1], 0.0], dtype=np.float64
        )
        v_act_w[2] = 0.0
        if np.linalg.norm(v_act_w) > 1e-3 and scn.ngeom < scn.maxgeom:
            p0 = torso_pos + np.array([0.0, 0.0, 0.22], dtype=np.float64)
            p1 = p0 + 0.75 * v_act_w
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_ARROW,
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                ident_mat,
                np.array([0.15, 0.55, 1.00, 0.90], dtype=np.float32),
            )
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.016, p0, p1)
            scn.ngeom += 1

    # Red sphere above torso once a fall / joint-limit termination occurs.
    failed = (ep.metrics["survived"] < 0.5) and (frame >= int(ep.metrics["first_fail_step"]))
    if failed and scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.06, 0.0, 0.0], dtype=np.float64),
            torso_pos + np.array([0.0, 0.0, 0.40], dtype=np.float64),
            ident_mat,
            np.array([0.95, 0.15, 0.15, 0.92], dtype=np.float32),
        )
        scn.ngeom += 1


def _load_hud_fonts():
    """Load clean sans-serif fonts for GIF HUD overlays, falling back to Pillow defaults."""
    bold_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    )
    reg_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    )
    font_bold = ImageFont.load_default()
    font_reg = ImageFont.load_default()
    for p in bold_candidates:
        if os.path.isfile(p):
            font_bold = ImageFont.truetype(p, 11)
            break
    for p in reg_candidates:
        if os.path.isfile(p):
            font_reg = ImageFont.truetype(p, 10)
            break
    return font_bold, font_reg


def render_episode_gif(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    base_id: int,
    ep: EpisodeRollout,
    regime: str,
    extra_mass_kg: float,
    dt_sim: float,
    out_path: str,
    width: int = 440,
    height: int = 310,
    fps: int = 25,
    show_arrows: bool = True,
):
    """Render an episode rollout offscreen with MuJoCo + HUD banner and save as a GIF (wc2975)."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    stride = max(1, int(round((1.0 / dt_sim) / fps)))
    actual_fps = (1.0 / dt_sim) / stride

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = base_id
    cam.distance = 2.45
    cam.elevation = -22.0
    cam.azimuth = 135.0

    font_bold, font_reg = _load_hud_fonts()
    regime_label = {
        "nominal": "Nominal (0 kg)",
        "prior_shift": "Prior Shift (+5 kg both)",
        "model_error": "Model Error (+5 kg robot, 0 kg model)",
    }[regime]

    m = ep.metrics
    survived = m["survived"] > 0.5
    fail_step = int(m["first_fail_step"])

    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    frames: List[Image.Image] = []
    try:
        for frame in range(0, len(ep.qpos), stride):
            mj_data.qpos[:] = ep.qpos[frame]
            mj_data.qvel[:] = ep.qvel[frame]
            mj_data.time = frame * dt_sim
            mujoco.mj_forward(mj_model, mj_data)

            renderer.update_scene(mj_data, camera=cam)
            update_scene_overlays(
                renderer.scene,
                mj_data,
                base_id,
                ep,
                frame,
                extra_mass_kg,
                show_arrows,
                clear=False,
            )
            rgb = renderer.render()
            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img, "RGBA")

            # Semi-transparent top HUD bar with policy, regime, and live tracking status.
            draw.rectangle([(0, 0), (width, 36)], fill=(12, 16, 24, 195))
            title = f"{ep.policy.label} [{ep.budget_label}]"
            draw.text((7, 4), title, fill=(245, 248, 255, 255), font=font_bold)

            step_idx = min(max(frame - 1, 0), len(ep.vb) - 1)
            t_sec = frame * dt_sim
            vx_act = ep.vb[step_idx, 0]
            vx_tar = ep.vel_tar[step_idx, 0]
            if not survived and frame >= fail_step:
                status_txt = f"FAIL @ {fail_step * dt_sim:.2f}s"
                status_col = (255, 95, 95, 255)
            else:
                status_txt = f"RMSE {m['raw_rmse']:.3f} m/s"
                status_col = (120, 235, 145, 255) if m["success"] > 0.5 else (255, 210, 95, 255)

            sub = f"{regime_label} | t={t_sec:.2f}s | vx={vx_act:+.2f}/{vx_tar:+.2f}"
            draw.text((7, 20), sub, fill=(195, 210, 225, 255), font=font_reg)

            bbox = draw.textbbox((0, 0), status_txt, font=font_bold)
            tw = bbox[2] - bbox[0]
            draw.text((width - tw - 7, 4), status_txt, fill=status_col, font=font_bold)
            frames.append(img)
    finally:
        renderer.close()

    if shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as tmp:
            for idx, im in enumerate(frames):
                im.save(os.path.join(tmp, f"f_{idx:04d}.png"))
            pal = os.path.join(tmp, "palette.png")
            inp = os.path.join(tmp, "f_%04d.png")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-framerate", f"{actual_fps:.2f}", "-i", inp,
                    "-vf", "palettegen=max_colors=80:stats_mode=diff",
                    pal,
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-framerate", f"{actual_fps:.2f}", "-i", inp, "-i", pal,
                    "-lavfi", "paletteuse=dither=bayer:bayer_scale=2",
                    out_path,
                ],
                check=True,
            )
    else:
        dur_ms = int(round(1000.0 / actual_fps))
        frames[0].save(
            out_path,
            save_all=True,
            append_images=frames[1:],
            duration=dur_ms,
            loop=0,
            optimize=True,
        )
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"  Saved GIF: {out_path} ({len(frames)} frames @ {actual_fps:.0f} fps, {size_kb:.0f} KB)", flush=True)


def print_controls_and_status(
    policies: List[PolicySpec],
    active_idx: int,
    ic_idx: int,
    ics: dict,
    regime: str,
    budget_name: str,
    speed: float,
):
    """Print interactive keyboard bindings and active policy list to stdout."""
    vx, vy, _ = ics["cmd_vel"][ic_idx]
    wz = ics["cmd_ang_vel"][ic_idx, 2]
    print("\n" + "=" * 74)
    print(
        f"MuJoCo Policy Viewer | regime={regime} | budget={budget_name} | "
        f"IC #{ic_idx} (vx={vx:+.2f}, vy={vy:+.2f} m/s, wz={wz:+.2f} rad/s)"
    )
    print("Policies (press 1..9 or N/P to switch):")
    for idx, p in enumerate(policies):
        marker = ">>" if idx == active_idx else "  "
        print(f"  {marker} [{idx + 1}] {p.name:<16s} - {p.label}")
    print(
        f"Keys: [1-9] select policy | [N/P] next/prev policy | [[ / ]] prev/next IC | "
        f"[Space] pause | [R] restart | [,/.] step frame | [-/=] speed ({speed:.2f}x) | "
        f"[T] follow cam | [V] arrows | [H] help"
    )
    print("Overlays: green arrow = target velocity | blue arrow = actual velocity | red sphere = fall")
    print("=" * 74, flush=True)


def print_active_episode_banner(ep: EpisodeRollout, ics: dict):
    """Print summary metrics for the currently displayed episode."""
    m = ep.metrics
    vx, vy, _ = ics["cmd_vel"][ep.ic_idx]
    wz = ics["cmd_ang_vel"][ep.ic_idx, 2]
    verdict = (
        "SUCCESS"
        if m["success"] > 0.5
        else ("SURVIVED (RMSE >= 0.20)" if m["survived"] > 0.5 else f"FAILED at step {int(m['first_fail_step'])}/200")
    )
    print(
        f"\n>>> Playing: {ep.policy.name} ({ep.policy.label}) @ {ep.budget_label} | IC #{ep.ic_idx} "
        f"(cmd: vx={vx:+.2f}, vy={vy:+.2f}, wz={wz:+.2f})\n"
        f"    Result: {verdict} | rawRMSE={m['raw_rmse']:.4f} m/s | "
        f"penRMSE={m['penalized_rmse']:.4f} m/s | meanRew={m['mean_reward']:.3f}",
        flush=True,
    )


def main():
    """Launch an interactive MuJoCo viewer to inspect selectable policies on benchmark ICs (wc2975)."""
    parser = argparse.ArgumentParser(
        description="Interactive MuJoCo viewer for Flow-DIAL and Gaussian DIAL policies."
    )
    parser.add_argument(
        "--policies",
        type=str,
        default="default",
        help=(
            "'default' (gauss, flow_rho50, flow_cold_rho50, direct_flow, direct_flow_cold), "
            "'all', or comma-separated list from: " + ", ".join(POLICY_CATALOG.keys())
        ),
    )
    parser.add_argument(
        "--regime",
        type=str,
        default="nominal",
        choices=["nominal", "prior_shift", "model_error"],
        help="Evaluation regime: nominal (0 kg), prior_shift (+5 kg both), model_error (+5 kg robot only).",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="auto",
        choices=["auto", "nominal", "mismatch"],
        help="Benchmark IC set ('auto' picks nominal_50 for nominal, mismatch_25 for +5 kg).",
    )
    parser.add_argument("--ic-idx", type=int, default=0, help="Benchmark IC index.")
    parser.add_argument(
        "--budget",
        type=str,
        default="B256",
        choices=[b.name for b in BUDGET_LADDER],
        help="Sampling budget for MPC policies (direct_flow always runs at B0).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Evaluation seed (matches eval_*.py).")
    parser.add_argument("--warm-ckpt", type=str, default="checkpoints/flow_warm_residual.pkl")
    parser.add_argument("--cold-ckpt", type=str, default="checkpoints/flow_cold_absolute.pkl")
    parser.add_argument("--euler-steps", type=int, default=4)
    parser.add_argument("--n-avg-direct", type=int, default=1)
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Roll out all selected policies on the initial IC before opening the viewer.",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Initial playback speed multiplier.")
    parser.add_argument("--no-loop", action="store_true", help="Pause at end of episode instead of looping.")
    parser.add_argument("--no-arrows", action="store_true", help="Disable velocity arrow overlays.")
    parser.add_argument("--list-ics", action="store_true", help="Print benchmark IC table and exit.")
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Run rollouts and MuJoCo forward-kinematics check without opening a GUI window.",
    )
    parser.add_argument(
        "--save-gif-dir",
        type=str,
        default="",
        help="If set, render each selected policy on --ic-idx to a GIF in this directory and exit.",
    )
    parser.add_argument("--gif-width", type=int, default=384)
    parser.add_argument("--gif-height", type=int, default=272)
    parser.add_argument("--gif-fps", type=int, default=17)
    args = parser.parse_args()

    bench_cfg = ControlledBenchmarkConfig()
    suite_name = (
        ("nominal" if args.regime == "nominal" else "mismatch")
        if args.suite == "auto"
        else args.suite
    )
    ic_paths = ensure_benchmark_sets(cfg=bench_cfg)
    ics = load_benchmark_set(ic_paths[suite_name])

    if args.list_ics:
        print_ic_table(ics, suite_name)
        return

    n_ics = len(ics["qpos"])
    if not (0 <= args.ic_idx < n_ics):
        raise ValueError(f"--ic-idx must be in [0, {n_ics - 1}] for suite '{suite_name}'")

    policies = parse_policy_list(args.policies)
    budget_map = {b.name: b for b in BUDGET_LADDER}
    budget = budget_map[args.budget]

    os.makedirs(os.environ["JAX_COMPILATION_CACHE_DIR"], exist_ok=True)

    engine = PolicyRolloutEngine(
        bench_cfg=bench_cfg,
        budget=budget,
        regime=args.regime,
        ics=ics,
        seed=args.seed,
        warm_ckpt_path=args.warm_ckpt,
        cold_ckpt_path=args.cold_ckpt,
        euler_steps=args.euler_steps,
        n_avg_direct=args.n_avg_direct,
    )

    if args.preload or args.no_viewer or args.save_gif_dir:
        print(
            f"\nPre-rolling out {len(policies)} policies | suite={suite_name} IC #{args.ic_idx} | "
            f"regime={args.regime} | budget={budget.name} | seed={args.seed}"
        )
        for p in policies:
            engine.get_rollout(p, args.ic_idx)

    active_ep = engine.get_rollout(policies[0], args.ic_idx)

    # Load CPU MuJoCo model matching the Go2 scene used by MJX.
    model_path = get_model_path("unitree_go2", "mjx_scene_force.xml")
    mj_model = mujoco.MjModel.from_xml_path(str(model_path))
    mj_model.opt.timestep = bench_cfg.dt
    mj_data = mujoco.MjData(mj_model)
    base_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "base")

    if args.save_gif_dir:
        for p in policies:
            ep = engine.get_rollout(p, args.ic_idx)
            fname = f"{args.regime}_ic{args.ic_idx}_{ep.budget_label}_{p.name}.gif"
            render_episode_gif(
                mj_model=mj_model,
                mj_data=mj_data,
                base_id=base_id,
                ep=ep,
                regime=args.regime,
                extra_mass_kg=engine.extra_mass_kg,
                dt_sim=bench_cfg.dt,
                out_path=os.path.join(args.save_gif_dir, fname),
                width=args.gif_width,
                height=args.gif_height,
                fps=args.gif_fps,
                show_arrows=not args.no_arrows,
            )
        return

    if args.no_viewer:
        scn = mujoco.MjvScene(mj_model, maxgeom=64)
        for p in policies:
            ep = engine.get_rollout(p, args.ic_idx)
            mj_data.qpos[:] = ep.qpos[-1]
            mj_data.qvel[:] = ep.qvel[-1]
            mujoco.mj_forward(mj_model, mj_data)
            update_scene_overlays(
                scn, mj_data, base_id, ep, len(ep.qpos) - 1, engine.extra_mass_kg, not args.no_arrows
            )
        print("\nHeadless MuJoCo verification passed for all selected policies.")
        return

    # Shared playback state mutated only via lock from GLFW key callback.
    lock = threading.Lock()
    state = {
        "policy_idx": 0,
        "ic_idx": args.ic_idx,
        "frame": 0,
        "paused": False,
        "speed_idx": min(
            range(len(SPEED_PRESETS)), key=lambda i: abs(SPEED_PRESETS[i] - args.speed)
        ),
        "follow_cam": True,
        "show_arrows": not args.no_arrows,
        "dirty_rollout": False,
        "print_help": False,
    }

    def on_key(keycode: int):
        with lock:
            if ord("1") <= keycode <= ord("9"):
                idx = keycode - ord("1")
                if idx < len(policies):
                    state["policy_idx"] = idx
                    state["frame"] = 0
                    state["dirty_rollout"] = True
            elif keycode == ord("N"):
                state["policy_idx"] = (state["policy_idx"] + 1) % len(policies)
                state["frame"] = 0
                state["dirty_rollout"] = True
            elif keycode == ord("P"):
                state["policy_idx"] = (state["policy_idx"] - 1) % len(policies)
                state["frame"] = 0
                state["dirty_rollout"] = True
            elif keycode == ord("]"):
                state["ic_idx"] = (state["ic_idx"] + 1) % n_ics
                state["frame"] = 0
                state["dirty_rollout"] = True
            elif keycode == ord("["):
                state["ic_idx"] = (state["ic_idx"] - 1) % n_ics
                state["frame"] = 0
                state["dirty_rollout"] = True
            elif keycode == ord(" "):
                state["paused"] = not state["paused"]
            elif keycode == ord("R"):
                state["frame"] = 0
                state["paused"] = False
            elif keycode == ord(","):
                state["paused"] = True
                state["frame"] = max(0, state["frame"] - 1)
            elif keycode == ord("."):
                state["paused"] = True
                state["frame"] = min(len(active_ep.qpos) - 1, state["frame"] + 1)
            elif keycode == ord("-"):
                state["speed_idx"] = max(0, state["speed_idx"] - 1)
            elif keycode == ord("="):
                state["speed_idx"] = min(len(SPEED_PRESETS) - 1, state["speed_idx"] + 1)
            elif keycode == ord("T"):
                state["follow_cam"] = not state["follow_cam"]
            elif keycode == ord("V"):
                state["show_arrows"] = not state["show_arrows"]
            elif keycode == ord("H"):
                state["print_help"] = True

    print_controls_and_status(
        policies,
        0,
        args.ic_idx,
        ics,
        args.regime,
        budget.name,
        SPEED_PRESETS[state["speed_idx"]],
    )
    print_active_episode_banner(active_ep, ics)

    mj_data.qpos[:] = active_ep.qpos[0]
    mj_data.qvel[:] = active_ep.qvel[0]
    mujoco.mj_forward(mj_model, mj_data)

    dt_sim = bench_cfg.dt
    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = base_id
        viewer.cam.distance = 2.6
        viewer.cam.elevation = -22.0
        viewer.cam.azimuth = 135.0

        last_step_t = time.perf_counter()
        prev_follow = True

        while viewer.is_running():
            with lock:
                need_rollout = state["dirty_rollout"]
                p_idx = state["policy_idx"]
                ic_idx = state["ic_idx"]
                paused = state["paused"]
                speed = SPEED_PRESETS[state["speed_idx"]]
                follow_cam = state["follow_cam"]
                show_arrows = state["show_arrows"]
                want_help = state["print_help"]
                state["dirty_rollout"] = False
                state["print_help"] = False

            if want_help:
                print_controls_and_status(
                    policies, p_idx, ic_idx, ics, args.regime, budget.name, speed
                )

            if need_rollout:
                active_ep = engine.get_rollout(policies[p_idx], ic_idx)
                print_active_episode_banner(active_ep, ics)
                last_step_t = time.perf_counter()

            now = time.perf_counter()
            step_interval = dt_sim / speed
            with lock:
                if not paused and (now - last_step_t) >= step_interval:
                    n_frames = len(active_ep.qpos)
                    if state["frame"] + 1 < n_frames:
                        state["frame"] += 1
                    elif not args.no_loop:
                        state["frame"] = 0
                    else:
                        state["paused"] = True
                    last_step_t = now
                frame = min(state["frame"], len(active_ep.qpos) - 1)

            with viewer.lock():
                if follow_cam != prev_follow:
                    if follow_cam:
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                        viewer.cam.trackbodyid = base_id
                    else:
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    prev_follow = follow_cam

                mj_data.qpos[:] = active_ep.qpos[frame]
                mj_data.qvel[:] = active_ep.qvel[frame]
                mj_data.time = frame * dt_sim
                mujoco.mj_forward(mj_model, mj_data)
                update_scene_overlays(
                    viewer.user_scn,
                    mj_data,
                    base_id,
                    active_ep,
                    frame,
                    engine.extra_mass_kg,
                    show_arrows,
                )

            viewer.sync()
            time.sleep(0.005)


if __name__ == "__main__":
    main()
