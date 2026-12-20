"""Experiment and benchmark configurations for Flow-DIAL-MPC.

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class BudgetSpec:
    """Per-step trajectory evaluation budget: B_step = ndiffuse * (nsample + 1).

    Author: wc2975

    Inputs (attributes):
        name (str): Human-readable budget label (e.g., "B32" .. "B4098").
        nsample (int): Number of stochastic candidate rollouts per iteration.
        ndiffuse (int): Number of DIAL-MPC diffusion iterations L per step.

    Outputs (properties):
        evals_per_iter (int): Total rollouts per iteration (nsample + 1, incl. mean).
        b_step (int): Total rollouts per control step (ndiffuse * (nsample + 1)).
    """

    name: str
    nsample: int
    ndiffuse: int = 2

    @property
    def evals_per_iter(self) -> int:
        """Author: wc2975.

        Inputs:
            self (BudgetSpec): Budget specification instance.

        Outputs:
            int: Candidate evaluations per diffusion iteration (nsample + 1).

        Pseudo-code:
            return self.nsample + 1  # stochastic proposals plus deterministic mean
        """
        return self.nsample + 1

    @property
    def b_step(self) -> int:
        """Author: wc2975.

        Inputs:
            self (BudgetSpec): Budget specification instance.

        Outputs:
            int: Total rollout evaluations per ordinary control step.

        Pseudo-code:
            return self.ndiffuse * (self.nsample + 1)
        """
        return self.ndiffuse * (self.nsample + 1)

    def physics_steps_per_control_step(self, hsample: int) -> int:
        """Author: wc2975.

        Inputs:
            hsample (int): Planning horizon length H in control steps.

        Outputs:
            int: Total MJX physics step evaluations per control step.

        Pseudo-code:
            return self.b_step * (hsample + 1)
        """
        return self.b_step * (hsample + 1)


BUDGET_LADDER: Tuple[BudgetSpec, ...] = (
    BudgetSpec(name="B32", nsample=15, ndiffuse=2),
    BudgetSpec(name="B64", nsample=31, ndiffuse=2),
    BudgetSpec(name="B128", nsample=63, ndiffuse=2),
    BudgetSpec(name="B256", nsample=127, ndiffuse=2),
    BudgetSpec(name="B512", nsample=255, ndiffuse=2),
    BudgetSpec(name="B1024", nsample=511, ndiffuse=2),
    BudgetSpec(name="B2048", nsample=1023, ndiffuse=2),
    BudgetSpec(name="B4098", nsample=2048, ndiffuse=2),
)


@dataclass(frozen=True)
class NativeReproConfig:
    """Upstream unitree_go2_trot.yaml parameters (dial-mpc commit 871c84f).

    Author: wc2975

    Inputs/Outputs:
        Immutable dataclass holding the exact upstream Go2 trot rollout,
        horizon (H=16, 5 knots), and diffusion hyperparameters for profiling.
    """

    env_name: str = "unitree_go2_walk"
    seed: int = 0
    n_steps: int = 400
    nsample: int = 2048
    hsample: int = 16
    hnode: int = 4  # 5 knots (hnode + 1)
    ndiffuse: int = 2
    ndiffuse_init: int = 10
    temp_sample: float = 0.05
    horizon_diffuse_factor: float = 0.9
    traj_diffuse_factor: float = 0.5
    sigma_scale: float = 1.0
    dt: float = 0.02
    timestep: float = 0.02
    leg_control: str = "torque"
    action_scale: float = 1.0
    default_vx: float = 0.8
    default_vy: float = 0.0
    default_vyaw: float = 0.0
    ramp_up_time: float = 1.0
    gait: str = "trot"


@dataclass(frozen=True)
class ControlledBenchmarkConfig:
    """Shared velocity-tracking benchmark (H=20, 4 knots, L=2, 200 steps).

    Author: wc2975

    Inputs/Outputs:
        Immutable dataclass storing all controlled benchmark parameters:
        horizon/spline geometry, velocity command ranges, IC perturbation
        scales, +5 kg payload mismatch setting, success/penalty thresholds,
        and cluster-bootstrap inference parameters.
    """

    env_name: str = "unitree_go2_walk"
    n_steps: int = 200
    hsample: int = 20
    hnode: int = 3  # 4 knots (hnode + 1)
    ndiffuse: int = 2
    ndiffuse_init: int = 10
    temp_sample: float = 0.05
    horizon_diffuse_factor: float = 0.9
    traj_diffuse_factor: float = 0.5
    sigma_scale: float = 1.0
    dt: float = 0.02
    timestep: float = 0.02
    leg_control: str = "torque"
    action_scale: float = 1.0
    ramp_up_time: float = 0.5
    gait: str = "trot"

    vx_range: Tuple[float, float] = (-0.5, 1.0)
    vy_range: Tuple[float, float] = (-0.35, 0.35)
    vyaw_range: Tuple[float, float] = (-0.8, 0.8)

    init_joint_noise_std: float = 0.04
    init_vel_noise_std: float = 0.08
    init_yaw_range: Tuple[float, float] = (-0.3, 0.3)

    n_nominal_ics: int = 50
    n_mismatch_ics: int = 25
    eval_seeds: Tuple[int, ...] = (0, 1, 2)
    mismatch_extra_mass_kg: float = 5.0

    tracking_eps: float = 0.20
    failure_penalty_mult: float = 2.0

    min_success_diff: float = -0.05
    max_rmse_ratio: float = 1.10
    bootstrap_n_resamples: int = 10000
    bootstrap_alpha: float = 0.05
