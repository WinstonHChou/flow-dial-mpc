# Flow-DIAL-MPC

Code, trained checkpoints, benchmark sets, and evaluation artifacts for:

**Can Learned Proposals Reduce the Sampling Cost of Full-Order Legged MPC? An Empirical Study of Conditional Flow-Matching Priors for DIAL-MPC**  
Winston Wei-Han Chou (Columbia University)

## Overview

Full-order sampling-based MPC (DIAL-MPC) for quadruped locomotion spends ~90.5% of per-step wall-clock time rolling out candidate trajectories through MuJoCo/MJX. This repository investigates replacing part of the first-iteration Gaussian proposal in DIAL-MPC with conditional optimal-transport flow-matching (OT-CFM) priors over the 3 free future knots (`36` dimensions) of the 4-knot spline control sequence (`Hnode = 3`, `12` joints) for Unitree Go2 trotting.

We compare two flow parameterizations injected at iteration `i = 0` with mixture fraction `rho` (keeping the remaining `1 - rho` samples Gaussian and all subsequent diffusion iterations unchanged):

- **`warm_residual`**: predicts 36-D residual spline knot corrections around the shifted warm-start sequence (`y_dial[1:] - y_ref[1:]`), conditioned on the 89-D robot state/command/gait-phase context plus the 48-D warm-start spline `y_ref` (`137`-D total).
- **`cold_absolute`**: predicts 36-D absolute free spline knots (`y_dial[1:]`) directly from the 89-D state, command, and gait-phase context without `y_ref`.

## Repository Layout

```text
flow-dial-mpc/
├── flow_dial/                  # Core library
│   ├── config.py               # Budget ladder (B0..B4098) and benchmark constants
│   ├── env.py                  # Unitree Go2 MJX wrapper (supports +mass payload)
│   ├── benchmarks.py           # Fixed 50-IC nominal and 25-IC mismatch sets
│   ├── features.py             # State/command/gait-phase context encoding
│   ├── flow_model.py           # Conditional MLP flow model, training, Euler sampler
│   ├── planner.py              # Headless DIAL-MPC & Flow-DIAL batched JAX runners
│   └── metrics.py              # Episode scoring and paired cluster bootstrap CIs
├── scripts/                    # Experiment and plotting entry points
│   ├── reproduce_native_trot.py
│   ├── eval_baseline.py
│   ├── collect_data.py
│   ├── train_flow.py
│   ├── eval_offline.py
│   ├── eval_nominal.py
│   ├── eval_mismatch.py
│   ├── plot_baseline.py
│   ├── plot_offline.py
│   ├── plot_nominal.py
│   ├── plot_mismatch.py
│   ├── reproduce.sh            # End-to-end containerized reproduction runner
│   └── verify_repro.py         # Artifact and metric verification script
├── checkpoints/                # Trained flow checkpoints & training histories
├── data/
│   ├── benchmarks/             # nominal_50.npz, mismatch_25.npz
│   └── results/                # Saved summaries and per-episode evaluation grids
├── figures/                    # Generated publication figures (PNG + PDF)
├── Dockerfile                  # CUDA 12 multi-arch image (amd64 / arm64)
└── docker-compose.yml          # GPU-enabled container launcher
```

## Setup

### Option A: Docker (CUDA 12 + NVIDIA Container Toolkit)

Requires a CUDA 12+ host driver and NVIDIA Container Toolkit (`--gpus all`). The image supports both `x86_64` and `arm64`.

```bash
docker build -t flow-dial-mpc:cuda12 .

# Verify GPU visibility inside the container:
docker run --rm --gpus all --ipc=host flow-dial-mpc:cuda12 \
  python -c "import jax; print(jax.__version__, jax.devices())"

# Run structured reproduction (outputs written to ./repro_out/<mode>, preserving reference data/):
#   mode = smoke (mini end-to-end pipeline test)
#   mode = eval  (full benchmark evaluation using released checkpoints)
#   mode = full  (full from-scratch teacher collection, training, evaluation, and plots)
docker run --rm --gpus all --ipc=host \
  -v "$(pwd)/repro_out:/workspace/repro_out" \
  -v "$(pwd)/.jax_cache_docker:/workspace/.jax_cache" \
  flow-dial-mpc:cuda12 \
  bash scripts/reproduce.sh smoke
```

With Docker Compose:

```bash
docker compose build
docker compose run --rm flow-dial bash scripts/reproduce.sh smoke
```

Wall-clock runtimes for `scripts/reproduce.sh` on a single NVIDIA GB10 (including cold XLA compilation into `.jax_cache_docker`):

| Mode | Scope | Runtime (GB10) |
| :--- | :--- | ---: |
| `smoke` | End-to-end 8-stage pipeline check (native repro, mini baseline/nominal/mismatch `2 ICs x 1 seed`, `20` teacher episodes at `N=512`, 5-epoch OT-CFM training + offline eval, all 6 figures, artifact check) | ~16–18 min cold (~12 min warm cache) |
| `eval` | Full nominal (`50 ICs x 3 seeds`) + `+5 kg` mismatch (`25 ICs x 3 seeds`) evaluation using released checkpoints + all 6 figures & 79-cell metric verification | ~6.1 hr (measured) |
| `full` | Complete from-scratch reproduction (`1,000` `B4098` teacher episodes ~4.1 hr, OT-CFM training + offline eval ~2 min, full evaluation ~6.1 hr, figures & verification) | ~10.5 hr (estimated) |

**Logging, resumability, and verification:** `scripts/reproduce.sh` writes isolated artifacts to `repro_out/<mode>/` (without modifying `data/results/` or `checkpoints/`), logs full output to `repro_out/<mode>/repro.log`, and resumes automatically by skipping completed teacher/evaluation shards. Stage 7 runs `scripts/verify_repro.py` to check all expected files and figures and, in `eval`/`full` modes, verifies all 79 benchmark cells against `data/results/` via 95% cluster-bootstrap CI overlap plus absolute guardrails (`|dSucc| <= 10 pp`, `|dRMSE| <= 0.025` for `eval`; `12 pp` / `0.040` for `full`) to account for float32/XLA contact sensitivity across CUDA environments. Both `smoke` and `eval` (`79/79` cells passing 95% CI overlap) have been verified end-to-end inside `flow-dial-mpc:cuda12`.

### Option B: Conda / Virtualenv (Local)

Tested with Python 3.10, CUDA 12, and JAX 0.6.2.

```bash
conda create -n flow-dial python=3.10 -y
conda activate flow-dial

# Pin packaging tools for legacy setup.py compatibility and install CUDA 12 JAX:
pip install --upgrade "pip<26" "setuptools<76" wheel
pip install "jax[cuda12]==0.6.2"

# Install pinned dependencies and dial-mpc (clone + editable install required by upstream setup.py):
pip install -r requirements.txt
git clone https://github.com/LeCAR-Lab/dial-mpc.git ../dial-mpc
git -C ../dial-mpc checkout 871c84f1cefbe9fa9d83a06b05ab4f0243c1a05c
pip install --no-deps -e ../dial-mpc

# Install this package in editable mode:
pip install -e . --no-deps
```

On unified-memory or limited-VRAM GPUs, disable XLA preallocation before running JAX scripts:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

## Quick Reproduction of Figures

All evaluation summaries, per-episode grids, and training histories are included in `data/results/` and `checkpoints/`. To regenerate all figures in `figures/`:

```bash
python -m scripts.plot_baseline
python -m scripts.plot_offline
python -m scripts.plot_nominal
python -m scripts.plot_mismatch
```

## Full Experiment Reproduction

### 1. Native Go2 Trot Timing Profile

Reproduces the upstream Go2 trot config (`N=2048, L=2, B=4098`) and profiles per-step MJX rollout share:

```bash
python -m scripts.reproduce_native_trot
```

### 2. Gaussian DIAL-MPC Budget Sweep (Nominal 50 ICs x 3 Seeds)

Evaluates the controlled Gaussian baseline across `B32` through `B4098`:

```bash
python -m scripts.eval_baseline --budgets B32,B64,B128,B256,B512,B1024,B2048,B4098
```

### 3. Teacher Data Collection & Flow Training

Collect 1,000 successful teacher episodes (`N=2048, L=2`, ~200k state-action pairs at 199 transitions/episode) and train both flow parameterizations:

```bash
python -m scripts.collect_data --target-success 1000 --out-dir data/teacher
python -m scripts.train_flow --mode warm_residual --shard-dir data/teacher/shards --out-dir checkpoints
python -m scripts.train_flow --mode cold_absolute --shard-dir data/teacher/shards --out-dir checkpoints
python -m scripts.eval_offline --probe-dir data/teacher/val_probes
```

Pre-trained checkpoints are provided in `checkpoints/flow_warm_residual.pkl` and `checkpoints/flow_cold_absolute.pkl`, so steps 4 and 5 can be run directly without collecting teacher data.

### 4. Nominal Flow-DIAL Evaluation (50 ICs x 3 Seeds)

```bash
# Primary warm_residual arms (rho = 0.50, 0.25, 0.75) and direct open-loop (B0):
python -m scripts.eval_nominal --arm flow_rho50 --rho 0.50 --ckpt checkpoints/flow_warm_residual.pkl --budgets B64,B128,B256,B512,B1024,B2048
python -m scripts.eval_nominal --arm flow_rho25 --rho 0.25 --ckpt checkpoints/flow_warm_residual.pkl --budgets B128,B512,B2048
python -m scripts.eval_nominal --arm flow_rho75 --rho 0.75 --ckpt checkpoints/flow_warm_residual.pkl --budgets B128,B512,B2048
python -m scripts.eval_nominal --arm direct_flow --ckpt checkpoints/flow_warm_residual.pkl --budgets B0

# Cold-absolute ablation:
python -m scripts.eval_nominal --arm flow_cold_rho50 --rho 0.50 --ckpt checkpoints/flow_cold_absolute.pkl --budgets B32,B64,B128,B512
python -m scripts.eval_nominal --arm direct_flow_cold --ckpt checkpoints/flow_cold_absolute.pkl --budgets B0

# Gaussian execute-best & diversity ablations:
python -m scripts.eval_nominal --arm gauss_best --budgets B128,B512,B2048
python -m scripts.eval_nominal --arm gauss_div --budgets B128,B512

# Merge shards and compute paired cluster-bootstrap CIs against B4098 Gaussian:
python -m scripts.eval_nominal --merge-only
```

### 5. Zero-Retrain `+5 kg` Payload Mismatch Evaluation (25 ICs x 3 Seeds)

Two regimes are evaluated using the nominal-trained checkpoints unchanged:
- `prior_shift`: both planner model and plant carry `+5 kg` (tests proposal distribution shift).
- `model_error`: planner assumes nominal `0 kg` mass while the plant carries `+5 kg` (tests sim-to-real dynamics mismatch).

```bash
for regime in prior_shift model_error; do
  python -m scripts.eval_mismatch --regime $regime --arm gauss --budgets B64,B128,B256,B512,B1024,B2048,B4098
  python -m scripts.eval_mismatch --regime $regime --arm flow_rho50 --rho 0.50 --ckpt checkpoints/flow_warm_residual.pkl --budgets B64,B128,B256,B512,B1024,B2048
  python -m scripts.eval_mismatch --regime $regime --arm flow_cold_rho50 --rho 0.50 --ckpt checkpoints/flow_cold_absolute.pkl --budgets B64,B128,B256,B512,B1024,B2048
  python -m scripts.eval_mismatch --regime $regime --arm flow_rho25 --rho 0.25 --ckpt checkpoints/flow_warm_residual.pkl --budgets B128
  python -m scripts.eval_mismatch --regime $regime --arm flow_rho75 --rho 0.75 --ckpt checkpoints/flow_warm_residual.pkl --budgets B128
  python -m scripts.eval_mismatch --regime $regime --arm flow_rho100 --rho 1.00 --ckpt checkpoints/flow_warm_residual.pkl --budgets B128
  python -m scripts.eval_mismatch --regime $regime --arm direct_flow --ckpt checkpoints/flow_warm_residual.pkl --budgets B0
  python -m scripts.eval_mismatch --regime $regime --arm direct_flow_cold --ckpt checkpoints/flow_cold_absolute.pkl --budgets B0
done
python -m scripts.eval_mismatch --merge-only
```

## Summary of Main Results

### Nominal Tracking (`50 ICs x 3 seeds`, `150` episodes per cell)

| Method | Budget | Success (%) | Penalized RMSE (m/s) | Step Time (ms) |
| :--- | :--- | ---: | ---: | ---: |
| Gaussian DIAL | `B4098` | 96.0 | 0.0662 | 61.07 |
| Gaussian DIAL | `B256` | 80.0 | 0.1100 | 28.97 |
| Gaussian DIAL | `B64` | 34.7 | 0.2252 | 26.54 |
| Gaussian DIAL | `B32` | 12.0 | 0.2974 | 26.18 |
| Flow-DIAL (`warm_residual`, `rho=0.50`) | `B256` | 99.3 | 0.0645 | 29.71 |
| Flow-DIAL (`warm_residual`, `rho=0.50`) | `B64` | 97.3 | 0.0746 | 26.62 |
| Flow-DIAL (`cold_absolute`, `rho=0.50`) | `B128` | 100.0 | 0.0629 | 27.65 |
| Flow-DIAL (`cold_absolute`, `rho=0.50`) | `B32` | 100.0 | 0.0642 | 26.87 |
| Direct Flow (`warm_residual`, open-loop) | `B0` | 6.0 | 0.3236 | 2.08 |
| Direct Flow (`cold_absolute`, open-loop) | `B0` | 85.3 | 0.1063 | 2.32 |

### `+5 kg` Payload Mismatch (`25 ICs x 3 seeds`, `75` episodes per cell, zero retraining)

| Regime | Method | `B64` Succ (%) | `B512` Succ (%) | `B2048` Succ (%) | `B2048` penRMSE (m/s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `prior_shift` | Gaussian DIAL | 22.7 | 86.7 | 96.0 | 0.0668 |
| `prior_shift` | Flow-DIAL (`warm_residual`, `rho=0.50`) | 89.3 | 96.0 | 98.7 | 0.0666 |
| `prior_shift` | Flow-DIAL (`cold_absolute`, `rho=0.50`) | 96.0 | 94.7 | 98.7 | 0.0661 |
| `model_error` | Gaussian DIAL | 2.7 | 54.7 | 84.0 | 0.0894 |
| `model_error` | Flow-DIAL (`warm_residual`, `rho=0.50`) | 78.7 | 96.0 | 98.7 | 0.0600 |
| `model_error` | Flow-DIAL (`cold_absolute`, `rho=0.50`) | 80.0 | 93.3 | 96.0 | 0.0666 |

Direct open-loop flow (`B0`, `cold_absolute`) drops to `30.7%` (`prior_shift`) and `29.3%` (`model_error`), demonstrating the role of online MJX refinement under dynamics shift.

## Acknowledgments

Built on [DIAL-MPC](https://github.com/LeCAR-Lab/dial-mpc) (Xue et al., 2024) and [MuJoCo / MJX](https://mujoco.org/).

## License

Apache License 2.0. See [LICENSE](LICENSE).
