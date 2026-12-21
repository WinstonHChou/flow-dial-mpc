# Flow-DIAL-MPC

Code, trained checkpoints, benchmark sets, and evaluation artifacts for:

**Can Learned Proposals Reduce the Sampling Cost of Full-Order Legged MPC? An Empirical Study of Conditional Flow-Matching Priors for DIAL-MPC**  
Winston Wei-Han Chou (UNI: `wc2975`, Columbia University)

**Presentation Video (3 min):** https://youtu.be/Xa1A3C4fFEc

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
│   ├── reproduce.sh            # Unified containerized reproduction runner (smoke/eval/full)
│   ├── run_train.sh            # Zero-intervention main TRAINING script
│   ├── run_eval.sh             # Zero-intervention main INFERENCE / TESTING script
│   ├── verify_repro.py         # Artifact and 79-cell metric verification script
│   └── visualize_mujoco.py     # Interactive MuJoCo 3D viewer for all policies on benchmark ICs
├── checkpoints/                # Trained flow checkpoints & training histories
├── data/
│   ├── benchmarks/             # nominal_50.npz, mismatch_25.npz (frozen IC sets)
│   ├── results/                # Saved summaries and per-episode evaluation grids
│   └── teacher/                # Teacher shards + val_probes (bundled in .tgz; gitignored on GitHub)
├── figures/                    # Generated publication figures (PNG + PDF) and MuJoCo demo GIFs (demos/)
├── Dockerfile                  # CUDA 12 multi-arch image (amd64 / arm64)
└── docker-compose.yml          # GPU-enabled container launcher (headless `flow-dial` & X11 `flow-dial-gui`)
```

## Authorship & Files Touched (`wc2975`)

All source files in this repository were written from scratch by **Winston Wei-Han Chou (`wc2975`)**; upstream open-source libraries (including `LeCAR-Lab/dial-mpc`) are installed unmodified as external dependencies. Every authored file includes `wc2975` author tags along with docstrings detailing inputs, outputs, and algorithmic steps (searchable via `grep -rn "wc2975" flow_dial/ scripts/`):

- **Core library (`flow_dial/`):** `__init__.py`, `config.py`, `env.py`, `benchmarks.py`, `features.py`, `flow_model.py`, `planner.py`, `metrics.py`.
- **Experiment, plotting, & orchestration scripts (`scripts/`):** `__init__.py`, `reproduce_native_trot.py`, `eval_baseline.py`, `collect_data.py`, `train_flow.py`, `eval_offline.py`, `eval_nominal.py`, `eval_mismatch.py`, `plot_baseline.py`, `plot_offline.py`, `plot_nominal.py`, `plot_mismatch.py`, `verify_repro.py`, `visualize_mujoco.py`, `run_train.sh`, `run_eval.sh`, `reproduce.sh`.
- **Packaging & containerization:** `Dockerfile`, `docker-compose.yml`, `pyproject.toml`, `requirements.txt`, `README.md`.

## Open-Source Software & Data Provenance

### External Open-Source Code Used (Unmodified)

- **[DIAL-MPC](https://github.com/LeCAR-Lab/dial-mpc)** (Xue et al., 2024; pinned commit `871c84f1cefbe9fa9d83a06b05ab4f0243c1a05c`): upstream `UnitreeGo2Env` base class, `unitree_go2_trot.yaml`, utility functions, and the Unitree Go2 MJCF scene (`mjx_scene_force.xml`, derived from **[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)**). Subclassed cleanly in `flow_dial/env.py` without modifying upstream files.
- **[MuJoCo / MJX](https://github.com/google-deepmind/mujoco)** (`3.2.5`) & **[Brax](https://github.com/google/brax)** (`0.10.5`): GPU-accelerated rigid-body contact simulation.
- **[JAX](https://github.com/jax-ml/jax)** (`0.6.2`), **[Flax](https://github.com/google/flax)** (`0.10.7`), **[Optax](https://github.com/google-deepmind/optax)** (`0.2.8`): JIT-compiled planning, `VelocityMLP` neural network, and AdamW optimization.
- **[jax-cosmo](https://github.com/DifferentiableUniverseInitiative/jax_cosmo)** (`0.1.0`): differentiable `InterpolatedUnivariateSpline` for knot-to-horizon spline interpolation.
- **[NumPy](https://numpy.org/)** (`1.26.4`), **[SciPy](https://scipy.org/)** (`1.15.3`), **[Matplotlib](https://matplotlib.org/)** (`3.10.9`), **[SciencePlots](https://github.com/garrettj403/SciencePlots)** (`2.2.2`): bootstrap inference and figure generation.

### Data & Pre-Trained Models Included

All datasets are **synthetically generated in MuJoCo/MJX** (no external dataset is required):

- **Benchmark Initial-Condition Sets (`data/benchmarks/`):** deterministic frozen IC sets generated by `flow_dial/benchmarks.py` — `nominal_50.npz` (50 ICs, seed `202601`) and `mismatch_25.npz` (25 ICs, seed `202602`).
- **Teacher Dataset (`data/teacher/`, bundled in the `.tgz` submission archive):** 1,001 successful full-budget (`B4098`) DIAL-MPC teacher episodes (`shards/`, 199,199 transitions split 901 train / 100 val), 500 held-out MJX validation state snapshots (`val_probes/`), and `collection_status.json` (~144 MB total; gitignored in the GitHub repo and reproducible via `python -m scripts.collect_data`).
- **Pre-Trained Models (`checkpoints/`):** `flow_warm_residual.pkl` (672,868 params, 2.6 MB), `flow_cold_absolute.pkl` (648,292 params, 2.5 MB), and their epoch-by-epoch training histories (`train_summary_*.json`).
- **Reference Evaluation Data (`data/results/` & `figures/`):** complete summary JSONs, per-episode `(N_ic, N_seeds)` metric grids (`.npz`), and all 6 publication figures (`PNG` + `PDF`).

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

## Zero-Intervention Main Scripts (Training & Inference/Testing)

Two dedicated entry points run training and inference/testing end-to-end with no manual intervention (locally or inside `flow-dial-mpc:cuda12`):

```bash
# 1. Main TRAINING script (reuses bundled data/teacher/ if present -> ~2 min;
#    otherwise automatically collects 1,000 B4098 teacher episodes -> ~4.1 hr):
#    Trains warm_residual + cold_absolute OT-CFM, runs offline MJX eval, plots Fig. 3.
bash scripts/run_train.sh [out_dir] [teacher_dir]
# Example (uses default out_dir=repro_out/train, teacher_dir=data/teacher):
bash scripts/run_train.sh

# 2. Main INFERENCE / TESTING script:
#    Runs native profiling, full nominal (50 ICs x 3 seeds) & +5 kg mismatch (25 ICs x 3 seeds),
#    regenerates all 6 figures, and runs 79-cell metric verification (~6.1 hr on GB10).
bash scripts/run_eval.sh [out_dir]

#    Fast ~16-min end-to-end smoke test (all 8 stages):
bash scripts/run_eval.sh --smoke

#    To evaluate checkpoints trained by run_train.sh instead of released checkpoints/:
WARM_CKPT=repro_out/train/checkpoints/flow_warm_residual.pkl \
COLD_CKPT=repro_out/train/checkpoints/flow_cold_absolute.pkl \
  bash scripts/run_eval.sh repro_out/eval_retrained
```

## Quick Reproduction of Figures

All evaluation summaries, per-episode grids, and training histories are included in `data/results/` and `checkpoints/`. To regenerate all figures in `figures/`:

```bash
python -m scripts.plot_baseline
python -m scripts.plot_offline
python -m scripts.plot_nominal
python -m scripts.plot_mismatch
```

## Interactive MuJoCo Policy Viewer

`scripts/visualize_mujoco.py` launches a live `mujoco.viewer` window (or exports offscreen GIFs via `--save-gif-dir`) to inspect any policy (`gauss`, `gauss_best`, `flow_rho25`, `flow_rho50`, `flow_rho75`, `flow_rho100`, `flow_cold_rho50`, `direct_flow`, `direct_flow_cold`) on the frozen benchmark initial conditions (`nominal_50.npz` or `mismatch_25.npz`) under `nominal`, `prior_shift`, or `model_error` regimes. Policies are rolled out in MJX on demand and cached in memory so switching policies or revisiting ICs is instantaneous.

### Example Rollouts (`--suite nominal --budget B256 --ic-idx 3`)

High-speed forward turn command (`vx = +0.845 m/s`, `vy = -0.066 m/s`, `wz = -0.640 rad/s`, `seed = 0`). Green arrow = commanded planar velocity, blue arrow = actual planar velocity, orange torso box = `+5 kg` payload, red sphere = termination detected.

**Nominal (`0 kg` plant & planner):**

| Gaussian DIAL (`B256`) | Flow-DIAL Warm (`B256`, `rho=0.50`) | Flow-DIAL Cold (`B256`, `rho=0.50`) | Direct Flow Warm (`B0`, open-loop) | Direct Flow Cold (`B0`, open-loop) |
| :---: | :---: | :---: | :---: | :---: |
| ![Nominal Gaussian DIAL B256](figures/demos/nominal_ic3_B256_gauss.gif) | ![Nominal Flow-DIAL Warm B256](figures/demos/nominal_ic3_B256_flow_rho50.gif) | ![Nominal Flow-DIAL Cold B256](figures/demos/nominal_ic3_B256_flow_cold_rho50.gif) | ![Nominal Direct Flow Warm B0](figures/demos/nominal_ic3_B0_direct_flow.gif) | ![Nominal Direct Flow Cold B0](figures/demos/nominal_ic3_B0_direct_flow_cold.gif) |

**Model Error (`+5 kg` robot, `0 kg` planner & untrained nominal prior):**

| Gaussian DIAL (`B256`) | Flow-DIAL Warm (`B256`, `rho=0.50`) | Flow-DIAL Cold (`B256`, `rho=0.50`) | Direct Flow Warm (`B0`, open-loop) | Direct Flow Cold (`B0`, open-loop) |
| :---: | :---: | :---: | :---: | :---: |
| ![Model Error Gaussian DIAL B256](figures/demos/model_error_ic3_B256_gauss.gif) | ![Model Error Flow-DIAL Warm B256](figures/demos/model_error_ic3_B256_flow_rho50.gif) | ![Model Error Flow-DIAL Cold B256](figures/demos/model_error_ic3_B256_flow_cold_rho50.gif) | ![Model Error Direct Flow Warm B0](figures/demos/model_error_ic3_B0_direct_flow.gif) | ![Model Error Direct Flow Cold B0](figures/demos/model_error_ic3_B0_direct_flow_cold.gif) |

To regenerate these GIFs headlessly (works locally or via `docker compose run --rm flow-dial ...`):

```bash
python -m scripts.visualize_mujoco --regime nominal --suite nominal --budget B256 --ic-idx 3 \
  --policies default --save-gif-dir figures/demos
python -m scripts.visualize_mujoco --regime model_error --suite nominal --budget B256 --ic-idx 3 \
  --policies default --save-gif-dir figures/demos
```

### Option A: Docker (Docker Compose or `docker run` with X11 Forwarding)

#### With Docker Compose (recommended)

`docker-compose.yml` defines a dedicated `flow-dial-gui` service pre-configured with GPU passthrough, `MUJOCO_GL=glfw`, host X11 socket/`XAUTHORITY` mounts, and a persistent `.jax_cache_docker` cache:

```bash
# Build (if not already built):
docker compose build flow-dial-gui

# List benchmark ICs (no display needed):
docker compose run --rm flow-dial python -m scripts.visualize_mujoco --list-ics

# Nominal benchmark — default 5 core policies (switch with keys 1-5 or N/P):
docker compose run --rm flow-dial-gui \
  python -m scripts.visualize_mujoco --policies default --budget B128 --ic-idx 0

# +5 kg payload model-error demo (0 kg planner, +5 kg robot; IC #0 @ B128):
docker compose run --rm flow-dial-gui \
  python -m scripts.visualize_mujoco --regime model_error \
    --policies gauss,flow_rho50,flow_cold_rho50,direct_flow --budget B128 --ic-idx 0

# All 9 policies (add --preload to roll out all policies on the initial IC up front):
docker compose run --rm flow-dial-gui \
  python -m scripts.visualize_mujoco --policies all --budget B256 --ic-idx 3
```

#### With `docker run` directly

If you prefer plain `docker run` (overriding the image's default headless `MUJOCO_GL=osmesa`):

```bash
XAUTH_FILE="${XAUTHORITY:-$HOME/.Xauthority}"

docker run --rm --gpus all --ipc=host --net=host \
  -e DISPLAY="${DISPLAY:-:0}" \
  -e MUJOCO_GL=glfw \
  -e XAUTHORITY=/tmp/.Xauthority \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "${XAUTH_FILE}:/tmp/.Xauthority:ro" \
  -v "$(pwd)/.jax_cache_docker:/workspace/.jax_cache" \
  flow-dial-mpc:cuda12 \
  python -m scripts.visualize_mujoco --policies default --budget B128 --ic-idx 0
```

> **Note:** If your X11 setup does not use an `Xauthority` file, run `xhost +local:docker` on the host before launching (and `xhost -local:docker` afterward), and drop the `XAUTHORITY` mount/env var. For headless verification without a display, use `docker compose run --rm flow-dial python -m scripts.visualize_mujoco --no-viewer ...`.

### Option B: Local (Conda / Virtualenv)

With your local `flow-dial` (or `mpc_ws`) environment activated:

```bash
# Inspect available benchmark ICs and target velocity commands:
python -m scripts.visualize_mujoco --list-ics

# Nominal benchmark — default 5 core policies (gauss, flow_rho50, flow_cold_rho50, direct_flow, direct_flow_cold):
python -m scripts.visualize_mujoco --policies default --budget B128 --ic-idx 0

# +5 kg payload model-error comparison:
python -m scripts.visualize_mujoco --regime model_error \
  --policies gauss,flow_rho50,flow_cold_rho50,direct_flow --budget B128 --ic-idx 0

# All 9 policies (add --preload to roll out every policy on the initial IC before opening the window):
python -m scripts.visualize_mujoco --policies all --budget B256 --ic-idx 3
```

### Viewer Controls & Overlays

- **Switch policy / IC:** `1`–`9` select policy · `N` / `P` next/previous policy · `[` / `]` previous/next benchmark IC
- **Playback:** `Space` pause/resume · `R` restart episode · `,` / `.` step frame backward/forward · `-` / `=` playback speed (`0.25x`–`2.0x`)
- **Camera & HUD:** `T` toggle follow-camera vs free camera · `V` toggle velocity arrows · `H` print controls/status in terminal
- **3D overlays:** Green arrow = commanded planar velocity · Blue arrow = actual planar velocity · Orange torso box = `+5 kg` payload (`prior_shift` / `model_error`) · Red sphere above torso = fall / termination detected.

## Script Execution Order & Detailed Arguments

All experiment scripts live in `scripts/` and are invoked as Python modules (`python -m scripts.<name>`) in the following order:

| Order | Script | Role | Key CLI Arguments & Defaults |
| :---: | :--- | :--- | :--- |
| 1 | `scripts/reproduce_native_trot.py` | Profile upstream Go2 trot (`B4098`) rollout share | `--out-dir` (`data/results`) |
| 2 | `scripts/eval_baseline.py` | Gaussian DIAL-MPC nominal budget sweep (`B32`..`B4098`) | `--n-ics` (`50`), `--seeds` (`0,1,2`), `--budgets` (`B32..B4098`), `--out-dir` (`data/results`), `--out-name` (`baseline_dial`), `--execute-best` (flag), `--extra-mass` (`0.0`), `--batch-size` (`0`=auto), `--ic-start` (`0`), `--ic-end` (`-1`), `--overwrite` (flag), `--merge-only` (flag) |
| 3 | `scripts/collect_data.py` | Collect sharded `B4098` teacher trajectories & val MJX probes | `--target-success` (`1000`), `--max-shards` (`0`=unlimited), `--batch-size` (`5`), `--nsample` (`2048`), `--base-seed` (`300000`), `--out-dir` (`data/teacher`) |
| 4 | `scripts/train_flow.py` | Train `warm_residual` or `cold_absolute` OT-CFM `VelocityMLP` | `--mode` (`warm_residual`\|`cold_absolute`), `--shard-dir` (`data/teacher/shards`), `--out-dir` (`checkpoints`), `--tag` (`""`), `--max-shards` (`0`), `--hidden-dim` (`512`), `--num-layers` (`3`), `--epochs` (`80`), `--batch-size` (`1024`), `--lr` (`3e-4`), `--weight-decay` (`1e-4`), `--seed` (`42`) |
| 5 | `scripts/eval_offline.py` | Offline MJX best-of-`N` proposal eval (flow vs Gaussian) | `--warm-ckpt` (`checkpoints/flow_warm_residual.pkl`), `--cold-ckpt` (`checkpoints/flow_cold_absolute.pkl`), `--probe-dir` (`data/teacher/val_probes`), `--max-probes` (`200`), `--euler-steps` (`2,4`), `--n-cands` (`32,64,128,256,512,1024`), `--out-json` (`data/results/offline_eval.json`) |
| 6 | `scripts/eval_nominal.py` | Closed-loop nominal Flow-DIAL, direct `B0`, and ablations | `--arm` (`flow_rho50`\|`flow_rho25`\|`flow_rho75`\|`flow_cold_rho50`\|`direct_flow`\|`direct_flow_cold`\|`gauss_best`\|`gauss_div`), `--rho` (`-1.0`=auto), `--ckpt` (`checkpoints/flow_warm_residual.pkl`), `--euler-steps` (`4`), `--n-avg-direct` (`1`), `--budgets` (`B64..B2048`), `--n-ics` (`50`), `--seeds` (`0,1,2`), `--batch-size` (`0`=auto), `--out-dir` (`data/results`), `--baseline-grids` (`data/results/baseline_dial_grids.npz`), `--overwrite`, `--merge-only` |
| 7 | `scripts/eval_mismatch.py` | Zero-retrain `+5 kg` payload eval (`prior_shift` & `model_error`) | `--regime` (`prior_shift`\|`model_error`), `--arm` (`gauss`\|`flow_rho50`\|`flow_cold_rho50`\|`flow_rho25`\|`flow_rho75`\|`flow_rho100`\|`direct_flow`\|`direct_flow_cold`), `--rho` (`-1.0`), `--ckpt`, `--euler-steps` (`4`), `--n-avg-direct` (`1`), `--budgets` (`B64..B4098`), `--n-ics` (`25`), `--seeds` (`0,1,2`), `--batch-size` (`0`=auto), `--out-dir` (`data/results`), `--overwrite`, `--merge-only` |
| 8a | `scripts/plot_baseline.py` | Generate Fig. 1 (profiling) & Fig. 2 (baseline budget curves) | `--data-dir` (`data/results`), `--budget-json` (`data/results/baseline_dial.json`), `--fig-dir` (`figures`) |
| 8b | `scripts/plot_offline.py` | Generate Fig. 3 (OT-CFM training & offline MJX eval) | `--warm-train` (`checkpoints/train_summary_warm_residual.json`), `--cold-train` (`checkpoints/train_summary_cold_absolute.json`), `--offline-json` (`data/results/offline_eval.json`), `--fig-dir` (`figures`), `--out-name` (`fig3_offline_eval`) |
| 8c | `scripts/plot_nominal.py` | Generate Fig. 4 (nominal curves/Pareto) & Fig. 5 (ablations) | `--baseline-json` (`data/results/baseline_dial.json`), `--nominal-json` (`data/results/nominal_summary.json`), `--primary-arm` (`flow_rho50`), `--fig-dir` (`figures`) |
| 8d | `scripts/plot_mismatch.py` | Generate Fig. 6 (`+5 kg` payload mismatch 2×2 grid) | `--mismatch-json` (`data/results/mismatch_summary.json`), `--flow-arm` (`flow_rho50`), `--fig-dir` (`figures`) |
| 9 | `scripts/verify_repro.py` | Verify artifact completeness & 79-cell 95% CI overlap | `--mode` (`smoke`\|`eval`\|`full`, required), `--out-dir` (required), `--ref-dir` (`data/results`) |
| Opt | `scripts/visualize_mujoco.py` | Interactive MuJoCo 3D viewer & GIF exporter for selectable policies on benchmark ICs | `--policies` (`default`\|`all`\|comma list), `--regime` (`nominal`\|`prior_shift`\|`model_error`), `--suite` (`auto`\|`nominal`\|`mismatch`), `--ic-idx` (`0`), `--budget` (`B256`), `--seed` (`0`), `--warm-ckpt`, `--cold-ckpt`, `--euler-steps` (`4`), `--preload`, `--speed` (`1.0`), `--no-loop`, `--no-arrows`, `--list-ics`, `--no-viewer`, `--save-gif-dir`, `--gif-width` (`384`), `--gif-height` (`272`), `--gif-fps` (`17`) |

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
