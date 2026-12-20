#!/usr/bin/env bash
# End-to-end reproduction runner for Flow-DIAL-MPC (smoke, eval, or full modes).
#
# Author: Winston Wei-Han Chou (UNI: wc2975)
#
# Inputs:
#   $1 (MODE):     "smoke" | "eval" | "full" (default: "smoke")
#   $2 (OUT_ROOT): Output root directory (default: "repro_out/${MODE}")
#   Optional env overrides in "eval" mode:
#     WARM_CKPT, COLD_CKPT, WARM_TRAIN_JSON, COLD_TRAIN_JSON, OFFLINE_JSON
#
# Outputs:
#   Isolated results, figures, checkpoints (smoke/full), repro.log under OUT_ROOT,
#   and pass/fail status from scripts/verify_repro.py.
#
# Pseudo-code:
#   Stage 0: verify JAX CUDA GPU visibility and package imports
#   Stage 1: reproduce upstream native Go2 trot timing profile
#   Stage 2: evaluate Gaussian DIAL-MPC baseline budget ladder
#   Stage 3 (smoke/full): collect teacher trajectories and validation probes
#   Stage 4 (smoke/full): train warm_residual & cold_absolute OT-CFM + offline MJX eval
#   Stage 5: evaluate nominal Flow-DIAL, cold-start, direct B0, and Gaussian ablations
#   Stage 6: evaluate zero-retrain +5 kg prior_shift and model_error mismatch regimes
#   Stage 7: regenerate all 6 publication figures (PNG+PDF) and run verify_repro.py
set -euo pipefail

MODE="${1:-smoke}"
OUT_ROOT="${2:-repro_out/${MODE}}"

case "${MODE}" in
  smoke|eval|full) ;;
  *)
    echo "Usage: $0 [smoke|eval|full] [out_dir]" >&2
    exit 2
    ;;
esac

RES_DIR="${OUT_ROOT}/results"
FIG_DIR="${OUT_ROOT}/figures"
CKPT_DIR="${OUT_ROOT}/checkpoints"
TEACHER_DIR="${OUT_ROOT}/teacher"
mkdir -p "${RES_DIR}" "${FIG_DIR}" "${CKPT_DIR}" "${TEACHER_DIR}"

LOG_FILE="${OUT_ROOT}/repro.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

run_stage() {
  local name="$1"
  shift
  local t0 t1 dt
  echo ""
  echo "=== [${name}] $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
  t0=$(date +%s)
  "$@"
  t1=$(date +%s)
  dt=$((t1 - t0))
  echo "=== [${name}] completed in ${dt}s ==="
}

T_START=$(date +%s)
echo "Flow-DIAL reproduction run | mode=${MODE} | out=${OUT_ROOT}"

# Stage 0: Verify CUDA GPU visibility and package imports
run_stage "stage0_env_check" python -c "
import jax, mujoco, brax, flax, optax, dial_mpc, flow_dial
devs = jax.devices()
print('JAX:', jax.__version__, '| devices:', devs)
assert any(d.platform == 'gpu' for d in devs), f'Expected CUDA GPU device, got {devs}'
"

# Stage 1: Native Go2 trot timing profile
run_stage "stage1_native_repro" \
  python -m scripts.reproduce_native_trot --out-dir "${RES_DIR}"

if [[ "${MODE}" == "smoke" ]]; then
  # Stage 2: Gaussian DIAL baseline subset (2 ICs x 1 seed)
  run_stage "stage2_baseline" \
    python -m scripts.eval_baseline \
      --n-ics 2 --seeds 0 --budgets B64,B256,B4098 \
      --out-dir "${RES_DIR}"

  # Stage 3: Mini teacher collection (20 successful episodes => ~18 train + ~2 val + 10 val probes)
  run_stage "stage3_collect_teacher" \
    python -m scripts.collect_data \
      --target-success 20 --batch-size 5 --nsample 512 \
      --out-dir "${TEACHER_DIR}"

  # Stage 4: Train both OT-CFM parameterizations (5 epochs) + offline MJX eval
  run_stage "stage4_train_and_offline" bash -euo pipefail -c "
    python -m scripts.train_flow --mode warm_residual --epochs 5 \
      --shard-dir '${TEACHER_DIR}/shards' --out-dir '${CKPT_DIR}'
    python -m scripts.train_flow --mode cold_absolute --epochs 5 \
      --shard-dir '${TEACHER_DIR}/shards' --out-dir '${CKPT_DIR}'
    python -m scripts.eval_offline \
      --warm-ckpt '${CKPT_DIR}/flow_warm_residual.pkl' \
      --cold-ckpt '${CKPT_DIR}/flow_cold_absolute.pkl' \
      --probe-dir '${TEACHER_DIR}/val_probes' \
      --max-probes 5 --euler-steps 2,4 --n-cands 32,64 \
      --out-json '${RES_DIR}/offline_eval.json'
  "

  # Stage 5: Nominal Flow-DIAL subset using released checkpoints (2 ICs x 1 seed)
  run_stage "stage5_nominal" bash -euo pipefail -c "
    python -m scripts.eval_nominal --arm flow_rho50 --rho 0.50 \
      --ckpt checkpoints/flow_warm_residual.pkl \
      --n-ics 2 --seeds 0 --budgets B64,B256 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --arm flow_cold_rho50 --rho 0.50 \
      --ckpt checkpoints/flow_cold_absolute.pkl \
      --n-ics 2 --seeds 0 --budgets B64 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --arm direct_flow \
      --ckpt checkpoints/flow_warm_residual.pkl \
      --n-ics 2 --seeds 0 --budgets B0 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --arm direct_flow_cold \
      --ckpt checkpoints/flow_cold_absolute.pkl \
      --n-ics 2 --seeds 0 --budgets B0 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --merge-only \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
  "

  # Stage 6: +5 kg mismatch subset (2 ICs x 1 seed, both regimes)
  run_stage "stage6_mismatch" bash -euo pipefail -c "
    for regime in prior_shift model_error; do
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm gauss \
        --n-ics 2 --seeds 0 --budgets B64,B256 --out-dir '${RES_DIR}'
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm flow_rho50 --rho 0.50 \
        --ckpt checkpoints/flow_warm_residual.pkl \
        --n-ics 2 --seeds 0 --budgets B64,B256 --out-dir '${RES_DIR}'
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm flow_cold_rho50 --rho 0.50 \
        --ckpt checkpoints/flow_cold_absolute.pkl \
        --n-ics 2 --seeds 0 --budgets B64 --out-dir '${RES_DIR}'
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm direct_flow_cold \
        --ckpt checkpoints/flow_cold_absolute.pkl \
        --n-ics 2 --seeds 0 --budgets B0 --out-dir '${RES_DIR}'
    done
    python -m scripts.eval_mismatch --merge-only --out-dir '${RES_DIR}'
  "

  WARM_TRAIN_JSON="${CKPT_DIR}/train_summary_warm_residual.json"
  COLD_TRAIN_JSON="${CKPT_DIR}/train_summary_cold_absolute.json"
  OFFLINE_JSON="${RES_DIR}/offline_eval.json"

else
  # Full evaluation grid for both "eval" and "full" modes
  run_stage "stage2_baseline" \
    python -m scripts.eval_baseline \
      --n-ics 50 --seeds 0,1,2 \
      --budgets B32,B64,B128,B256,B512,B1024,B2048,B4098 \
      --out-dir "${RES_DIR}"

  if [[ "${MODE}" == "full" ]]; then
    run_stage "stage3_collect_teacher" \
      python -m scripts.collect_data \
        --target-success 1000 --batch-size 5 --nsample 2048 \
        --out-dir "${TEACHER_DIR}"

    run_stage "stage4_train_and_offline" bash -euo pipefail -c "
      python -m scripts.train_flow --mode warm_residual \
        --shard-dir '${TEACHER_DIR}/shards' --out-dir '${CKPT_DIR}'
      python -m scripts.train_flow --mode cold_absolute \
        --shard-dir '${TEACHER_DIR}/shards' --out-dir '${CKPT_DIR}'
      python -m scripts.eval_offline \
        --warm-ckpt '${CKPT_DIR}/flow_warm_residual.pkl' \
        --cold-ckpt '${CKPT_DIR}/flow_cold_absolute.pkl' \
        --probe-dir '${TEACHER_DIR}/val_probes' \
        --out-json '${RES_DIR}/offline_eval.json'
    "

    WARM_CKPT="${CKPT_DIR}/flow_warm_residual.pkl"
    COLD_CKPT="${CKPT_DIR}/flow_cold_absolute.pkl"
    WARM_TRAIN_JSON="${CKPT_DIR}/train_summary_warm_residual.json"
    COLD_TRAIN_JSON="${CKPT_DIR}/train_summary_cold_absolute.json"
    OFFLINE_JSON="${RES_DIR}/offline_eval.json"
  else
    WARM_CKPT="${WARM_CKPT:-checkpoints/flow_warm_residual.pkl}"
    COLD_CKPT="${COLD_CKPT:-checkpoints/flow_cold_absolute.pkl}"
    WARM_TRAIN_JSON="${WARM_TRAIN_JSON:-checkpoints/train_summary_warm_residual.json}"
    COLD_TRAIN_JSON="${COLD_TRAIN_JSON:-checkpoints/train_summary_cold_absolute.json}"
    OFFLINE_JSON="${OFFLINE_JSON:-data/results/offline_eval.json}"
  fi

  run_stage "stage5_nominal" bash -euo pipefail -c "
    python -m scripts.eval_nominal --arm flow_rho50 --rho 0.50 --ckpt '${WARM_CKPT}' \
      --budgets B64,B128,B256,B512,B1024,B2048 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --arm flow_rho25 --rho 0.25 --ckpt '${WARM_CKPT}' \
      --budgets B128,B512,B2048 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --arm flow_rho75 --rho 0.75 --ckpt '${WARM_CKPT}' \
      --budgets B128,B512,B2048 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --arm direct_flow --ckpt '${WARM_CKPT}' \
      --budgets B0 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --arm flow_cold_rho50 --rho 0.50 --ckpt '${COLD_CKPT}' \
      --budgets B32,B64,B128,B512 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --arm direct_flow_cold --ckpt '${COLD_CKPT}' \
      --budgets B0 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --arm gauss_best \
      --budgets B128,B512,B2048 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --arm gauss_div \
      --budgets B128,B512 \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
    python -m scripts.eval_nominal --merge-only \
      --out-dir '${RES_DIR}' --baseline-grids '${RES_DIR}/baseline_dial_grids.npz'
  "

  run_stage "stage6_mismatch" bash -euo pipefail -c "
    for regime in prior_shift model_error; do
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm gauss \
        --budgets B64,B128,B256,B512,B1024,B2048,B4098 --out-dir '${RES_DIR}'
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm flow_rho50 --rho 0.50 \
        --ckpt '${WARM_CKPT}' --budgets B64,B128,B256,B512,B1024,B2048 --out-dir '${RES_DIR}'
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm flow_cold_rho50 --rho 0.50 \
        --ckpt '${COLD_CKPT}' --budgets B64,B128,B256,B512,B1024,B2048 --out-dir '${RES_DIR}'
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm flow_rho25 --rho 0.25 \
        --ckpt '${WARM_CKPT}' --budgets B128 --out-dir '${RES_DIR}'
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm flow_rho75 --rho 0.75 \
        --ckpt '${WARM_CKPT}' --budgets B128 --out-dir '${RES_DIR}'
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm flow_rho100 --rho 1.00 \
        --ckpt '${WARM_CKPT}' --budgets B128 --out-dir '${RES_DIR}'
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm direct_flow \
        --ckpt '${WARM_CKPT}' --budgets B0 --out-dir '${RES_DIR}'
      python -m scripts.eval_mismatch --regime \"\${regime}\" --arm direct_flow_cold \
        --ckpt '${COLD_CKPT}' --budgets B0 --out-dir '${RES_DIR}'
    done
    python -m scripts.eval_mismatch --merge-only --out-dir '${RES_DIR}'
  "
fi

# Stage 7: Regenerate all 6 figures and verify outputs
run_stage "stage7_plots_and_verify" bash -euo pipefail -c "
  python -m scripts.plot_baseline \
    --data-dir '${RES_DIR}' --budget-json '${RES_DIR}/baseline_dial.json' --fig-dir '${FIG_DIR}'
  python -m scripts.plot_offline \
    --warm-train '${WARM_TRAIN_JSON}' --cold-train '${COLD_TRAIN_JSON}' \
    --offline-json '${OFFLINE_JSON}' --fig-dir '${FIG_DIR}'
  python -m scripts.plot_nominal \
    --baseline-json '${RES_DIR}/baseline_dial.json' \
    --nominal-json '${RES_DIR}/nominal_summary.json' --fig-dir '${FIG_DIR}'
  python -m scripts.plot_mismatch \
    --mismatch-json '${RES_DIR}/mismatch_summary.json' --fig-dir '${FIG_DIR}'
  python -m scripts.verify_repro --mode '${MODE}' --out-dir '${OUT_ROOT}'
"

T_END=$(date +%s)
echo ""
echo "Total reproduction wall time (${MODE}): $((T_END - T_START))s"
