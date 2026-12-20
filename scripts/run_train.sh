#!/usr/bin/env bash
# Zero-intervention main TRAINING script for Flow-DIAL-MPC.
#
# Author: Winston Wei-Han Chou (UNI: wc2975)
#
# Inputs:
#   $1 (OUT_ROOT):    Output root directory (default: "repro_out/train")
#   $2 (TEACHER_DIR): Teacher dataset directory (default: "data/teacher")
#   Optional env vars:
#     EPOCHS (default: 80), TARGET_SUCCESS (default: 1000), NSAMPLE (default: 2048)
#
# Outputs:
#   - ${OUT_ROOT}/checkpoints/flow_warm_residual.pkl
#   - ${OUT_ROOT}/checkpoints/flow_cold_absolute.pkl
#   - ${OUT_ROOT}/checkpoints/train_summary_{warm_residual,cold_absolute}.json
#   - ${OUT_ROOT}/results/offline_eval.json
#   - ${OUT_ROOT}/figures/fig3_offline_eval.{png,pdf}
#   - ${OUT_ROOT}/train.log
#
# Pseudo-code:
#   1. Verify CUDA GPU visibility and Python package imports.
#   2. If TEACHER_DIR/shards already contains shard_*.npz files (e.g. bundled data/teacher/),
#      reuse them directly; otherwise collect TARGET_SUCCESS teacher episodes via collect_data.py.
#   3. Train both OT-CFM models (warm_residual and cold_absolute) via train_flow.py.
#   4. Evaluate trained checkpoints offline against Gaussian proposals on held-out MJX probes.
#   5. Generate Fig. 3 (training loss curves + offline MJX win rate & margin).
set -euo pipefail

OUT_ROOT="${1:-repro_out/train}"
TEACHER_DIR="${2:-data/teacher}"
EPOCHS="${EPOCHS:-80}"
TARGET_SUCCESS="${TARGET_SUCCESS:-1000}"
NSAMPLE="${NSAMPLE:-2048}"

CKPT_DIR="${OUT_ROOT}/checkpoints"
RES_DIR="${OUT_ROOT}/results"
FIG_DIR="${OUT_ROOT}/figures"
mkdir -p "${CKPT_DIR}" "${RES_DIR}" "${FIG_DIR}"

LOG_FILE="${OUT_ROOT}/train.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

T_START=$(date +%s)
echo "Flow-DIAL main training run | out=${OUT_ROOT} | teacher=${TEACHER_DIR} | epochs=${EPOCHS}"

echo ""
echo "=== [1/5 env_check] $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
python -c "
import jax, mujoco, brax, flax, optax, dial_mpc, flow_dial
devs = jax.devices()
print('JAX:', jax.__version__, '| devices:', devs)
assert any(d.platform == 'gpu' for d in devs), f'Expected CUDA GPU device, got {devs}'
"

echo ""
echo "=== [2/5 teacher_data] $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
if compgen -G "${TEACHER_DIR}/shards/shard_*.npz" > /dev/null; then
  n_shards=$(ls -1 "${TEACHER_DIR}"/shards/shard_*.npz | wc -l)
  echo "Using existing teacher dataset in ${TEACHER_DIR} (${n_shards} shards)."
else
  echo "No existing shards found in ${TEACHER_DIR}/shards; collecting ${TARGET_SUCCESS} episodes..."
  python -m scripts.collect_data \
    --target-success "${TARGET_SUCCESS}" \
    --batch-size 5 \
    --nsample "${NSAMPLE}" \
    --out-dir "${TEACHER_DIR}"
fi

echo ""
echo "=== [3/5 train_ot_cfm] $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
python -m scripts.train_flow \
  --mode warm_residual \
  --epochs "${EPOCHS}" \
  --shard-dir "${TEACHER_DIR}/shards" \
  --out-dir "${CKPT_DIR}"

python -m scripts.train_flow \
  --mode cold_absolute \
  --epochs "${EPOCHS}" \
  --shard-dir "${TEACHER_DIR}/shards" \
  --out-dir "${CKPT_DIR}"

echo ""
echo "=== [4/5 offline_eval] $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
python -m scripts.eval_offline \
  --warm-ckpt "${CKPT_DIR}/flow_warm_residual.pkl" \
  --cold-ckpt "${CKPT_DIR}/flow_cold_absolute.pkl" \
  --probe-dir "${TEACHER_DIR}/val_probes" \
  --out-json "${RES_DIR}/offline_eval.json"

echo ""
echo "=== [5/5 plot_offline] $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
python -m scripts.plot_offline \
  --warm-train "${CKPT_DIR}/train_summary_warm_residual.json" \
  --cold-train "${CKPT_DIR}/train_summary_cold_absolute.json" \
  --offline-json "${RES_DIR}/offline_eval.json" \
  --fig-dir "${FIG_DIR}"

T_END=$(date +%s)
echo ""
echo "Training pipeline completed in $((T_END - T_START))s. Checkpoints saved to ${CKPT_DIR}."
