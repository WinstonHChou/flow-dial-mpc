#!/usr/bin/env bash
# Zero-intervention main training pipeline for Flow-DIAL-MPC.
# Author: Winston Chou (wc2975)
#
# Usage: bash scripts/run_train.sh [out_dir] [teacher_dir]
#   Defaults: out_dir=repro_out/train, teacher_dir=data/teacher
#   Env vars: EPOCHS (80), TARGET_SUCCESS (1000), NSAMPLE (2048)
#
# Reuses existing shards in teacher_dir/shards (or collects them if absent),
# trains both warm_residual and cold_absolute OT-CFM checkpoints, runs offline
# MJX proposal evaluation, and renders Fig. 3 under out_dir.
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
