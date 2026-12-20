#!/usr/bin/env bash
# Zero-intervention main inference/evaluation entrypoint for Flow-DIAL-MPC.
# Author: Winston Chou (wc2975)
#
# Usage:
#   bash scripts/run_eval.sh [out_dir]          # full eval suite (default: repro_out/eval)
#   bash scripts/run_eval.sh --smoke [out_dir]  # fast ~16-min sanity suite
#   Optional env vars: WARM_CKPT, COLD_CKPT to evaluate custom checkpoints.
set -euo pipefail

if [[ "${1:-}" == "--smoke" ]]; then
  exec bash scripts/reproduce.sh smoke "${2:-repro_out/smoke}"
else
  exec bash scripts/reproduce.sh eval "${1:-repro_out/eval}"
fi
