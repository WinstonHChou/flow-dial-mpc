#!/usr/bin/env bash
# Zero-intervention main INFERENCE / TESTING script for Flow-DIAL-MPC.
#
# Author: Winston Wei-Han Chou (UNI: wc2975)
#
# Inputs:
#   $1 (optional): "--smoke" for fast ~16-min sanity suite, or OUT_ROOT path
#                  (default: "repro_out/eval").
#   $2 (optional): OUT_ROOT when $1 is "--smoke" (default: "repro_out/smoke").
#   Optional env vars (for evaluating freshly trained checkpoints):
#     WARM_CKPT (default: checkpoints/flow_warm_residual.pkl)
#     COLD_CKPT (default: checkpoints/flow_cold_absolute.pkl)
#
# Outputs:
#   All benchmark summaries, per-episode grids, 6 publication figures (PNG+PDF),
#   repro.log, and automated 79-cell verification under OUT_ROOT.
#
# Pseudo-code:
#   if $1 == "--smoke":
#       exec bash scripts/reproduce.sh smoke "${2:-repro_out/smoke}"
#   else:
#       exec bash scripts/reproduce.sh eval "${1:-repro_out/eval}"
set -euo pipefail

if [[ "${1:-}" == "--smoke" ]]; then
  exec bash scripts/reproduce.sh smoke "${2:-repro_out/smoke}"
else
  exec bash scripts/reproduce.sh eval "${1:-repro_out/eval}"
fi
