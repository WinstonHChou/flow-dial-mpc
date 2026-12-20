"""Verify reproduced artifacts and compare key metrics against reference results.

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

import argparse
import json
import os
import sys

EXPECTED_FIGURES = (
    "fig1_native_repro.png",
    "fig1_native_repro.pdf",
    "fig2_budget_curves.png",
    "fig2_budget_curves.pdf",
    "fig3_offline_eval.png",
    "fig3_offline_eval.pdf",
    "fig4_nominal_curves.png",
    "fig4_nominal_curves.pdf",
    "fig5_ablations_diversity.png",
    "fig5_ablations_diversity.pdf",
    "fig6_mismatch.png",
    "fig6_mismatch.pdf",
)


def require_file(path: str, errors: list):
    """Check that an expected artifact exists and is non-empty.

    Author: wc2975

    Inputs:
        path (str): Expected file path.
        errors (list): Accumulator list for verification failure messages.

    Outputs:
        bool: True if file exists and size > 0, else False (appends to errors).

    Pseudo-code:
        if not isfile(path) or getsize(path) == 0:
            append error message; return False
        return True
    """
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        errors.append(f"Missing or empty file: {path}")
        return False
    return True


def _ci_overlaps(a: dict, b: dict) -> bool:
    """Return True if two [ci95_low, ci95_high] confidence intervals overlap.

    Author: wc2975

    Inputs:
        a (dict), b (dict): Metric summary dicts containing ci95_low and ci95_high.

    Outputs:
        bool: True iff intervals intersect.

    Pseudo-code:
        return not (a.ci95_high < b.ci95_low or a.ci95_low > b.ci95_high)
    """
    return not (a["ci95_high"] < b["ci95_low"] or a["ci95_low"] > b["ci95_high"])


def compare_summary(
    label: str,
    repro_path: str,
    ref_path: str,
    max_succ_diff_pp: float,
    max_rmse_diff: float,
    errors: list,
):
    """Compare all cells of a reproduced summary JSON against reference results.

    Author: wc2975

    Inputs:
        label (str): Benchmark group label ("baseline_dial", "nominal", "mismatch").
        repro_path (str): Path to newly reproduced summary JSON.
        ref_path (str): Path to reference summary JSON in data/results/.
        max_succ_diff_pp (float): Max allowed absolute success-rate delta (pp).
        max_rmse_diff (float): Max allowed absolute penalized-RMSE delta (m/s).
        errors (list): Accumulator list for verification failures.

    Outputs:
        None (prints side-by-side comparison table; appends any failures to errors).

    Pseudo-code:
        load reproduced and reference result dicts; flag any missing reference keys
        for each common cell key:
            check 95% CI overlap AND |dSucc| <= max_succ_diff_pp for success_rate
            check 95% CI overlap AND |dRMSE| <= max_rmse_diff for penalized_rmse
            print formatted comparison row (marking failures with "*")
        if any cell fails, append summary failure entry to errors
    """
    with open(repro_path) as f:
        rep = json.load(f)["results"]
    with open(ref_path) as f:
        ref = json.load(f)["results"]

    common = sorted(set(rep.keys()) & set(ref.keys()))
    missing = sorted(set(ref.keys()) - set(rep.keys()))
    if missing:
        errors.append(f"{label}: missing keys {missing}")

    print(f"\n[{label}] Comparing {len(common)} cells against {ref_path}")
    print(f"{'Cell':38s} {'Ref%':>6s} {'Rep%':>6s} {'d%':>6s} | {'RefRMSE':>7s} {'RepRMSE':>7s} {'dRMSE':>7s}")

    n_outside = 0
    for k in common:
        rs, ps = ref[k]["success_rate"], rep[k]["success_rate"]
        rr, pr = ref[k]["penalized_rmse"], rep[k]["penalized_rmse"]
        ref_s, rep_s = rs["mean"] * 100.0, ps["mean"] * 100.0
        ref_r, rep_r = rr["mean"], pr["mean"]
        ds = rep_s - ref_s
        dr = rep_r - ref_r
        s_ok = _ci_overlaps(rs, ps) and abs(ds) <= max_succ_diff_pp
        r_ok = _ci_overlaps(rr, pr) and abs(dr) <= max_rmse_diff
        flag = ""
        if not (s_ok and r_ok):
            n_outside += 1
            flag = " *"
        print(f"{k:38s} {ref_s:6.1f} {rep_s:6.1f} {ds:+6.1f} | {ref_r:7.4f} {rep_r:7.4f} {dr:+7.4f}{flag}")

    if n_outside:
        errors.append(
            f"{label}: {n_outside}/{len(common)} cells failed 95% CI overlap or bounds "
            f"(|dSucc|<={max_succ_diff_pp}pp, |dRMSE|<={max_rmse_diff})"
        )


def main():
    """Run automated artifact completeness and metric reproduction verification.

    Author: wc2975

    Inputs (CLI):
        --mode (str): Reproduction mode ("smoke", "eval", or "full").
        --out-dir (str): Reproduction output root (e.g., repro_out/eval).
        --ref-dir (str): Reference results directory (default data/results).

    Outputs:
        Exits with code 0 on pass or 1 on verification failure.

    Pseudo-code:
        verify all required result JSON/NPZ files, checkpoints (smoke/full), and 12 figure files
        if mode in ("eval", "full") and no missing files:
            compare baseline_dial, nominal, and mismatch summaries against ref_dir
        exit(1) if any error was recorded, else print VERIFICATION PASSED
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "eval", "full"], required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--ref-dir", type=str, default="data/results")
    args = parser.parse_args()

    res_dir = os.path.join(args.out_dir, "results")
    fig_dir = os.path.join(args.out_dir, "figures")
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    errors = []

    required_results = [
        "native_repro.npz",
        "native_repro_summary.json",
        "baseline_dial.json",
        "baseline_dial_grids.npz",
        "nominal_summary.json",
        "nominal_grids.npz",
        "mismatch_summary.json",
        "mismatch_grids.npz",
    ]
    if args.mode in ("smoke", "full"):
        required_results.append("offline_eval.json")
        for fn in (
            "flow_warm_residual.pkl",
            "flow_cold_absolute.pkl",
            "train_summary_warm_residual.json",
            "train_summary_cold_absolute.json",
        ):
            require_file(os.path.join(ckpt_dir, fn), errors)

    for fn in required_results:
        require_file(os.path.join(res_dir, fn), errors)
    for fn in EXPECTED_FIGURES:
        require_file(os.path.join(fig_dir, fn), errors)

    if not errors and args.mode in ("eval", "full"):
        # Require 95% cluster-bootstrap CI overlap plus loose absolute guardrails
        # to account for float32/XLA contact sensitivity across CUDA environments.
        max_succ = 10.0 if args.mode == "eval" else 12.0
        max_rmse = 0.025 if args.mode == "eval" else 0.040
        compare_summary(
            "baseline_dial",
            os.path.join(res_dir, "baseline_dial.json"),
            os.path.join(args.ref_dir, "baseline_dial.json"),
            max_succ_diff_pp=max_succ,
            max_rmse_diff=max_rmse,
            errors=errors,
        )
        compare_summary(
            "nominal",
            os.path.join(res_dir, "nominal_summary.json"),
            os.path.join(args.ref_dir, "nominal_summary.json"),
            max_succ_diff_pp=max_succ,
            max_rmse_diff=max_rmse,
            errors=errors,
        )
        compare_summary(
            "mismatch",
            os.path.join(res_dir, "mismatch_summary.json"),
            os.path.join(args.ref_dir, "mismatch_summary.json"),
            max_succ_diff_pp=max_succ,
            max_rmse_diff=max_rmse,
            errors=errors,
        )

    if errors:
        print("\nVERIFICATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print(f"\nVERIFICATION PASSED (mode={args.mode}, out_dir={args.out_dir})")


if __name__ == "__main__":
    main()
