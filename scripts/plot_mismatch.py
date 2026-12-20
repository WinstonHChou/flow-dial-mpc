"""Plot +5 kg payload mismatch comparison (prior_shift vs model_error).

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def setup_style():
    """Configure Matplotlib styling for the payload-mismatch figure.

    Author: wc2975

    Inputs:
        None.

    Outputs:
        None (updates plt.rcParams).

    Pseudo-code:
        set font sizes, grid alpha, 180 dpi, and tight bbox save defaults
    """
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 180,
    })


def extract_mismatch_curve(results_dict: dict, regime: str, arm: str):
    """Extract sorted budget-response arrays for a given (regime, arm) in mismatch_summary.json.

    Author: wc2975

    Inputs:
        results_dict (dict): Results dict from mismatch_summary.json.
        regime (str): "prior_shift" or "model_error".
        arm (str): Arm identifier (e.g., "gauss", "flow_rho50", "flow_cold_rho50").

    Outputs:
        Optional[dict]: Sorted arrays of b_step, success rate + CI, and penRMSE + CI.

    Pseudo-code:
        filter results_dict by regime, arm, and b_step > 0; sort ascending by b_step
        return dict of NumPy arrays (or None if empty)
    """
    rows = [
        r for r in results_dict.values()
        if r["regime"] == regime and r["arm"] == arm and r["b_step"] > 0
    ]
    rows.sort(key=lambda x: x["b_step"])
    if not rows:
        return None
    return {
        "b": np.array([r["b_step"] for r in rows], dtype=float),
        "names": [r["budget_name"] for r in rows],
        "succ": np.array([r["success_rate"]["mean"] * 100.0 for r in rows]),
        "succ_lo": np.array([r["success_rate"]["ci95_low"] * 100.0 for r in rows]),
        "succ_hi": np.array([r["success_rate"]["ci95_high"] * 100.0 for r in rows]),
        "prmse": np.array([r["penalized_rmse"]["mean"] for r in rows]),
        "prmse_lo": np.array([r["penalized_rmse"]["ci95_low"] for r in rows]),
        "prmse_hi": np.array([r["penalized_rmse"]["ci95_high"] for r in rows]),
        "fw": np.array([r["flow_weight_share_mean"] * 100.0 for r in rows]),
    }


def main():
    """Generate Fig. 6 (2x2 grid of success & penRMSE across prior_shift and model_error).

    Author: wc2975

    Inputs (CLI):
        --mismatch-json (str), --flow-arm (str), --fig-dir (str).

    Outputs:
        Writes fig6_mismatch.png and fig6_mismatch.pdf in fig_dir.

    Pseudo-code:
        load mismatch_summary.json
        for each regime in (prior_shift, model_error):
            plot Gaussian DIAL, Flow-DIAL warm_residual, Flow-DIAL cold_absolute,
                and direct open-loop B0 reference line for success % and penRMSE
        save PNG and PDF to fig_dir
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--mismatch-json", type=str, default="data/results/mismatch_summary.json")
    parser.add_argument("--flow-arm", type=str, default="flow_rho50")
    parser.add_argument("--fig-dir", type=str, default="figures")
    args = parser.parse_args()

    setup_style()
    os.makedirs(args.fig_dir, exist_ok=True)

    with open(args.mismatch_json) as f:
        m4 = json.load(f)
    res = m4["results"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    regimes = [
        ("prior_shift", "Prior Shift (+5 kg planner & robot, untrained prior)"),
        ("model_error", "Model Error (0 kg planner & prior, +5 kg robot)"),
    ]

    for col, (reg, title) in enumerate(regimes):
        g = extract_mismatch_curve(res, reg, "gauss")
        fl = extract_mismatch_curve(res, reg, args.flow_arm)
        fc = extract_mismatch_curve(res, reg, "flow_cold_rho50")

        ax = axes[0, col]
        if g is not None:
            ax.errorbar(
                g["b"], g["succ"],
                yerr=[g["succ"] - g["succ_lo"], g["succ_hi"] - g["succ"]],
                fmt="o-", color="#1f77b4", lw=2.0, ms=5.5, capsize=3, label="Gaussian DIAL",
            )
        if fl is not None:
            ax.errorbar(
                fl["b"], fl["succ"],
                yerr=[fl["succ"] - fl["succ_lo"], fl["succ_hi"] - fl["succ"]],
                fmt="s-", color="#d62728", lw=2.0, ms=5.5, capsize=3,
                label="Flow-DIAL warm_res (ρ=0.50)",
            )
        if fc is not None:
            ax.errorbar(
                fc["b"], fc["succ"],
                yerr=[fc["succ"] - fc["succ_lo"], fc["succ_hi"] - fc["succ"]],
                fmt="^-", color="#2ca02c", lw=1.9, ms=5.5, capsize=3,
                label="Flow-DIAL cold_abs (ρ=0.50)",
            )
        df_key = f"{reg}__direct_flow__B0"
        if df_key in res:
            df = res[df_key]
            ax.axhline(
                df["success_rate"]["mean"] * 100.0, color="#9467bd", ls=":", lw=1.5,
                label=f"Direct warm_res B=0 ({df['success_rate']['mean'] * 100:.1f}%)",
            )
        dfc_key = f"{reg}__direct_flow_cold__B0"
        if dfc_key in res:
            dfc = res[dfc_key]
            ax.axhline(
                dfc["success_rate"]["mean"] * 100.0, color="#17becf", ls="--", lw=1.4,
                label=f"Direct cold_abs B=0 ({dfc['success_rate']['mean'] * 100:.1f}%)",
            )
        ax.set_xscale("log", base=2)
        if g is not None:
            ax.set_xticks(g["b"])
            ax.set_xticklabels([str(int(x)) for x in g["b"]], rotation=35)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Tracking Success Rate (%)")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, fontsize=7.6)

        ax = axes[1, col]
        if g is not None:
            ax.errorbar(
                g["b"], g["prmse"],
                yerr=[g["prmse"] - g["prmse_lo"], g["prmse_hi"] - g["prmse"]],
                fmt="o-", color="#1f77b4", lw=2.0, ms=5.5, capsize=3, label="Gaussian DIAL (penRMSE)",
            )
        if fl is not None:
            ax.errorbar(
                fl["b"], fl["prmse"],
                yerr=[fl["prmse"] - fl["prmse_lo"], fl["prmse_hi"] - fl["prmse"]],
                fmt="s-", color="#d62728", lw=2.0, ms=5.5, capsize=3, label="Flow warm_res (penRMSE)",
            )
        if fc is not None:
            ax.errorbar(
                fc["b"], fc["prmse"],
                yerr=[fc["prmse"] - fc["prmse_lo"], fc["prmse_hi"] - fc["prmse"]],
                fmt="^-", color="#2ca02c", lw=1.9, ms=5.5, capsize=3, label="Flow cold_abs (penRMSE)",
            )
        if fl is not None:
            ax2 = ax.twinx()
            ax2.plot(fl["b"], fl["fw"], "d:", color="#ff7f0e", lw=1.5, ms=4.5, label="Flow weight share (warm, %)")
            if fc is not None:
                ax2.plot(fc["b"], fc["fw"], "v:", color="#8c564b", lw=1.3, ms=4.0, alpha=0.85, label="Flow weight share (cold, %)")
            ax2.set_ylim(0, 105)
            ax2.set_ylabel("Flow Weight Share (%)", color="#ff7f0e")
            ax2.grid(False)
            l1, lb1 = ax.get_legend_handles_labels()
            l2, lb2 = ax2.get_legend_handles_labels()
            ax.legend(l1 + l2, lb1 + lb2, loc="center right", frameon=True, fontsize=7.3)
        else:
            ax.legend(loc="upper right", frameon=True, fontsize=8.0)

        ax.set_xscale("log", base=2)
        if g is not None:
            ax.set_xticks(g["b"])
            ax.set_xticklabels([str(int(x)) for x in g["b"]], rotation=35)
        ax.set_xlabel(r"Per-step rollout budget $B_{\mathrm{step}}$")
        ax.set_ylabel("Failure-Penalized RMSE (m/s)")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.fig_dir, f"fig6_mismatch.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {os.path.join(args.fig_dir, 'fig6_mismatch.png')}")


if __name__ == "__main__":
    main()
