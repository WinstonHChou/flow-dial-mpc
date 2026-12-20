"""Plot nominal Flow-DIAL budget curves, Pareto frontier, and ablations.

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
    """Configure Matplotlib typography and layout defaults for nominal figures.

    Author: wc2975

    Inputs:
        None.

    Outputs:
        None (updates plt.rcParams).

    Pseudo-code:
        apply standardized publication font sizes, grid alpha, and 180 dpi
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


def extract_curve(results_dict: dict, arm: str = None):
    """Extract sorted budget-response arrays (B_step, success CI, penRMSE CI, latency, diversity).

    Author: wc2975

    Inputs:
        results_dict (dict): Mapping of cell keys to summary dicts from JSON.
        arm (Optional[str]): Arm name filter (None for baseline_dial.json).

    Outputs:
        Optional[dict]: Sorted NumPy arrays for plotting, or None if no cells match.

    Pseudo-code:
        filter entries by arm and b_step > 0; sort ascending by b_step
        pack budget, success rate/CI, penalized RMSE/CI, latency, and diversity arrays
        return dict
    """
    rows = []
    for r in results_dict.values():
        if arm is not None and r.get("arm") != arm:
            continue
        if r.get("b_step", 0) <= 0:
            continue
        rows.append(r)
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
        "ms": np.array([r["latency"].get("median_ms", np.nan) for r in rows]),
        "div": np.array([r.get("elite_diversity_mean", np.nan) for r in rows]),
        "fw": np.array([r.get("flow_weight_share_mean", np.nan) for r in rows]),
    }


def main():
    """Generate Fig. 4 (nominal budget & Pareto curves) and Fig. 5 (ablations & elite diversity).

    Author: wc2975

    Inputs (CLI):
        --baseline-json (str), --nominal-json (str), --primary-arm (str), --fig-dir (str).

    Outputs:
        Writes fig4_nominal_curves.{png,pdf} and fig5_ablations_diversity.{png,pdf} in fig_dir.

    Pseudo-code:
        load baseline_dial.json and nominal_summary.json
        extract curves for Gaussian, warm_residual, cold_absolute, and direct B0 arms
        render Fig. 4 (success, penRMSE, Pareto frontier) and Fig. 5 (rho/best/diversity ablations)
        save PNG and PDF files to fig_dir
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-json", type=str, default="data/results/baseline_dial.json")
    parser.add_argument("--nominal-json", type=str, default="data/results/nominal_summary.json")
    parser.add_argument("--primary-arm", type=str, default="flow_rho50")
    parser.add_argument("--fig-dir", type=str, default="figures")
    args = parser.parse_args()

    setup_style()
    os.makedirs(args.fig_dir, exist_ok=True)

    with open(args.baseline_json) as f:
        base = json.load(f)
    with open(args.nominal_json) as f:
        nom = json.load(f)

    g_curve = extract_curve(base["results"])
    nom_res = nom["results"]
    arms_present = sorted({r["arm"] for r in nom_res.values()})
    primary_arm = args.primary_arm if args.primary_arm in arms_present else arms_present[0]
    p_curve = extract_curve(nom_res, primary_arm)

    b4098 = base["results"]["B4098"]
    b4098_succ = b4098["success_rate"]["mean"] * 100.0
    b4098_prmse = b4098["penalized_rmse"]["mean"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    ax = axes[0]
    ax.errorbar(
        g_curve["b"], g_curve["succ"],
        yerr=[g_curve["succ"] - g_curve["succ_lo"], g_curve["succ_hi"] - g_curve["succ"]],
        fmt="o-", color="#1f77b4", lw=2.0, ms=5.5, capsize=3, label="Gaussian DIAL (baseline)",
    )
    if p_curve is not None:
        ax.errorbar(
            p_curve["b"], p_curve["succ"],
            yerr=[p_curve["succ"] - p_curve["succ_lo"], p_curve["succ_hi"] - p_curve["succ"]],
            fmt="s-", color="#d62728", lw=2.0, ms=5.5, capsize=3,
            label="Flow-DIAL (warm_res, rho=0.50)",
        )
    cold_curve = extract_curve(nom_res, "flow_cold_rho50") if "flow_cold_rho50" in arms_present else None
    if cold_curve is not None:
        ax.errorbar(
            cold_curve["b"], cold_curve["succ"],
            yerr=[cold_curve["succ"] - cold_curve["succ_lo"], cold_curve["succ_hi"] - cold_curve["succ"]],
            fmt="D-", color="#8c564b", lw=1.8, ms=5.0, capsize=3,
            label="Flow-DIAL (cold_abs, rho=0.50)",
        )
    if "gauss_best" in arms_present:
        gb = extract_curve(nom_res, "gauss_best")
        if gb is not None:
            ax.plot(gb["b"], gb["succ"], "^--", color="#2ca02c", lw=1.4, ms=5.5, label="Gaussian (best-cand exec)")
    if "direct_flow__B0" in nom_res:
        df = nom_res["direct_flow__B0"]
        ax.axhline(
            df["success_rate"]["mean"] * 100.0, color="#9467bd", ls=":", lw=1.5,
            label=f"Direct warm B=0 ({df['success_rate']['mean'] * 100:.1f}%)",
        )
    if "direct_flow_cold__B0" in nom_res:
        dfc = nom_res["direct_flow_cold__B0"]
        ax.axhline(
            dfc["success_rate"]["mean"] * 100.0, color="#8c564b", ls=":", lw=1.5,
            label=f"Direct cold B=0 ({dfc['success_rate']['mean'] * 100:.1f}%)",
        )
    ax.axhline(b4098_succ - 5.0, color="gray", ls="--", lw=1.1, label="B4098 -5 pp NI margin")
    ax.set_xscale("log", base=2)
    ax.set_xticks(g_curve["b"])
    ax.set_xticklabels([str(int(x)) for x in g_curve["b"]], rotation=35)
    ax.set_ylim(0, 105)
    ax.set_xlabel(r"Per-step rollout budget $B_{\mathrm{step}}$")
    ax.set_ylabel("Tracking Success Rate (%)")
    ax.set_title("(a) Nominal Success Rate vs. Budget")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)

    ax = axes[1]
    ax.errorbar(
        g_curve["b"], g_curve["prmse"],
        yerr=[g_curve["prmse"] - g_curve["prmse_lo"], g_curve["prmse_hi"] - g_curve["prmse"]],
        fmt="o-", color="#1f77b4", lw=2.0, ms=5.5, capsize=3, label="Gaussian DIAL",
    )
    if p_curve is not None:
        ax.errorbar(
            p_curve["b"], p_curve["prmse"],
            yerr=[p_curve["prmse"] - p_curve["prmse_lo"], p_curve["prmse_hi"] - p_curve["prmse"]],
            fmt="s-", color="#d62728", lw=2.0, ms=5.5, capsize=3, label="Flow-DIAL (warm_res)",
        )
    if cold_curve is not None:
        ax.errorbar(
            cold_curve["b"], cold_curve["prmse"],
            yerr=[cold_curve["prmse"] - cold_curve["prmse_lo"], cold_curve["prmse_hi"] - cold_curve["prmse"]],
            fmt="D-", color="#8c564b", lw=1.8, ms=5.0, capsize=3, label="Flow-DIAL (cold_abs)",
        )
    if "gauss_best" in arms_present:
        gb = extract_curve(nom_res, "gauss_best")
        if gb is not None:
            ax.plot(gb["b"], gb["prmse"], "^--", color="#2ca02c", lw=1.4, ms=5.5, label="Gaussian (best-cand)")
    ax.axhline(b4098_prmse * 1.10, color="gray", ls="--", lw=1.1, label="1.10x B4098 NI ceiling")
    ax.set_xscale("log", base=2)
    ax.set_xticks(g_curve["b"])
    ax.set_xticklabels([str(int(x)) for x in g_curve["b"]], rotation=35)
    ax.set_xlabel(r"Per-step rollout budget $B_{\mathrm{step}}$")
    ax.set_ylabel("Failure-Penalized RMSE (m/s)")
    ax.set_title("(b) Tracking Error vs. Budget")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    ax = axes[2]
    ax.plot(g_curve["ms"], g_curve["succ"], "o-", color="#1f77b4", lw=2.0, ms=5.5, label="Gaussian DIAL")
    for x, y, nm in zip(g_curve["ms"], g_curve["succ"], g_curve["names"]):
        if nm in ("B64", "B256", "B1024", "B2048", "B4098"):
            ax.annotate(nm, (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7.5, color="#1f77b4")
    if p_curve is not None:
        ax.plot(p_curve["ms"], p_curve["succ"], "s-", color="#d62728", lw=2.0, ms=5.5, label="Flow-DIAL (warm_res)")
        for x, y, nm in zip(p_curve["ms"], p_curve["succ"], p_curve["names"]):
            if nm in ("B256", "B1024", "B2048"):
                offset = (-6, -12) if nm == "B256" else (-6, 6)
                ax.annotate(nm, (x, y), textcoords="offset points", xytext=offset, fontsize=7.5, color="#d62728")
    if cold_curve is not None:
        ax.plot(cold_curve["ms"], cold_curve["succ"], "D-", color="#8c564b", lw=1.8, ms=5.0, label="Flow-DIAL (cold_abs)")
        for x, y, nm in zip(cold_curve["ms"], cold_curve["succ"], cold_curve["names"]):
            if nm in ("B32", "B512"):
                ax.annotate(nm, (x, y), textcoords="offset points", xytext=(-6, 6), fontsize=7.5, color="#8c564b")
    ax.set_ylim(0, 109)
    ax.set_xlabel("End-to-End Step Latency (ms)")
    ax.set_ylabel("Tracking Success Rate (%)")
    ax.set_title("(c) Accuracy-Latency Pareto Frontier")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.fig_dir, f"fig4_nominal_curves.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {os.path.join(args.fig_dir, 'fig4_nominal_curves.png')}")

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.0))

    ax = axes[0]
    rho_arms = [
        ("flow_rho25", r"$\rho=0.25$", "#ff7f0e", "D-"),
        ("flow_rho50", r"$\rho=0.50$", "#d62728", "s-"),
        ("flow_rho75", r"$\rho=0.75$", "#9467bd", "v-"),
    ]
    ax.plot(g_curve["b"], g_curve["succ"], "o--", color="#1f77b4", lw=1.6, ms=5, label=r"Gaussian ($\rho=0$)")
    for arm_name, lbl, col, fmt in rho_arms:
        c = extract_curve(nom_res, arm_name)
        if c is not None:
            ax.plot(c["b"], c["succ"], fmt, color=col, lw=1.8, ms=5.5, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 105)
    ax.set_xlabel(r"Per-step rollout budget $B_{\mathrm{step}}$")
    ax.set_ylabel("Tracking Success Rate (%)")
    ax.set_title(r"(a) Mixing Fraction $\rho$ Sensitivity")
    ax.legend(loc="lower right", frameon=True)

    ax = axes[1]
    g_div = extract_curve(nom_res, "gauss_div")
    if g_div is not None:
        ax.plot(g_div["b"], g_div["div"], "o-", color="#1f77b4", lw=2.0, ms=5.5, label="Gaussian DIAL")
    for arm_name, lbl, col, fmt in rho_arms:
        c = extract_curve(nom_res, arm_name)
        if c is not None and not np.all(np.isnan(c["div"])):
            ax.plot(c["b"], c["div"], fmt, color=col, lw=1.8, ms=5.5, label=f"Flow-DIAL ({lbl})")
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"Per-step rollout budget $B_{\mathrm{step}}$")
    ax.set_ylabel("Top-16 Pairwise Knot L2 Distance")
    ax.set_title("(b) Elite Candidate Action Diversity")
    ax.legend(loc="best", frameon=True)

    ax = axes[2]
    for arm_name, lbl, col, fmt in rho_arms:
        c = extract_curve(nom_res, arm_name)
        if c is not None and not np.all(np.isnan(c["fw"])):
            ax.plot(c["b"], c["fw"] * 100.0, fmt, color=col, lw=1.8, ms=5.5, label=f"Flow-DIAL ({lbl})")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 105)
    ax.set_xlabel(r"Per-step rollout budget $B_{\mathrm{step}}$")
    ax.set_ylabel("Flow Candidate Softmax Weight Share (%)")
    ax.set_title("(c) Online Softmax Weight Carried by Flow")
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.fig_dir, f"fig5_ablations_diversity.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {os.path.join(args.fig_dir, 'fig5_ablations_diversity.png')}")


if __name__ == "__main__":
    main()
