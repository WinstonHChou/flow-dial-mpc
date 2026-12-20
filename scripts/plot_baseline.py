"""Plot native Go2 trot profiling and Gaussian DIAL baseline budget curves.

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
    """Configure publication-quality Matplotlib typography and grid defaults.

    Author: wc2975

    Inputs:
        None.

    Outputs:
        None (mutates plt.rcParams in place).

    Pseudo-code:
        set font sizes, grid alpha, 180 dpi, and savefig tight bounding box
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


def plot_native_repro(data_dir: str = "data/results", fig_dir: str = "figures"):
    """Generate Fig. 1 (native Go2 trot velocity tracking and per-step compute breakdown).

    Author: wc2975

    Inputs:
        data_dir (str): Directory containing native_repro.npz and native_repro_summary.json.
        fig_dir (str): Destination figure directory.

    Outputs:
        Writes fig1_native_repro.png and fig1_native_repro.pdf in fig_dir.

    Pseudo-code:
        load native_repro.npz and native_repro_summary.json
        plot left panel: vx/vy tracking vs target over time; right panel: per-stage latency bar chart
        save PNG and PDF figures to fig_dir
    """
    npz_path = os.path.join(data_dir, "native_repro.npz")
    json_path = os.path.join(data_dir, "native_repro_summary.json")
    if not (os.path.exists(npz_path) and os.path.exists(json_path)):
        print("Skipping fig1: native_repro files not found.")
        return

    d = np.load(npz_path)
    with open(json_path) as f:
        s = json.load(f)

    t = np.arange(len(d["reward"])) * s["config"]["dt"]
    prof = s["component_profile"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    ax = axes[0]
    ax.plot(t, d["vel_tar"][:, 0], "k--", lw=1.4, label=r"$v_x^{\mathrm{tar}}$")
    ax.plot(t, d["vb"][:, 0], color="#1f77b4", lw=1.3, label=r"$v_x$ (actual)")
    ax.plot(t, d["vb"][:, 1], color="#ff7f0e", lw=1.0, alpha=0.85, label=r"$v_y$ (actual)")
    ax.plot(t, d["wb"][:, 2], color="#2ca02c", lw=1.0, alpha=0.8, label=r"$\omega_z$ (rad/s)")
    ax.set_title("Native Go2 Trot Tracking (H=16, 5 knots)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (m/s or rad/s)")
    ax.legend(loc="lower right", ncol=2, frameon=True)

    ax = axes[1]
    ax.plot(t, d["torso_z"], color="#1f77b4", lw=1.3, label="Torso height $z$ (m)")
    ax.axhline(0.30, color="gray", ls="--", lw=1.0, label="Target $z=0.30$ m")
    ax.axhline(0.18, color="#d62728", ls=":", lw=1.2, label="Fall threshold $0.18$ m")
    ax.set_ylim(0.14, 0.36)
    ax.set_title("Torso Stability & Step Reward")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Height (m)", color="#1f77b4")
    ax2 = ax.twinx()
    ax2.plot(t, d["reward"], color="#9467bd", lw=0.9, alpha=0.7, label="Step reward")
    ax2.set_ylabel("Step reward", color="#9467bd")
    ax2.grid(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=7.5)

    ax = axes[2]
    L = prof["ndiffuse"]
    parts = [
        ("MJX Rollouts", prof["rollout_ms_per_iter"] * L, "#1f77b4"),
        ("Sample + Spline", prof["spline_sample_ms_per_iter"] * L, "#ff7f0e"),
        ("Softmax Update", prof["update_ms_per_iter"] * L, "#2ca02c"),
        ("Env Step + Shift", prof["env_step_and_shift_ms"], "#7f7f7f"),
    ]
    names = [p[0] for p in parts]
    vals = [p[1] for p in parts]
    colors = [p[2] for p in parts]
    total_sum = sum(vals)
    bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1], height=0.55)
    for bar, val in zip(bars, vals[::-1]):
        pct = 100.0 * val / total_sum
        ax.text(
            val + 0.6,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f} ms ({pct:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, max(vals) * 1.48)
    ax.set_xlabel("Time per control step (ms)")
    ax.set_title(
        f"Compute Breakdown (B={prof['b_step']}, {s['episode_timing']['steady_hz']:.1f} Hz)"
    )

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig1_native_repro.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {os.path.join(fig_dir, 'fig1_native_repro.png')}")


def plot_budget_curves(
    json_path: str, fig_dir: str = "figures", out_prefix: str = "fig2_budget_curves"
):
    """Generate Fig. 2 (Gaussian DIAL-MPC success rate, penalized RMSE, and step time vs B_step).

    Author: wc2975

    Inputs:
        json_path (str): Path to baseline_dial.json.
        fig_dir (str): Destination figure directory.
        out_prefix (str): Output filename stem (default "fig2_budget_curves").

    Outputs:
        Writes <out_prefix>.png and <out_prefix>.pdf in fig_dir.

    Pseudo-code:
        load baseline_dial.json and extract ordered budgets B32..B4098 with 95% CIs
        plot 3-panel figure: success %, penalized RMSE, and median latency vs log2(B_step)
        save PNG and PDF figures to fig_dir
    """
    if not os.path.exists(json_path):
        print(f"Skipping {out_prefix}: {json_path} not found.")
        return

    with open(json_path) as f:
        payload = json.load(f)

    results = payload["results"]
    bcfg = payload["benchmark_config"]
    order = sorted(results.keys(), key=lambda k: results[k]["b_step"])
    b_steps = np.array([results[k]["b_step"] for k in order])

    succ_m = np.array([results[k]["success_rate"]["mean"] * 100.0 for k in order])
    succ_lo = np.array([results[k]["success_rate"]["ci95_low"] * 100.0 for k in order])
    succ_hi = np.array([results[k]["success_rate"]["ci95_high"] * 100.0 for k in order])

    surv_m = np.array([results[k]["survival_rate"]["mean"] * 100.0 for k in order])
    surv_lo = np.array([results[k]["survival_rate"]["ci95_low"] * 100.0 for k in order])
    surv_hi = np.array([results[k]["survival_rate"]["ci95_high"] * 100.0 for k in order])

    prmse_m = np.array([results[k]["penalized_rmse"]["mean"] for k in order])
    prmse_lo = np.array([results[k]["penalized_rmse"]["ci95_low"] for k in order])
    prmse_hi = np.array([results[k]["penalized_rmse"]["ci95_high"] for k in order])

    rrmse_m = np.array([results[k]["raw_rmse"]["mean"] for k in order])
    lat_ms = np.array([results[k]["latency"]["median_ms"] for k in order])
    hz = np.array([results[k]["latency"]["effective_hz"] for k in order])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    ax = axes[0]
    ax.plot(b_steps, surv_m, "s--", color="#2ca02c", lw=1.5, ms=5, label="Survival (no fall)")
    ax.fill_between(b_steps, surv_lo, surv_hi, color="#2ca02c", alpha=0.15)
    ax.plot(
        b_steps,
        succ_m,
        "o-",
        color="#1f77b4",
        lw=1.8,
        ms=6,
        label=rf"Success (RMSE < {bcfg['tracking_eps']} m/s)",
    )
    ax.fill_between(b_steps, succ_lo, succ_hi, color="#1f77b4", alpha=0.2)
    ax.axvline(2048, color="#d62728", ls=":", lw=1.2, label="Half budget (2048)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(b_steps)
    ax.set_xticklabels([str(b) for b in b_steps], rotation=35, fontsize=8)
    ax.set_ylim(-3, 105)
    ax.set_xlabel(r"Total evaluations / step ($B_{\mathrm{step}}$)")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Success & Survival vs Sampling Budget")
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[1]
    ax.plot(b_steps, prmse_m, "o-", color="#d62728", lw=1.8, ms=6, label="Failure-penalized RMSE")
    ax.fill_between(b_steps, prmse_lo, prmse_hi, color="#d62728", alpha=0.18)
    ax.plot(b_steps, rrmse_m, "^--", color="#ff7f0e", lw=1.3, ms=5, label="Raw velocity RMSE")
    ax.axhline(
        bcfg["tracking_eps"],
        color="gray",
        ls="--",
        lw=1.0,
        label=rf"Tolerance $\epsilon={bcfg['tracking_eps']}$ m/s",
    )
    if "B4098" in results:
        ni_limit = results["B4098"]["penalized_rmse"]["mean"] * 1.10
        ax.axhline(
            ni_limit,
            color="#9467bd",
            ls=":",
            lw=1.2,
            label=rf"$1.10\times$ full DIAL ({ni_limit:.3f})",
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(b_steps)
    ax.set_xticklabels([str(b) for b in b_steps], rotation=35, fontsize=8)
    ax.set_xlabel(r"Total evaluations / step ($B_{\mathrm{step}}$)")
    ax.set_ylabel("Planar Velocity Tracking RMSE (m/s)")
    ax.set_title("Tracking Accuracy vs Sampling Budget")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[2]
    ax.plot(b_steps, lat_ms, "o-", color="#1f77b4", lw=1.8, ms=6, label="Median step latency (ms)")
    ax.axhline(20.0, color="#d62728", ls="--", lw=1.2, label="50 Hz target (20 ms)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(b_steps)
    ax.set_xticklabels([str(b) for b in b_steps], rotation=35, fontsize=8)
    ax.set_xlabel(r"Total evaluations / step ($B_{\mathrm{step}}$)")
    ax.set_ylabel("Control step latency (ms)", color="#1f77b4")
    ax2 = ax.twinx()
    ax2.plot(b_steps, hz, "s--", color="#2ca02c", lw=1.4, ms=5, label="Effective rate (Hz)")
    ax2.set_ylabel("Control frequency (Hz)", color="#2ca02c")
    ax2.grid(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center left", fontsize=7.8)
    ax.set_title("Step Latency Scaling (H=20, 4 knots)")

    n_ics = results[order[0]]["n_ics"]
    n_seeds = len(results[order[0]]["seeds"])
    fig.suptitle(
        f"Controlled DIAL-MPC Baseline (H=20, 4 knots, L=2; {n_ics} ICs x {n_seeds} seeds, 95% cluster bootstrap CIs)",
        fontsize=11.5,
        y=1.03,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"{out_prefix}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {os.path.join(fig_dir, f'{out_prefix}.png')}")


def main():
    """CLI entry point to regenerate Fig. 1 and Fig. 2 from saved baseline artifacts.

    Author: wc2975

    Inputs (CLI):
        --data-dir (str), --fig-dir (str), --budget-json (str).

    Outputs:
        Generates fig1_native_repro.{png,pdf} and fig2_budget_curves.{png,pdf}.

    Pseudo-code:
        parse CLI arguments, configure style, call plot_native_repro() and plot_budget_curves()
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/results")
    parser.add_argument("--fig-dir", default="figures")
    parser.add_argument("--budget-json", default="data/results/baseline_dial.json")
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    setup_style()
    plot_native_repro(args.data_dir, args.fig_dir)
    plot_budget_curves(args.budget_json, args.fig_dir)


if __name__ == "__main__":
    main()
