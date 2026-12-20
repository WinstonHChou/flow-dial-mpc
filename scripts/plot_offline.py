"""Plot OT-CFM training curves and offline MJX proposal evaluation.

Author: Winston Wei-Han Chou (UNI: wc2975)
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    """Generate Fig. 3 (OT-CFM train/val loss curves and offline MJX best-of-N win rate/margin).

    Author: wc2975

    Inputs (CLI):
        --warm-train (str): Path to train_summary_warm_residual.json.
        --cold-train (str): Path to train_summary_cold_absolute.json.
        --offline-json (str): Path to offline_eval.json.
        --fig-dir (str): Destination figure directory.
        --out-name (str): Output filename stem (default "fig3_offline_eval").

    Outputs:
        Writes <out-name>.png and <out-name>.pdf in fig_dir.

    Pseudo-code:
        load warm/cold training loss histories and offline MJX evaluation JSON
        plot 3-panel figure: OT-CFM loss vs epoch, win rate vs N, and reward margin vs N
        save PNG and PDF figures to fig_dir
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm-train", default="checkpoints/train_summary_warm_residual.json")
    parser.add_argument("--cold-train", default="checkpoints/train_summary_cold_absolute.json")
    parser.add_argument("--offline-json", default="data/results/offline_eval.json")
    parser.add_argument("--fig-dir", default="figures")
    parser.add_argument("--out-name", default="fig3_offline_eval")
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 180,
    })

    with open(args.offline_json) as f:
        off = json.load(f)

    warm_tr = None
    if os.path.exists(args.warm_train):
        with open(args.warm_train) as f:
            warm_tr = json.load(f)
    cold_tr = None
    if os.path.exists(args.cold_train):
        with open(args.cold_train) as f:
            cold_tr = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.0))

    ax = axes[0]
    if warm_tr:
        h = warm_tr["history"]
        ax.plot(h["epoch"], h["train_loss"], color="#1f77b4", lw=1.2, alpha=0.6, label="Warm residual (train)")
        ax.plot(h["epoch"], h["val_loss"], color="#1f77b4", lw=2.0, label="Warm residual (val)")
    if cold_tr:
        h = cold_tr["history"]
        ax.plot(h["epoch"], h["train_loss"], color="#ff7f0e", lw=1.2, alpha=0.6, label="Cold absolute (train)")
        ax.plot(h["epoch"], h["val_loss"], color="#ff7f0e", lw=2.0, label="Cold absolute (val)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("OT-CFM Velocity MSE Loss")
    ax.set_title("Flow Matching Training Curves")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    cands = sorted(int(k) for k in off["gaussian"].keys())
    styles = {
        "warm_euler2": ("o--", "#1f77b4", "Warm Flow (2 Euler)"),
        "warm_euler4": ("o-", "#084594", "Warm Flow (4 Euler)"),
        "cold_euler2": ("s--", "#ff7f0e", "Cold Flow (2 Euler)"),
        "cold_euler4": ("s-", "#b35806", "Cold Flow (4 Euler)"),
    }
    for name, arm_data in off["arms"].items():
        mk, col, lbl = styles.get(name, ("^-", "#2ca02c", name))
        wins = [arm_data[str(nc)]["win_rate_vs_gauss"] * 100.0 for nc in cands]
        ax.plot(cands, wins, mk, color=col, lw=1.7, ms=5.5, label=lbl)
    ax.axhline(50.0, color="gray", ls=":", lw=1.2, label="Parity (50%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(cands)
    ax.set_xticklabels([str(c) for c in cands])
    ax.set_ylim(0, 105)
    ax.set_xlabel(r"Equal candidate count $N_{\mathrm{cand}}$")
    ax.set_ylabel("Win rate vs Gaussian (%)")
    ax.set_title(f"Best Flow > Best Gaussian ({off['n_probes']} held-out states)")
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[2]
    g_best = [off["gaussian"][str(nc)]["best_rew_mean"] for nc in cands]
    ax.plot(cands, g_best, "d-", color="#d62728", lw=1.8, ms=5.5, label="Gaussian (iter 0)")
    for name in ("warm_euler4", "warm_euler2", "cold_euler4"):
        if name in off["arms"]:
            mk, col, lbl = styles[name]
            vals = [off["arms"][name][str(nc)]["best_rew_mean"] for nc in cands]
            ax.plot(cands, vals, mk, color=col, lw=1.6, ms=5, label=lbl)
    ax.axhline(off["dial_teacher_mean_rew"], color="#2ca02c", ls="--", lw=1.2, label=r"Full DIAL $U_t^D$")
    ax.axhline(off["incumbent_mean_rew"], color="gray", ls=":", lw=1.2, label=r"Shifted $\bar{U}_t$")
    ax.set_xscale("log", base=2)
    ax.set_xticks(cands)
    ax.set_xticklabels([str(c) for c in cands])
    ax.set_xlabel(r"Equal candidate count $N_{\mathrm{cand}}$")
    ax.set_ylabel("Mean best-candidate rollout reward")
    ax.set_title("Offline Proposal Quality (Real MJX Rollouts)")
    ax.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.fig_dir, f"{args.out_name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {os.path.join(args.fig_dir, args.out_name + '.png')}")


if __name__ == "__main__":
    main()
