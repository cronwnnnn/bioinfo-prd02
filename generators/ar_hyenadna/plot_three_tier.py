# -*- coding: utf-8 -*-
"""Plot low/mid 81bp comparisons and three-tier (low/mid/high) controllability summary for PRD-02 Member B."""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ORDER = ["native_zero_shot", "native_lora_sft", "protgpt2_kl_sft", "protgpt2_kl_rerank"]
COLORS = {
    "native_zero_shot": "#8E9AAF",
    "native_lora_sft": "#457B9D",
    "protgpt2_kl_sft": "#2A9D8F",
    "protgpt2_kl_rerank": "#E76F51",
}
MARKERS = {
    "native_zero_shot": "o",
    "native_lora_sft": "s",
    "protgpt2_kl_sft": "^",
    "protgpt2_kl_rerank": "D",
}


def plot_single_tier(summary_csv: str, out_path: str, tier_label: str, target_val: float) -> None:
    df = pd.read_csv(summary_csv)
    df = df.set_index("strategy").reindex([s for s in ORDER if s in df["strategy"].values]).reset_index()

    metrics = [
        ("validity_pass_rate", "Validity Pass Rate\n(>=0.5)"),
        ("indep_strength_mean", f"Indep. Strength\n(Target={target_val})"),
        ("indep_target_hit_rate", f"Target Hit Rate\n(|pred-({target_val})|<=tol)"),
        ("nov_novelty_rate", "Novelty Rate\n(max id<0.9)"),
        ("diversity_1_minus_mpi", "Diversity\n(1 - MPI)"),
        ("reward_hacking_gap", "Reward Hacking Gap\n(Proxy - Indep)"),
    ]
    labels = [s.replace("_", "\n") for s in df["strategy"]]
    colors = [COLORS[s] for s in df["strategy"]]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), constrained_layout=True)
    for ax, (m, title) in zip(axes.flat, metrics):
        means = df[f"{m}_mean"].to_numpy(dtype=float)
        stds = df[f"{m}_std"].to_numpy(dtype=float)
        x = np.arange(len(df))
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="#222", linewidth=0.7)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        if m == "indep_strength_mean":
            ax.axhline(target_val, color="#D62828", linestyle="--", linewidth=1.1, label=f"target={target_val}")
            ax.legend(fontsize=8)
        elif m == "validity_pass_rate":
            ax.axhline(0.954, color="#6C757D", linestyle=":", linewidth=1.1, label="random GC=0.30 (0.954)")
            ax.legend(fontsize=7.5, loc="lower right")
        elif m == "reward_hacking_gap":
            ax.axhline(0.0, color="#333", linestyle="-", linewidth=0.8)

        vals_all = np.concatenate([means + stds, means - stds, [target_val] if m == "indep_strength_mean" else []])
        span = max(float(np.nanmax(vals_all) - np.nanmin(vals_all)), 0.05)
        pad = 0.03 * span
        for bar, val, sd in zip(bars, means, stds):
            y_txt, va = (val + sd + pad, "bottom") if val >= 0 else (val - sd - pad, "top")
            ax.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{val:.3f}", ha="center", va=va, fontsize=8)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - (0.14 * span if np.min(means) < 0 else 0.0), hi + 0.14 * span)

    fig.suptitle(
        f"PRD-02 Member B: HyenaDNA-small-32k (81bp, {tier_label}={target_val}, 5 seeds, N=500)",
        fontsize=13,
        fontweight="bold",
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_three_tier_controllability(tier_csvs: dict, out_path: str) -> None:
    targets = {"low": -0.9, "mid": -0.1, "high": 0.7}
    tier_order = ["low", "mid", "high"]
    frames = []
    for t in tier_order:
        df = pd.read_csv(tier_csvs[t])
        df["tier"] = t
        df["target_val"] = targets[t]
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)
    xs = np.array([targets[t] for t in tier_order])
    x_labels = [f"{t}\n({targets[t]})" for t in tier_order]

    # Panel 1: Monotonic controllability (indep_strength_mean vs target)
    ax = axes[0, 0]
    ax.plot(xs, xs, linestyle="--", color="#D62828", linewidth=1.3, label="Ideal (pred = target)")
    ax.axhline(-0.3455, linestyle=":", color="#6C757D", linewidth=1.0, label="Yeast train mean (-0.346)")
    for s in ORDER:
        sub = full[full["strategy"] == s].set_index("tier").reindex(tier_order)
        ax.errorbar(
            xs, sub["indep_strength_mean_mean"], yerr=sub["indep_strength_mean_std"],
            marker=MARKERS[s], color=COLORS[s], linewidth=2.0, capsize=3, label=s,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel("Independent Judge Strength")
    ax.set_title("A. Three-Tier Strength Controllability", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel 2: Target hit rate
    ax = axes[0, 1]
    pos = np.arange(3)
    w = 0.19
    for idx, s in enumerate(ORDER):
        sub = full[full["strategy"] == s].set_index("tier").reindex(tier_order)
        ax.bar(
            pos + (idx - 1.5) * w,
            sub["indep_target_hit_rate_mean"],
            yerr=sub["indep_target_hit_rate_std"],
            width=w, capsize=2.5, color=COLORS[s], edgecolor="#222", linewidth=0.5, label=s,
        )
    ax.set_xticks(pos)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel("Target Hit Rate (|pred - target| <= tol)")
    ax.set_title("B. Independent Target Hit Rate", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5)

    # Panel 3: Reward Hacking Gap
    ax = axes[1, 0]
    for idx, s in enumerate(ORDER):
        sub = full[full["strategy"] == s].set_index("tier").reindex(tier_order)
        ax.bar(
            pos + (idx - 1.5) * w,
            sub["reward_hacking_gap_mean"],
            yerr=sub["reward_hacking_gap_std"],
            width=w, capsize=2.5, color=COLORS[s], edgecolor="#222", linewidth=0.5, label=s,
        )
    ax.axhline(0.0, color="#333", linewidth=0.8)
    ax.set_xticks(pos)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylabel("Proxy - Independent Strength")
    ax.set_title("C. Reward Hacking Gap (Signed)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 4: Novelty vs Homopolymer defect
    ax = axes[1, 1]
    for s in ORDER:
        sub = full[full["strategy"] == s].set_index("tier").reindex(tier_order)
        ax.errorbar(
            pos, sub["nov_novelty_rate_mean"], yerr=sub["nov_novelty_rate_std"],
            marker=MARKERS[s], color=COLORS[s], linewidth=2.0, capsize=3, label=f"{s} (novelty)",
        )
    ax.set_xticks(pos)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylim(0.7, 1.04)
    ax.set_ylabel("Novelty Rate (max id < 0.9)")
    ax.set_title("D. Novelty Preservation Across Targets", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="lower left")

    fig.suptitle(
        "PRD-02 Member B: Three-Tier Conditional Control (HyenaDNA-small-32k, 81bp, 5 seeds, N=500)",
        fontsize=13,
        fontweight="bold",
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--results_root",
        type=str,
        default=os.path.join(os.environ.get("PRD02_OUTPUT_DIR", "prd02_outputs"), "results"),
    )
    args = p.parse_args()
    plots_dir = os.path.join(args.results_root, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    tier_csvs = {
        "low": os.path.join(args.results_root, "main_low_81bp", "evaluation", "summary_mean_std.csv"),
        "mid": os.path.join(args.results_root, "main_mid_81bp", "evaluation", "summary_mean_std.csv"),
        "high": os.path.join(args.results_root, "main_81bp", "evaluation", "summary_mean_std.csv"),
    }
    if os.path.exists(tier_csvs["low"]):
        plot_single_tier(tier_csvs["low"], os.path.join(plots_dir, "low_81bp_comparison.png"), "low", -0.9)
        print("Saved low_81bp_comparison.png")
    if os.path.exists(tier_csvs["mid"]):
        plot_single_tier(tier_csvs["mid"], os.path.join(plots_dir, "mid_81bp_comparison.png"), "mid", -0.1)
        print("Saved mid_81bp_comparison.png")
    if all(os.path.exists(v) for v in tier_csvs.values()):
        plot_three_tier_controllability(tier_csvs, os.path.join(plots_dir, "three_tier_controllability.png"))
        print("Saved three_tier_controllability.png")


if __name__ == "__main__":
    main()
