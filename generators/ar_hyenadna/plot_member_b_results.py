# -*- coding: utf-8 -*-
"""Generate clean summary plots for PRD-02 Member B (main comparison, few-shot curve, KL beta trade-off)."""

import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_main_comparison(summary_csv: str, out_path: str) -> None:
    df = pd.read_csv(summary_csv)
    order = ["native_zero_shot", "native_lora_sft", "protgpt2_kl_sft", "protgpt2_kl_rerank"]
    df = df.set_index("strategy").reindex([s for s in order if s in df["strategy"].values]).reset_index()

    metrics = [
        ("validity_pass_rate", "Validity Pass Rate\n(>=0.5)"),
        ("indep_strength_mean", "Indep. Strength\n(Target=0.7)"),
        ("indep_target_hit_rate", "Target Hit Rate\n(|pred-0.7|<=tol)"),
        ("nov_novelty_rate", "Novelty Rate\n(max id<0.9)"),
        ("diversity_1_minus_mpi", "Diversity\n(1 - MPI)"),
        ("reward_hacking_gap", "Reward Hacking Gap\n(Proxy - Indep)"),
    ]
    labels = [s.replace("_", "\n") for s in df["strategy"]]
    colors = ["#8E9AAF", "#457B9D", "#2A9D8F", "#E76F51"][: len(df)]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for ax, (m, title) in zip(axes.flat, metrics):
        means = df[f"{m}_mean"].to_numpy()
        stds = df[f"{m}_std"].to_numpy()
        x = np.arange(len(df))
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="#222", linewidth=0.7)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if m == "indep_strength_mean":
            ax.axhline(0.7, color="#D62828", linestyle="--", linewidth=1.0, label="target=0.7")
            ax.legend(fontsize=8)
        elif m == "reward_hacking_gap":
            ax.axhline(0.0, color="#333", linestyle="-", linewidth=0.8)
        span = max(float(np.nanmax(means + stds) - np.nanmin(means - stds)), 0.05)
        pad = 0.03 * span
        for bar, val, sd in zip(bars, means, stds):
            if val >= 0:
                y_txt, va = val + sd + pad, "bottom"
            else:
                y_txt, va = val - sd - pad, "top"
            ax.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{val:.3f}", ha="center", va=va, fontsize=8)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - (0.14 * span if np.min(means) < 0 else 0.0), hi + (0.14 * span if np.max(means) >= 0 else 0.0))

    fig.suptitle("PRD-02 Member B: HyenaDNA-small-32k (81bp, high=0.7, 5 seeds, N=500)", fontsize=13, fontweight="bold")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_fewshot_curve(summary_csv: str, out_path: str) -> None:
    df = pd.read_csv(summary_csv)
    rows = []
    for _, r in df.iterrows():
        m = re.match(r"fs_k(full|\d+)_b(\d+p\d+)", str(r["strategy"]))
        if not m:
            continue
        k_str, b_str = m.group(1), m.group(2).replace("p", ".")
        k_val = 8200 if k_str == "full" else int(k_str)
        rows.append((k_val, k_str, float(b_str), r))
    if not rows:
        return
    rows.sort(key=lambda t: (t[2], t[0]))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    panels = [
        ("indep_strength_mean", "Indep. Strength Mean"),
        ("nov_novelty_rate", "Novelty Rate (<0.9)"),
        ("diversity_1_minus_mpi", "Diversity (1 - MPI)"),
    ]
    beta_styles = {0.0: ("#457B9D", "o", "No KL (beta=0.0)"), 0.1: ("#2A9D8F", "s", "ProtGPT2 KL (beta=0.1)")}

    for ax, (m, title) in zip(axes, panels):
        for beta, (col, mk, lbl) in beta_styles.items():
            sub = [t for t in rows if abs(t[2] - beta) < 1e-6]
            if not sub:
                continue
            xs = [t[0] for t in sub]
            ys = [t[3][f"{m}_mean"] for t in sub]
            es = [t[3][f"{m}_std"] for t in sub]
            ax.errorbar(xs, ys, yerr=es, marker=mk, color=col, linewidth=2, capsize=3, label=lbl)
        ax.set_xscale("log")
        ax.set_xticks([64, 256, 1024, 4096, 8200])
        ax.set_xticklabels(["64", "256", "1024", "4096", "Full"], fontsize=9)
        ax.set_xlabel("Few-shot Training Size k")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.suptitle("Few-shot Migration Curve: NLL vs. NLL + KL Regularization (81bp, 3 seeds)", fontsize=12.5, fontweight="bold")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_kl_ablation(summary_csv: str, out_path: str) -> None:
    df = pd.read_csv(summary_csv)
    rows = []
    for _, r in df.iterrows():
        m = re.match(r"klscan_b(\d+p\d+)", str(r["strategy"]))
        if not m:
            continue
        rows.append((float(m.group(1).replace("p", ".")), r))
    if not rows:
        return
    rows.sort(key=lambda t: t[0])

    betas = [t[0] for t in rows]
    labels = [f"{b:.2f}" for b in betas]
    x = np.arange(len(betas))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    panels = [
        ("indep_strength_mean", "Indep. Strength Mean", "#E76F51"),
        ("validity_pass_rate", "Validity Pass Rate (>=0.5)", "#457B9D"),
        ("diversity_1_minus_mpi", "Diversity (1 - MPI)", "#2A9D8F"),
    ]
    for ax, (m, title, col) in zip(axes, panels):
        ys = [t[1][f"{m}_mean"] for t in rows]
        es = [t[1][f"{m}_std"] for t in rows]
        ax.errorbar(x, ys, yerr=es, marker="o", color=col, linewidth=2, capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_xlabel("KL Weight (beta_kl)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("KL Coefficient Ablation at k=256 (81bp, 3 seeds)", fontsize=12.5, fontweight="bold")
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

    main_csv = os.path.join(args.results_root, "main_81bp", "evaluation", "summary_mean_std.csv")
    if os.path.exists(main_csv):
        plot_main_comparison(main_csv, os.path.join(plots_dir, "main_81bp_comparison.png"))
        print("Saved main_81bp_comparison.png")

    fs_csv = os.path.join(args.results_root, "ablation_fewshot", "evaluation", "summary_mean_std.csv")
    if os.path.exists(fs_csv):
        plot_fewshot_curve(fs_csv, os.path.join(plots_dir, "ablation_fewshot_curve.png"))
        print("Saved ablation_fewshot_curve.png")

    kl_csv = os.path.join(args.results_root, "ablation_kl_beta", "evaluation", "summary_mean_std.csv")
    if os.path.exists(kl_csv):
        plot_kl_ablation(kl_csv, os.path.join(plots_dir, "ablation_kl_beta.png"))
        print("Saved ablation_kl_beta.png")


if __name__ == "__main__":
    main()
