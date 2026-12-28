# -*- coding: utf-8 -*-
"""
Orchestrator for all PRD-02 Member B (Yang Siqi) experiments on HyenaDNA-small-32k:
  1. main_81bp:               5 seeds {42,123,2026,7,99}, N=500, 81bp, high(0.7)
                              (native_zero_shot, native_lora_sft, protgpt2_kl_sft, protgpt2_kl_rerank)
  2. ablation_fewshot:        3 seeds {42,123,2026}, k in {64,256,1024,4096,full} x beta_kl in {0.0,0.1}
  3. ablation_kl_beta:        3 seeds {42,123,2026}, k=256, beta_kl in {0.0,0.05,0.1,0.5,1.0}
  4. diagnostic_50bp_vs_81bp: 3 seeds {42,123,2026}, seq_len=50 vs 81 comparison (separate folder!)

Each suite is evaluated independently by the frozen `evaluator/evaluate.py` so main tables
remain unpolluted by ablations or 50bp length diagnostics.
"""

import argparse
import os
import subprocess
import sys

BACKBONE = "LongSafari/hyenadna-small-32k-seqlen-hf"
SEEDS_5 = ["42", "123", "2026", "7", "99"]
SEEDS_3 = ["42", "123", "2026"]


def run_cmd(cmd: list) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_eval(gen_dir: str, eval_dir: str, baseline_strategy: str, ppl_model: str = None) -> None:
    cmd = [
        sys.executable,
        "evaluator/evaluate.py",
        "--inputs",
        gen_dir,
        "--output_dir",
        eval_dir,
        "--baseline_strategy",
        baseline_strategy,
    ]
    if ppl_model:
        cmd.extend(["--ppl_model", ppl_model])
    run_cmd(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all PRD-02 Member B experiments.")
    parser.add_argument(
        "--output_root",
        type=str,
        default=os.path.join(os.environ.get("PRD02_OUTPUT_DIR", "prd02_outputs"), "results"),
    )
    parser.add_argument(
        "--ckpt_root",
        type=str,
        default=os.path.join(os.environ.get("PRD02_OUTPUT_DIR", "prd02_outputs"), "member_b_ckpts"),
    )
    parser.add_argument("--primary_fewshot_k", type=int, default=256)
    parser.add_argument("--primary_beta_kl", type=float, default=0.1)
    parser.add_argument("--rerank_k", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_homopolymer", type=int, default=0)
    parser.add_argument("--suites", nargs="+", default=["main", "fewshot", "kl", "len_diag"])
    args = parser.parse_args()

    cli = [sys.executable, "generators/ar_hyenadna/train_and_generate.py"]

    # 1. Main 81bp table (5 seeds, N=500, high=0.7)
    if "main" in args.suites:
        main_gen = os.path.join(args.output_root, "main_81bp", "generated")
        main_eval = os.path.join(args.output_root, "main_81bp", "evaluation")
        sft_ckpt = os.path.join(args.ckpt_root, "main_native_lora_sft")
        kl_ckpt = os.path.join(args.ckpt_root, "main_protgpt2_kl_sft")

        run_cmd(cli + [
            "--strategy", "native_zero_shot",
            "--backbone", BACKBONE,
            "--target_level", "high",
            "--seq_len", "81", "--n_samples", "500",
            "--temperature", str(args.temperature),
            "--max_homopolymer", str(args.max_homopolymer),
            "--seeds", *SEEDS_5,
            "--output_dir", main_gen,
            "--skip_existing",
        ])
        run_cmd(cli + [
            "--strategy", "native_lora_sft",
            "--backbone", BACKBONE,
            "--target_level", "high",
            "--subset_mode", "tol", "--fewshot_k", "0",
            "--epochs", "8", "--batch_size", "64", "--lr", "1e-3",
            "--seq_len", "81", "--n_samples", "500",
            "--temperature", str(args.temperature),
            "--max_homopolymer", str(args.max_homopolymer),
            "--seeds", *SEEDS_5,
            "--output_dir", main_gen,
            "--save_ckpt_dir", sft_ckpt,
            "--skip_existing",
        ])
        run_cmd(cli + [
            "--strategy", "protgpt2_kl_sft",
            "--backbone", BACKBONE,
            "--target_level", "high",
            "--subset_mode", "tol",
            "--fewshot_k", str(args.primary_fewshot_k),
            "--beta_kl", str(args.primary_beta_kl),
            "--epochs", "8", "--auto_fewshot_epochs",
            "--batch_size", "64", "--lr", "1e-3",
            "--seq_len", "81", "--n_samples", "500",
            "--temperature", str(args.temperature),
            "--max_homopolymer", str(args.max_homopolymer),
            "--seeds", *SEEDS_5,
            "--output_dir", main_gen,
            "--save_ckpt_dir", kl_ckpt,
            "--skip_existing",
        ])
        run_cmd(cli + [
            "--strategy", "protgpt2_kl_rerank",
            "--backbone", BACKBONE,
            "--target_level", "high",
            "--subset_mode", "tol",
            "--fewshot_k", str(args.primary_fewshot_k),
            "--beta_kl", str(args.primary_beta_kl),
            "--rerank_k", str(args.rerank_k),
            "--seq_len", "81", "--n_samples", "500",
            "--temperature", str(args.temperature),
            "--max_homopolymer", str(args.max_homopolymer),
            "--seeds", *SEEDS_5,
            "--load_ckpt_dir", kl_ckpt,
            "--output_dir", main_gen,
            "--skip_existing",
        ])
        run_eval(main_gen, main_eval, baseline_strategy="native_lora_sft", ppl_model=BACKBONE)

    # 2. Few-shot curve ablation (3 seeds)
    if "fewshot" in args.suites:
        fs_gen = os.path.join(args.output_root, "ablation_fewshot", "generated")
        fs_eval = os.path.join(args.output_root, "ablation_fewshot", "evaluation")
        for k in [64, 256, 1024, 4096, 0]:
            k_tag = "full" if k == 0 else str(k)
            for beta in [0.0, 0.1]:
                strat_mode = "native_lora_sft" if beta == 0.0 else "protgpt2_kl_sft"
                label = f"fs_k{k_tag}_b{beta:.2f}".replace(".", "p")
                run_cmd(cli + [
                    "--strategy", strat_mode,
                    "--strategy_label", label,
                    "--backbone", BACKBONE,
                    "--target_level", "high",
                    "--subset_mode", "tol",
                    "--fewshot_k", str(k),
                    "--beta_kl", str(beta),
                    "--epochs", "8", "--auto_fewshot_epochs",
                    "--batch_size", "64", "--lr", "1e-3",
                    "--seq_len", "81", "--n_samples", "500",
                    "--temperature", str(args.temperature),
                    "--max_homopolymer", str(args.max_homopolymer),
                    "--seeds", *SEEDS_3,
                    "--output_dir", fs_gen,
                    "--skip_existing",
                ])
        run_eval(fs_gen, fs_eval, baseline_strategy="fs_kfull_b0p00")

    # 3. KL beta ablation at k=primary_fewshot_k (3 seeds)
    if "kl" in args.suites:
        kl_gen = os.path.join(args.output_root, "ablation_kl_beta", "generated")
        kl_eval = os.path.join(args.output_root, "ablation_kl_beta", "evaluation")
        for beta in [0.0, 0.05, 0.1, 0.5, 1.0]:
            strat_mode = "native_lora_sft" if beta == 0.0 else "protgpt2_kl_sft"
            label = f"klscan_b{beta:.2f}".replace(".", "p")
            run_cmd(cli + [
                "--strategy", strat_mode,
                "--strategy_label", label,
                "--backbone", BACKBONE,
                "--target_level", "high",
                "--subset_mode", "tol",
                "--fewshot_k", str(args.primary_fewshot_k),
                "--beta_kl", str(beta),
                "--epochs", "8", "--auto_fewshot_epochs",
                "--batch_size", "64", "--lr", "1e-3",
                "--seq_len", "81", "--n_samples", "500",
                "--temperature", str(args.temperature),
                "--max_homopolymer", str(args.max_homopolymer),
                "--seeds", *SEEDS_3,
                "--output_dir", kl_gen,
                "--skip_existing",
            ])
        run_eval(kl_gen, kl_eval, baseline_strategy="klscan_b0p00")

    # 4. Length extrapolation diagnostic: 50bp (native yeast) vs 81bp (target bacterial)
    if "len_diag" in args.suites:
        ld_gen = os.path.join(args.output_root, "diagnostic_50bp_vs_81bp", "generated")
        ld_eval = os.path.join(args.output_root, "diagnostic_50bp_vs_81bp", "evaluation")
        sft_ckpt = os.path.join(args.ckpt_root, "main_native_lora_sft")
        kl_ckpt = os.path.join(args.ckpt_root, "main_protgpt2_kl_sft")
        for seq_len in [50, 81]:
            run_cmd(cli + [
                "--strategy", "native_zero_shot",
                "--strategy_label", f"zero_shot_len{seq_len}",
                "--backbone", BACKBONE, "--target_level", "high",
                "--seq_len", str(seq_len), "--n_samples", "500",
                "--temperature", str(args.temperature),
                "--seeds", *SEEDS_3,
                "--output_dir", ld_gen,
                "--skip_existing",
            ])
            run_cmd(cli + [
                "--strategy", "native_lora_sft",
                "--strategy_label", f"lora_sft_len{seq_len}",
                "--backbone", BACKBONE, "--target_level", "high",
                "--subset_mode", "tol", "--fewshot_k", "0",
                "--epochs", "8", "--batch_size", "64", "--lr", "1e-3",
                "--seq_len", str(seq_len), "--n_samples", "500",
                "--temperature", str(args.temperature),
                "--seeds", *SEEDS_3,
                "--load_ckpt_dir", sft_ckpt,
                "--output_dir", ld_gen,
                "--skip_existing",
            ])
            run_cmd(cli + [
                "--strategy", "protgpt2_kl_sft",
                "--strategy_label", f"protgpt2_kl_len{seq_len}",
                "--backbone", BACKBONE, "--target_level", "high",
                "--subset_mode", "tol",
                "--fewshot_k", str(args.primary_fewshot_k),
                "--beta_kl", str(args.primary_beta_kl),
                "--epochs", "8", "--auto_fewshot_epochs",
                "--batch_size", "64", "--lr", "1e-3",
                "--seq_len", str(seq_len), "--n_samples", "500",
                "--temperature", str(args.temperature),
                "--seeds", *SEEDS_3,
                "--load_ckpt_dir", kl_ckpt,
                "--output_dir", ld_gen,
                "--skip_existing",
            ])
        run_eval(ld_gen, ld_eval, baseline_strategy="lora_sft_len50")

    print("\nALL REQUESTED MEMBER B SUITES COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
