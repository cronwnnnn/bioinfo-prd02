# -*- coding: utf-8 -*-
"""
PRD-02 Unified Promoter Design Evaluation CLI (`evaluate.py`) aligned with `G18-PRD-01_数据分类`.

Evaluates generated promoter CSVs across all 5 dimensions using:
  - Final Validity Judge (`validity_oracle`, trained on 5 bacterial species 80/81bp)
  - Proxy Strength Oracle A (`proxy_strength_glm`, trained on `pred_design` 11,528)
  - Independent Final Strength Judge B (`independent_strength_ensemble`, trained on `gen_train` 53,795)
  - Novelty Reference Pool (`gen_train`, 53,795 natural promoters per `04_参照与未用/新颖性参照_说明.md`)
  - Frozen target bins (`w2_judge_freeze`): low=-0.9, mid=-0.1, high=0.7, tol=0.3351210546801682

Example:
  python evaluator/evaluate.py --inputs /mnt/f/code/cell/results/generated --baseline_strategy native_lora_sft
"""

import argparse
import glob
import json
import os
import sys
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.data_utils import load_config, load_generated_csv, load_yeast_strength_jsonl
from evaluator.metrics import (
    compute_5d_group_metrics,
    compute_kmer4_embeddings,
    compute_paired_significance,
    summarize_multi_seed,
)
from evaluator.motif_bio import analyze_batch_promoter_bio
from evaluator.oracle_api import IndependentStrengthEvaluator, ProxyOracle


def collect_input_csvs(inputs: List[str]) -> List[str]:
    files: List[str] = []
    for item in inputs:
        if os.path.isdir(item):
            files.extend(sorted(glob.glob(os.path.join(item, "*.csv"))))
        elif os.path.isfile(item):
            files.append(item)
        else:
            files.extend(sorted(glob.glob(item)))
    if not files:
        raise FileNotFoundError(f"No CSV files found for inputs: {inputs}")
    return files


def resolve_bin_target(target_level: str, bin_target: dict) -> float:
    lvl = str(target_level).strip().lower()
    if lvl in ("high", "strong"):
        return float(bin_target.get("high", 0.7))
    if lvl in ("mid", "medium", "moderate"):
        return float(bin_target.get("mid", -0.1))
    if lvl in ("low", "weak"):
        return float(bin_target.get("low", -0.9))
    try:
        return float(lvl)
    except ValueError:
        return float(bin_target.get("high", 0.7))


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="PRD-02 Unified 5D Promoter Design Evaluator (Group 17 aligned).")
    parser.add_argument("--inputs", nargs="+", required=True, help="Generated CSV file(s) or directory.")
    parser.add_argument("--output_dir", type=str, default=cfg["output_dirs"]["eval_results_dir"])
    parser.add_argument("--checkpoints_dir", type=str, default=cfg["output_dirs"]["checkpoints_dir"])
    parser.add_argument("--baseline_strategy", type=str, default=None)
    parser.add_argument("--target_strength", type=float, default=None, help="Override numeric target strength.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--skip_glm_oracles", action="store_true")
    parser.add_argument("--ppl_model", type=str, default=None, help="Optional causal gLM for sequence perplexity.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    csv_files = collect_input_csvs(args.inputs)
    print(f"[Evaluator] Found {len(csv_files)} input CSV file(s): {csv_files}")

    # Load official Novelty Reference Pool: gen_train (53,795 natural promoters)
    gen_train_path = cfg["data_paths"]["strength_gen_train_jsonl"]
    print(f"[Evaluator] Loading Novelty Reference Pool (gen_train) from {gen_train_path}...")
    ref_seqs, _, _, ref_stats = load_yeast_strength_jsonl(gen_train_path)
    print(f"[Evaluator] Precomputing 4-mer embeddings for {len(ref_seqs)} natural promoters...")
    ref_emb = compute_kmer4_embeddings(ref_seqs)

    # Load Final Validity Judge + Proxy Strength Oracle A + Independent Final Strength Judge B
    proxy_oracle = ProxyOracle(
        checkpoints_dir=args.checkpoints_dir,
        batch_size=args.batch_size,
        load_validity=not args.skip_glm_oracles,
        load_strength=not args.skip_glm_oracles,
        use_s2_guidance_validity=False,  # Final audit uses Final Validity Judge
    )
    indep_eval = IndependentStrengthEvaluator(
        checkpoints_dir=args.checkpoints_dir,
        batch_size=max(args.batch_size, 256),
    )

    all_dfs = [load_generated_csv(fp) for fp in csv_files]
    full_df = pd.concat(all_dfs, ignore_index=True)
    all_seqs = full_df["sequence"].tolist()
    print(f"[Evaluator] Scoring {len(all_seqs)} total candidate promoter sequences...")

    full_df["validity_prob"] = proxy_oracle.predict_validity(all_seqs)
    full_df["proxy_strength"] = proxy_oracle.predict_strength(all_seqs)
    indep_mean, indep_std, gen_physchem = indep_eval.predict_strength(all_seqs)
    full_df["indep_strength"] = indep_mean
    full_df["indep_strength_std"] = indep_std

    bio_df = analyze_batch_promoter_bio(
        all_seqs,
        homopolymer_thresh=int(cfg["sequence"]["homopolymer_threshold"]),
    )
    for col in bio_df.columns:
        full_df[col] = bio_df[col].to_numpy()

    if args.ppl_model:
        from evaluator.perplexity import CausalGLMPerplexityScorer

        print(f"[Evaluator] Computing gLM sequence perplexity with {args.ppl_model}...")
        ppl_scorer = CausalGLMPerplexityScorer(model_name=args.ppl_model, batch_size=args.batch_size)
        nll_arr, ppl_arr = ppl_scorer.score_sequences(all_seqs)
        full_df["glm_nll"] = nll_arr
        full_df["glm_perplexity"] = ppl_arr
    else:
        full_df["glm_nll"] = np.nan
        full_df["glm_perplexity"] = np.nan

    bin_target = cfg["evaluation"]["bin_target"]
    tol = float(cfg["evaluation"]["target_tolerance"])
    leg_thresh = float(cfg["evaluation"]["legality_threshold"])
    nov_thresh = float(cfg["evaluation"]["novelty_identity_threshold"])

    group_cols = ["strategy", "backbone", "seed", "round", "target_level"]
    run_rows = []
    max_ref_ids_all = np.full(len(full_df), np.nan, dtype=np.float32)

    for keys, grp_idx in full_df.groupby(group_cols, dropna=False).groups.items():
        idx_arr = np.asarray(grp_idx, dtype=np.int64)
        sub_df = full_df.iloc[idx_arr]
        strat, backbone, seed_val, rnd_val, tgt_lvl = keys

        tgt_val = float(args.target_strength) if args.target_strength is not None else resolve_bin_target(tgt_lvl, bin_target)

        m_dict, sub_max_ids = compute_5d_group_metrics(
            per_seq_df=sub_df,
            ref_seqs=ref_seqs,
            ref_emb=ref_emb,
            ref_physchem=indep_eval.ref_physchem,
            gen_physchem=gen_physchem[idx_arr],
            target_strength=tgt_val,
            target_level=str(tgt_lvl),
            validity_threshold=leg_thresh,
            target_tolerance=tol,
            novelty_id_threshold=nov_thresh,
        )
        max_ref_ids_all[idx_arr] = sub_max_ids

        run_rows.append(
            {
                "strategy": strat,
                "backbone": backbone,
                "seed": seed_val,
                "round": rnd_val,
                "target_level": tgt_lvl,
                **m_dict,
            }
        )

    full_df["nov_max_identity"] = max_ref_ids_all
    run_df = pd.DataFrame(run_rows)
    summary_df = summarize_multi_seed(run_df)

    sig_df = pd.DataFrame()
    if args.baseline_strategy:
        sig_df = compute_paired_significance(run_df, baseline_strategy=args.baseline_strategy)

    full_df.to_csv(os.path.join(args.output_dir, "per_sequence_scores.csv"), index=False, encoding="utf-8-sig")
    run_df.to_csv(os.path.join(args.output_dir, "per_run_metrics.csv"), index=False, encoding="utf-8-sig")
    summary_df.to_csv(os.path.join(args.output_dir, "summary_mean_std.csv"), index=False, encoding="utf-8-sig")
    if not sig_df.empty:
        sig_df.to_csv(os.path.join(args.output_dir, "significance_tests.csv"), index=False, encoding="utf-8-sig")

    report_payload = {
        "aligned_benchmark": cfg["aligned_benchmark"],
        "inputs": csv_files,
        "n_total_sequences": len(full_df),
        "frozen_eval_contract": {
            "bin_target": bin_target,
            "tol": tol,
            "legality_threshold": leg_thresh,
            "novelty_identity_threshold": nov_thresh,
            "gen_train_ref_stats": ref_stats,
        },
        "summary_records": summary_df.to_dict(orient="records"),
        "significance_records": sig_df.to_dict(orient="records") if not sig_df.empty else [],
    }
    with open(os.path.join(args.output_dir, "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2, ensure_ascii=False, default=str)

    preview_cols = [
        c for c in [
            "strategy", "round", "target_level", "n_seeds",
            "validity_pass_rate_fmt", "indep_strength_mean_fmt", "indep_target_hit_rate_fmt",
            "reward_hacking_gap_fmt", "nov_novelty_rate_fmt", "diversity_1_minus_mpi_fmt",
        ] if c in summary_df.columns
    ]
    print("\n=== 5D Evaluation Summary (Aligned with G18-PRD-01) ===")
    print(summary_df[preview_cols].to_string(index=False))
    if not sig_df.empty:
        print(f"\n=== Paired Significance Tests vs. '{args.baseline_strategy}' ===")
        print(sig_df[["strategy", "round", "target_level", "metric", "mean_diff", "cohens_d", "paired_t_pvalue", "wilcoxon_pvalue", "significant_005"]].to_string(index=False))
    print(f"\nAll evaluation artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
