# -*- coding: utf-8 -*-
"""
PRD-02 Unified Promoter Design Evaluation CLI (`evaluate.py`).

Evaluates one or more generated promoter CSV files (conforming to Team Interface Contract 1)
across all 5 standardized dimensions using BOTH:
  - Proxy Oracle A (gLM Validity + gLM Strength)
  - Independent Evaluator B (3-seed Heterogeneous Conv-BiGRU-PhysChem Ensemble + Motif/PhysChem)

Outputs:
  - per_sequence_scores.csv
  - per_run_metrics.csv
  - summary_mean_std.csv
  - significance_tests.csv (when --baseline_strategy is given and >=2 matched seeds exist)
  - evaluation_report.json

Example usage:
  python evaluator/evaluate.py --inputs results/generated/ --output_dir results/evaluation/run1 --baseline_strategy native_sft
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

from evaluator.data_utils import get_or_create_strength_split, load_config, load_generated_csv
from evaluator.metrics import compute_5d_group_metrics, compute_paired_significance, summarize_multi_seed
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


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="PRD-02 Unified 5D Promoter Design Evaluator.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more generated sequence CSV files or directories containing CSVs.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=cfg["output_dirs"]["eval_results_dir"],
        help="Directory to write evaluation tables and reports.",
    )
    parser.add_argument("--checkpoints_dir", type=str, default=cfg["output_dirs"]["checkpoints_dir"])
    parser.add_argument("--baseline_strategy", type=str, default=None, help="Baseline strategy name for paired tests.")
    parser.add_argument("--target_strength", type=float, default=None, help="Override numeric target strength in [0,1].")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--skip_glm_oracles", action="store_true", help="Skip loading gLM checkpoints (bio/novelty/indep only).")
    parser.add_argument("--ppl_model", type=str, default=None, help="Optional causal gLM name to compute sequence perplexity (e.g. LongSafari/hyenadna-small-32k-seqlen-hf).")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    csv_files = collect_input_csvs(args.inputs)
    print(f"[Evaluator] Found {len(csv_files)} input CSV file(s): {csv_files}")

    # Load frozen training sequences for Novelty computation
    split_data = get_or_create_strength_split(
        promoter_npy=cfg["data_paths"]["strength_promoter_npy"],
        expr_npy=cfg["data_paths"]["strength_expr_npy"],
        splits_dir=cfg["output_dirs"]["splits_dir"],
        seq_length=cfg["sequence"]["target_length"],
        seed=cfg["split_seed"],
    )
    train_seqs = [split_data["seqs"][i] for i in split_data["train_idx"]]
    strength_meta = split_data["meta"]

    # Load Proxy Oracle A & Independent Evaluator B
    proxy_oracle = ProxyOracle(
        checkpoints_dir=args.checkpoints_dir,
        batch_size=args.batch_size,
        load_validity=not args.skip_glm_oracles,
        load_strength=not args.skip_glm_oracles,
    )
    indep_eval = IndependentStrengthEvaluator(
        checkpoints_dir=args.checkpoints_dir,
        batch_size=max(args.batch_size, 128),
    )

    # Concatenate all input candidate CSVs
    all_dfs = [load_generated_csv(fp) for fp in csv_files]
    full_df = pd.concat(all_dfs, ignore_index=True)
    all_seqs = full_df["sequence"].tolist()
    print(f"[Evaluator] Scoring {len(all_seqs)} total candidate promoter sequences...")

    # Batch scoring across all sequences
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

    # Optional causal gLM perplexity / naturalness scoring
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

    # Compute 5D metrics per (strategy, backbone, seed, round, target_level)
    group_cols = ["strategy", "backbone", "seed", "round", "target_level"]
    run_rows = []
    max_train_ids_all = np.full(len(full_df), np.nan, dtype=np.float32)

    for keys, grp_idx in full_df.groupby(group_cols, dropna=False).groups.items():
        idx_arr = np.asarray(grp_idx, dtype=np.int64)
        sub_df = full_df.iloc[idx_arr]
        strat, backbone, seed_val, rnd_val, tgt_lvl = keys

        if args.target_strength is not None:
            tgt_val = float(args.target_strength)
        else:
            lvl = str(tgt_lvl).strip().lower()
            if lvl in ("high", "strong"):
                tgt_val = float(strength_meta["p80_norm"])
            elif lvl in ("medium", "mid", "moderate"):
                tgt_val = float(strength_meta["p50_norm"])
            elif lvl in ("low", "weak"):
                tgt_val = float(strength_meta["p20_norm"])
            else:
                try:
                    tgt_val = float(lvl)
                except ValueError:
                    tgt_val = float(strength_meta["p80_norm"])

        m_dict, sub_max_ids = compute_5d_group_metrics(
            per_seq_df=sub_df,
            train_seqs=train_seqs,
            ref_physchem=indep_eval.ref_physchem,
            gen_physchem=gen_physchem[idx_arr],
            target_strength=tgt_val,
            target_level=str(tgt_lvl),
            validity_threshold=float(cfg["evaluation"]["validity_threshold"]),
            target_tolerance=float(cfg["evaluation"]["target_tolerance"]),
        )
        max_train_ids_all[idx_arr] = sub_max_ids

        row = {
            "strategy": strat,
            "backbone": backbone,
            "seed": seed_val,
            "round": rnd_val,
            "target_level": tgt_lvl,
            **m_dict,
        }
        run_rows.append(row)

    full_df["max_train_identity"] = max_train_ids_all
    run_df = pd.DataFrame(run_rows)
    summary_df = summarize_multi_seed(run_df)

    # Paired statistical significance tests if baseline_strategy specified
    sig_df = pd.DataFrame()
    if args.baseline_strategy:
        sig_df = compute_paired_significance(run_df, baseline_strategy=args.baseline_strategy)

    # Save outputs
    per_seq_path = os.path.join(args.output_dir, "per_sequence_scores.csv")
    per_run_path = os.path.join(args.output_dir, "per_run_metrics.csv")
    summary_path = os.path.join(args.output_dir, "summary_mean_std.csv")
    sig_path = os.path.join(args.output_dir, "significance_tests.csv")
    json_path = os.path.join(args.output_dir, "evaluation_report.json")

    full_df.to_csv(per_seq_path, index=False, encoding="utf-8-sig")
    run_df.to_csv(per_run_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    if not sig_df.empty:
        sig_df.to_csv(sig_path, index=False, encoding="utf-8-sig")

    report_payload = {
        "inputs": csv_files,
        "n_total_sequences": len(full_df),
        "strength_meta": strength_meta,
        "summary_records": summary_df.to_dict(orient="records"),
        "significance_records": sig_df.to_dict(orient="records") if not sig_df.empty else [],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2, ensure_ascii=False, default=str)

    # Pretty console preview of key 5D dimensions
    preview_cols = [
        c for c in [
            "strategy", "round", "n_seeds",
            "validity_pass_rate_fmt", "indep_strength_mean_fmt", "indep_target_hit_rate_fmt",
            "reward_hacking_gap_fmt", "novelty_1_minus_max_id_fmt", "diversity_1_minus_mpi_fmt",
            "canonical_motif_rate_fmt",
        ] if c in summary_df.columns
    ]
    print("\n=== 5D Evaluation Summary ===")
    print(summary_df[preview_cols].to_string(index=False))
    if not sig_df.empty:
        print(f"\n=== Paired Significance Tests vs. '{args.baseline_strategy}' ===")
        print(sig_df[["strategy", "round", "metric", "mean_diff", "paired_t_pvalue", "wilcoxon_pvalue", "significant_005"]].to_string(index=False))

    print(f"\nAll evaluation artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
