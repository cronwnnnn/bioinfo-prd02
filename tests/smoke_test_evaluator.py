# -*- coding: utf-8 -*-
"""
Quick end-to-end smoke test for PRD-02 Evaluator Suite.
Verifies:
  1. Real data loading from F:/code/cell/data (E. coli recognition & 50bp strength)
  2. 8D physicochemical feature consistency with promoter_physicochemical.csv
  3. Sigma-70 (-35/-10 box) motif scanning & homopolymer defect detection
  4. Forward pass of FastMotifCNNClassifier & HeterogeneousConvBiGRUPhysRegressor
  5. 5D metrics computation + multi-seed summary + paired t-test & Wilcoxon test
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.data_utils import (
    load_config,
    load_ecoli_strength_data,
    load_ecoli_validity_splits,
)
from evaluator.metrics import compute_5d_group_metrics, compute_paired_significance, summarize_multi_seed
from evaluator.models import FastMotifCNNClassifier, HeterogeneousConvBiGRUPhysRegressor, encode_onehot_batch
from evaluator.motif_bio import analyze_batch_promoter_bio
from evaluator.physicochemical import PHYSCHEM_COLUMNS, extract_batch_physchem


def main():
    cfg = load_config()
    print("[0/5] Checking cross-platform storage routing...")
    print(f"  splits_dir:      {cfg['output_dirs']['splits_dir']}")
    print(f"  checkpoints_dir: {cfg['output_dirs']['checkpoints_dir']}")
    print(f"  eval_results:    {cfg['output_dirs']['eval_results_dir']}")

    print("[1/5] Loading E. coli recognition splits (zero cross-split overlap + [15:65] core window)...")
    reg_splits = load_ecoli_validity_splits(
        cfg["data_paths"]["ecoli_reg_dir"],
        augment_crop_len=50,
        core_start=int(cfg["sequence"]["reg_core_window_start"]),
        seed=42,
    )
    for k, (seqs, labels) in reg_splits.items():
        print(f"  {k}: n={len(seqs)}, pos_rate={labels.mean():.3f}, lens={sorted(set(len(s) for s in seqs))}")
    tr_full = set(s for s in reg_splits["train"][0] if len(s) > 50)
    dv_full = set(s for s in reg_splits["dev"][0] if len(s) > 50)
    te_full = set(s for s in reg_splits["test"][0] if len(s) > 50)
    assert len(tr_full & dv_full) == 0 and len(tr_full & te_full) == 0 and len(dv_full & te_full) == 0, "Cross-split leakage!"

    print("[2/5] Loading E. coli 50bp strength data & verifying 8D physicochemical parity...")
    str_seqs, str_labels, meta = load_ecoli_strength_data(
        cfg["data_paths"]["strength_promoter_npy"],
        cfg["data_paths"]["strength_expr_npy"],
        seq_length=50,
    )
    print(f"  strength: n={len(str_seqs)}, p20={meta['p20_norm']:.3f}, p50={meta['p50_norm']:.3f}, p80={meta['p80_norm']:.3f}")

    phys_arr, phys_df = extract_batch_physchem(str_seqs[:20])
    ref_csv = pd.read_csv(cfg["data_paths"]["strength_physchem_csv"]).iloc[:20][PHYSCHEM_COLUMNS]
    max_abs_err = float(np.max(np.abs(phys_df[PHYSCHEM_COLUMNS].to_numpy() - ref_csv.to_numpy())))
    print(f"  8D physicochemical max abs diff vs reference CSV: {max_abs_err:.2e}")
    assert max_abs_err < 1e-5, f"Physicochemical mismatch: {max_abs_err}"

    print("[3/5] Testing sigma-70 (-35/-10 box) motif & homopolymer scanner...")
    test_seqs = [
        "ACGTACGTTTGACACGATCGATCGATCGATTATAATACGTACGTACGTAC",  # canonical TTGACA + 17bp + TATAAT
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",  # severe homopolymer defect
    ] + str_seqs[:8]
    bio_df = analyze_batch_promoter_bio(test_seqs)
    assert bio_df.loc[0, "has_canonical_motif"] == 1.0, "Failed to detect canonical -35/-10 promoter!"
    assert bio_df.loc[1, "has_homopolymer_defect"] == 1.0, "Failed to flag AAAA... homopolymer defect!"
    print(f"  Canonical synthetic promoter joint_motif={bio_df.loc[0, 'joint_motif_score']:.3f}, spacer={bio_df.loc[0, 'best_spacer_len']:.0f}")

    print("[4/5] Testing neural oracle forward passes...")
    x_oh = encode_onehot_batch(str_seqs[:16], target_len=50)
    p_t = torch.from_numpy(phys_arr[:16]).float()
    cnn = FastMotifCNNClassifier()
    indep = HeterogeneousConvBiGRUPhysRegressor()
    out_cls = cnn(x_oh)
    out_reg = indep(x_oh, p_t)
    assert out_cls.shape == (16,) and out_reg.shape == (16,)
    print(f"  Forward shapes OK: validity={tuple(out_cls.shape)}, indep_reg={tuple(out_reg.shape)}")

    print("[5/5] Testing 5D metrics & multi-seed paired significance...")
    rng = np.random.default_rng(42)
    run_rows = []
    for strat, boost in [("native_sft", 0.0), ("protgpt2_kl", 0.08)]:
        for sd in (42, 123, 2026, 7, 99):
            sample_seqs = str_seqs[100:140]
            b_df = analyze_batch_promoter_bio(sample_seqs)
            per_seq = pd.DataFrame({
                "sequence": sample_seqs,
                "is_valid_alphabet": True,
                "validity_prob": np.clip(0.75 + boost + rng.normal(0, 0.03, len(sample_seqs)), 0, 1),
                "proxy_strength": np.clip(0.28 + boost + rng.normal(0, 0.03, len(sample_seqs)), 0, 1),
                "indep_strength": np.clip(0.27 + boost + rng.normal(0, 0.03, len(sample_seqs)), 0, 1),
                "indep_strength_std": np.full(len(sample_seqs), 0.02),
                "gen_time_sec": 12.5,
                "peak_vram_gb": 1.8,
            })
            for col in b_df.columns:
                per_seq[col] = b_df[col].to_numpy()
            g_phys, _ = extract_batch_physchem(sample_seqs)
            m, _ = compute_5d_group_metrics(
                per_seq, train_seqs=str_seqs[:100], ref_physchem=phys_arr, gen_physchem=g_phys,
                target_strength=meta["p80_norm"], target_level="high",
                target_tolerance=float(cfg["evaluation"]["target_tolerance"]),
            )
            run_rows.append({"strategy": strat, "backbone": "hyenadna", "seed": sd, "round": 0, "target_level": "high", **m})

    run_df = pd.DataFrame(run_rows)
    sum_df = summarize_multi_seed(run_df)
    sig_df = compute_paired_significance(run_df, baseline_strategy="native_sft")
    print(f"  Summary rows={len(sum_df)}, Significance test rows={len(sig_df)}, cols={sig_df.columns.tolist()}")
    assert len(sum_df) == 2 and len(sig_df) > 0 and "cohens_d" in sig_df.columns
    print("\nALL EVALUATOR SMOKE TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
