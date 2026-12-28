# -*- coding: utf-8 -*-
"""
End-to-end smoke test verifying 100% alignment with `G18-PRD-01_数据分类`:
  1. External storage routing (F:/code/cell or /mnt/f/code/cell)
  2. 5-species recognition (train/dev/test) + Baumanii cross-species OOD zero overlap
  3. Yeast GSE135464 3-way strength splits (gen_train / pred_design / pred_judge) zero overlap
  4. E. coli negative control loading
  5. Neural oracle forward passes (81bp validity + 50bp & 81bp sliding strength)
  6. Fast 53,795-reference Novelty & 5D metrics + 5-seed paired significance (Cohen's d & Wilcoxon)
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.data_utils import (
    load_config,
    load_ecoli_negative_control,
    load_recognition_5species_and_ood,
    load_yeast_strength_three_way,
)
from evaluator.metrics import (
    compute_5d_group_metrics,
    compute_kmer4_embeddings,
    compute_paired_significance,
    summarize_multi_seed,
)
from evaluator.models import FastMotifCNNClassifier, HeterogeneousConvBiGRUPhysRegressor, encode_onehot_batch
from evaluator.motif_bio import analyze_batch_promoter_bio
from evaluator.physicochemical import extract_batch_physchem


def main():
    cfg = load_config()
    print("[0/6] Checking cross-platform paths & F-drive storage routing...")
    print(f"  benchmark_root:  {cfg['data_paths']['benchmark_root']}")
    print(f"  checkpoints_dir: {cfg['output_dirs']['checkpoints_dir']}")
    print(f"  eval_results:    {cfg['output_dirs']['eval_results_dir']}")

    print("[1/6] Loading 5-species recognition splits + Baumanii cross-species OOD...")
    rec = load_recognition_5species_and_ood(
        train_dev_dir=cfg["data_paths"]["reg_5species_train_dev_dir"],
        test_dir=cfg["data_paths"]["reg_5species_test_dir"],
        baumanii_ood_dir=cfg["data_paths"]["reg_baumanii_ood_dir"],
        species_list=cfg["recognition_species_train"],
    )
    for k, (seqs, y, _) in rec.items():
        print(f"  {k:18s}: n={len(seqs):6d}, pos_rate={y.mean():.3f}, lens={sorted(set(len(s) for s in seqs))}")
    assert len(set(rec["train"][0]) & set(rec["test"][0])) == 0
    assert len(set(rec["train"][0]) & set(rec["dev"][0])) == 0
    assert len(set(rec["train"][0]) & set(rec["ood_baumanii_all"][0])) == 0

    print("[2/6] Loading Yeast GSE135464 3-way splits (strictly verifying 0 overlap)...")
    three = load_yeast_strength_three_way(cfg, verify_disjoint=True)
    for k in ("gen_train", "pred_design", "pred_judge"):
        st = three[k]["stats"]
        print(f"  {k:12s}: n={st['n']:6d}, mean={st['mean']:.4f}, std={st['std']:.4f}, range=[{st['min']:.2f}, {st['max']:.2f}]")

    print("[3/6] Loading E. coli negative control...")
    ec_seqs, ec_y = load_ecoli_negative_control(
        cfg["data_paths"]["neg_ctrl_ecoli_promoter_npy"],
        cfg["data_paths"]["neg_ctrl_ecoli_expr_npy"],
    )
    print(f"  E. coli negative control: n={len(ec_seqs)}, log10_expr range=[{ec_y.min():.2f}, {ec_y.max():.2f}]")

    print("[4/6] Testing sigma-70 motif scanner & neural oracle forward passes (81bp + 50bp)...")
    sample_81 = rec["test"][0][:16]
    sample_50 = three["pred_judge"]["seqs"][:16]
    bio_df = analyze_batch_promoter_bio(sample_81)
    assert len(bio_df) == 16

    cnn = FastMotifCNNClassifier()
    indep = HeterogeneousConvBiGRUPhysRegressor()
    out_cls = cnn(encode_onehot_batch(sample_81, target_len=81))
    phys_50, _ = extract_batch_physchem(sample_50)
    out_reg = indep(encode_onehot_batch(sample_50, target_len=50), torch.from_numpy(phys_50).float())
    assert out_cls.shape == (16,) and out_reg.shape == (16,)
    print(f"  Forward shapes OK: validity_81bp={tuple(out_cls.shape)}, indep_reg_50bp={tuple(out_reg.shape)}")

    print("[5/6] Benchmarking fast 53,795-ref Novelty (cross-length 81bp vs 50bp gen_train)...")
    t0 = time.time()
    ref_seqs = three["gen_train"]["seqs"]
    ref_emb = compute_kmer4_embeddings(ref_seqs)
    t_emb = time.time() - t0
    print(f"  Precomputed 53,795 4-mer embeddings in {t_emb:.2f}s")

    print("[6/6] Testing 5D metrics (w2_judge_freeze targets/tol) & 5-seed paired significance...")
    rng = np.random.default_rng(42)
    run_rows = []
    tol = float(cfg["evaluation"]["target_tolerance"])
    tgt_high = float(cfg["evaluation"]["bin_target"]["high"])
    ref_phys_sub, _ = extract_batch_physchem(ref_seqs[:200])

    for strat, err_shift in [("native_sft", 0.35), ("protgpt2_kl", 0.12)]:
        for sd in (42, 123, 2026, 7, 99):
            cand_seqs = rec["test"][0][50:90]  # 40 x 81bp sequences
            b_df = analyze_batch_promoter_bio(cand_seqs)
            per_seq = pd.DataFrame({
                "sequence": cand_seqs,
                "is_valid_alphabet": True,
                "validity_prob": np.clip(0.82 - 0.15 * err_shift + rng.normal(0, 0.03, len(cand_seqs)), 0, 1),
                "proxy_strength": tgt_high - err_shift + rng.normal(0, 0.12, len(cand_seqs)),
                "indep_strength": tgt_high - err_shift - 0.03 + rng.normal(0, 0.12, len(cand_seqs)),
                "indep_strength_std": np.full(len(cand_seqs), 0.05),
                "gen_time_sec": 8.4,
                "peak_vram_gb": 1.6,
            })
            for col in b_df.columns:
                per_seq[col] = b_df[col].to_numpy()
            g_phys, _ = extract_batch_physchem(cand_seqs)
            m, _ = compute_5d_group_metrics(
                per_seq,
                ref_seqs=ref_seqs,
                ref_emb=ref_emb,
                ref_physchem=ref_phys_sub,
                gen_physchem=g_phys,
                target_strength=tgt_high,
                target_level="high",
                validity_threshold=float(cfg["evaluation"]["legality_threshold"]),
                target_tolerance=tol,
                novelty_id_threshold=float(cfg["evaluation"]["novelty_identity_threshold"]),
            )
            run_rows.append({"strategy": strat, "backbone": "hyenadna", "seed": sd, "round": 0, "target_level": "high", **m})

    run_df = pd.DataFrame(run_rows)
    sum_df = summarize_multi_seed(run_df)
    sig_df = compute_paired_significance(run_df, baseline_strategy="native_sft")
    print(f"  Summary rows={len(sum_df)}, Significance test rows={len(sig_df)}")
    print(f"  Sample high hit rate (tol={tol:.4f}):")
    print(sum_df[["strategy", "indep_target_hit_rate_fmt", "nov_novelty_rate_fmt", "diversity_1_minus_mpi_fmt"]].to_string(index=False))
    assert len(sum_df) == 2 and len(sig_df) > 0 and "cohens_d" in sig_df.columns
    print("\nALL GROUP-17 ALIGNED EVALUATOR SMOKE TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
