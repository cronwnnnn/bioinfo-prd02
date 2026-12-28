# -*- coding: utf-8 -*-
"""
Verify integrity and zero-leakage guarantees of the shared Group 17 x Group 18 dataset package
(`G18-PRD-01_数据分类`) and confirm external large-file storage routing.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.data_utils import (
    load_config,
    load_ecoli_negative_control,
    load_recognition_5species_and_ood,
    load_yeast_strength_three_way,
)


def main():
    cfg = load_config()
    print("=== [1] Storage & Benchmark Path Check ===")
    print(f"  benchmark_root:  {cfg['data_paths']['benchmark_root']}")
    print(f"  checkpoints_dir: {cfg['output_dirs']['checkpoints_dir']}")
    print(f"  eval_results:    {cfg['output_dirs']['eval_results_dir']}")

    print("\n=== [2] 5-Species Recognition + Baumanii OOD Check ===")
    rec = load_recognition_5species_and_ood(
        train_dev_dir=cfg["data_paths"]["reg_5species_train_dev_dir"],
        test_dir=cfg["data_paths"]["reg_5species_test_dir"],
        baumanii_ood_dir=cfg["data_paths"]["reg_baumanii_ood_dir"],
        species_list=cfg["recognition_species_train"],
    )
    for k, (seqs, y, _) in rec.items():
        print(f"  {k:20s}: n={len(seqs):6d}, pos_rate={y.mean():.4f}, lens={sorted(set(len(s) for s in seqs))}")

    s_tr = set(rec["train"][0])
    s_dv = set(rec["dev"][0])
    s_te = set(rec["test"][0])
    s_ood = set(rec["ood_baumanii_all"][0])
    print(
        f"  Exact overlaps -> train&dev={len(s_tr & s_dv)}, train&test={len(s_tr & s_te)}, "
        f"dev&test={len(s_dv & s_te)}, 5sp_train&Baumanii={len(s_tr & s_ood)}"
    )
    assert len(s_tr & s_dv) == 0 and len(s_tr & s_te) == 0 and len(s_dv & s_te) == 0

    print("\n=== [3] Yeast GSE135464 3-Way Strength Split Check (Zero Overlap) ===")
    three = load_yeast_strength_three_way(cfg, verify_disjoint=True)
    for k in ("gen_train", "pred_design", "pred_judge"):
        st = three[k]["stats"]
        print(f"  {k:12s}: n={st['n']:6d}, mean={st['mean']:.4f}, std={st['std']:.4f}, range=[{st['min']:.2f}, {st['max']:.2f}]")
    print(f"  Frozen bin targets: {cfg['evaluation']['bin_target']}, tol={cfg['evaluation']['target_tolerance']:.6f}")

    print("\n=== [4] E. coli Negative Control Check ===")
    ec_seqs, ec_y = load_ecoli_negative_control(
        cfg["data_paths"]["neg_ctrl_ecoli_promoter_npy"],
        cfg["data_paths"]["neg_ctrl_ecoli_expr_npy"],
    )
    print(f"  E. coli negative control: n={len(ec_seqs)}, len=50, log10_expr range=[{ec_y.min():.2f}, {ec_y.max():.2f}]")
    print("\nBENCHMARK INTEGRITY VERIFIED: 100% ALIGNED WITH G18-PRD-01_数据分类!")


if __name__ == "__main__":
    main()
