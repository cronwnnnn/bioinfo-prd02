# -*- coding: utf-8 -*-
"""
Generate or verify the frozen 80/10/10 E. coli 50bp promoter strength split JSON
for PRD-02 team members and Group 17 (PRD-01) alignment.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.data_utils import get_or_create_strength_split, load_config


def main():
    cfg = load_config()
    sp = get_or_create_strength_split(
        promoter_npy=cfg["data_paths"]["strength_promoter_npy"],
        expr_npy=cfg["data_paths"]["strength_expr_npy"],
        splits_dir=cfg["output_dirs"]["splits_dir"],
        seq_length=int(cfg["sequence"]["target_length"]),
        seed=int(cfg["split_seed"]),
    )
    size_kb = os.path.getsize(sp["split_file"]) / 1024.0
    print(f"Frozen split ready: {sp['split_file']} ({size_kb:.1f} KB)")
    print(
        f"Sizes -> train: {len(sp['train_idx'])}, val: {len(sp['val_idx'])}, test: {len(sp['test_idx'])}"
    )
    print(
        f"Quantiles (norm [0,1]) -> p20={sp['meta']['p20_norm']:.4f}, "
        f"p50={sp['meta']['p50_norm']:.4f}, p80={sp['meta']['p80_norm']:.4f}, p90={sp['meta']['p90_norm']:.4f}"
    )


if __name__ == "__main__":
    main()
