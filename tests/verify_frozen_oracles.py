# -*- coding: utf-8 -*-
"""
Live verification script confirming all 4 frozen oracle checkpoints load and score
real 81bp test sequences end-to-end without error.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.data_utils import load_config, load_jsonl_records
from evaluator.oracle_api import IndependentStrengthEvaluator, ProxyOracle


def main():
    cfg = load_config()
    ec_test = os.path.join(cfg["data_paths"]["reg_5species_test_dir"], "Escherichia coli", "test.jsonl")
    seqs = [r["seq"].strip().upper() for r in load_jsonl_records(ec_test)[:16]]

    s2_proxy = ProxyOracle(use_s2_guidance_validity=True)
    final_proxy = ProxyOracle(use_s2_guidance_validity=False)
    indep = IndependentStrengthEvaluator()

    res_s2 = s2_proxy.compute_reward(seqs, target_level="high")
    val_judge = final_proxy.predict_validity(seqs)
    indep_m, indep_s, _ = indep.predict_strength(seqs)

    assert not (res_s2["validity_prob"] != res_s2["validity_prob"]).any(), "NaN in S2 validity!"
    assert not (val_judge != val_judge).any(), "NaN in Final validity!"
    assert not (res_s2["proxy_strength"] != res_s2["proxy_strength"]).any(), "NaN in Proxy strength!"
    assert not (indep_m != indep_m).any(), "NaN in Independent strength!"

    print("ALL 4 FROZEN ORACLES LOADED AND SCORED 81bp SEQUENCES SUCCESSFULLY!")
    print(f"  S2 Guidance Validity mean:   {float(res_s2['validity_prob'].mean()):.4f}")
    print(f"  Final Judge Validity mean:   {float(val_judge.mean()):.4f}")
    print(f"  Proxy Strength mean:         {float(res_s2['proxy_strength'].mean()):.4f}")
    print(f"  Independent Strength mean:   {float(indep_m.mean()):.4f} (uncertainty std={float(indep_s.mean()):.4f})")
    print(f"  Composite Reward mean:       {float(res_s2['reward'].mean()):.4f}")


if __name__ == "__main__":
    main()
