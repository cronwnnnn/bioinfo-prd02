# -*- coding: utf-8 -*-
"""
8D DNA Physicochemical feature extractor & distribution alignment validator.
Matches the exact feature definitions in strenth/src/physicochemical_features.py
so generated sequences can be compared directly against real E. coli promoters.
"""

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance


PHYSCHEM_COLUMNS = [
    "gc_content",
    "at_content",
    "gc_skew",
    "at_skew",
    "melting_temp",
    "bendability",
    "stacking_energy",
    "entropy",
]

# Trinucleotide bendability scores (consistent with course reference script)
BENDABILITY = {
    "AAA": 0.95, "AAT": 0.93, "AAG": 0.96, "AAC": 0.94,
    "ATA": 0.92, "ATT": 0.91, "ATG": 0.93, "ATC": 0.92,
    "AGA": 0.97, "AGT": 0.96, "AGG": 0.98, "AGC": 0.96,
    "ACA": 0.90, "ACT": 0.89, "ACG": 0.91, "ACC": 0.90,
    "TAA": 0.93, "TAT": 0.91, "TAG": 0.94, "TAC": 0.92,
    "TTA": 0.92, "TTT": 0.90, "TTG": 0.91, "TTC": 0.90,
    "TGA": 0.95, "TGT": 0.94, "TGG": 0.96, "TGC": 0.94,
    "TCA": 0.89, "TCT": 0.88, "TCG": 0.90, "TCC": 0.89,
    "GAA": 0.97, "GAT": 0.95, "GAG": 0.98, "GAC": 0.96,
    "GTA": 0.96, "GTT": 0.94, "GTG": 0.97, "GTC": 0.95,
    "GGA": 0.99, "GGT": 0.98, "GGG": 1.00, "GGC": 0.99,
    "GCA": 0.92, "GCT": 0.91, "GCG": 0.93, "GCC": 0.92,
    "CAA": 0.94, "CAT": 0.92, "CAG": 0.95, "CAC": 0.93,
    "CTA": 0.93, "CTT": 0.91, "CTG": 0.94, "CTC": 0.92,
    "CGA": 0.96, "CGT": 0.95, "CGG": 0.97, "CGC": 0.96,
    "CCA": 0.90, "CCT": 0.89, "CCG": 0.91, "CCC": 0.90,
}

# Nearest-neighbor dinucleotide stacking energy (kcal/mol)
STACKING_ENERGY = {
    "AA": -1.00, "AT": -0.88, "TA": -0.58, "CA": -1.45,
    "GT": -1.44, "CT": -1.28, "GA": -1.30, "CG": -2.17,
    "GC": -2.24, "GG": -1.84, "AG": -1.28, "AC": -1.45,
    "TG": -1.44, "TC": -1.30, "CC": -1.84, "TT": -1.00,
}


def extract_single_physchem(seq: str) -> np.ndarray:
    """Compute the 8 physicochemical features for a single DNA sequence."""
    seq = seq.strip().upper()
    n = len(seq)
    if n == 0:
        return np.zeros(8, dtype=np.float32)

    ca = seq.count("A")
    ct = seq.count("T")
    cg = seq.count("G")
    cc = seq.count("C")

    gc = (cg + cc) / n
    at = (ca + ct) / n
    gc_skew = (cg - cc) / (cg + cc) if (cg + cc) > 0 else 0.0
    at_skew = (ca - ct) / (ca + ct) if (ca + ct) > 0 else 0.0
    tm = 4.0 * (cg + cc) + 2.0 * (ca + ct)

    if n >= 3:
        b_vals = [BENDABILITY[seq[i : i + 3]] for i in range(n - 2) if seq[i : i + 3] in BENDABILITY]
        bend = float(np.mean(b_vals)) if b_vals else 0.0
    else:
        bend = 0.0

    if n >= 2:
        s_vals = [STACKING_ENERGY[seq[i : i + 2]] for i in range(n - 1) if seq[i : i + 2] in STACKING_ENERGY]
        stack = float(np.mean(s_vals)) if s_vals else 0.0
    else:
        stack = 0.0

    probs = np.array([ca, cc, cg, ct], dtype=np.float64) / n
    probs = probs[probs > 0]
    ent = float(-np.sum(probs * np.log2(probs))) if probs.size > 0 else 0.0

    return np.array([gc, at, gc_skew, at_skew, tm, bend, stack, ent], dtype=np.float32)


def extract_batch_physchem(seqs: Iterable[str]) -> Tuple[np.ndarray, pd.DataFrame]:
    """Extract 8D physicochemical feature matrix (N, 8) and DataFrame for a batch of sequences."""
    arr = np.vstack([extract_single_physchem(s) for s in seqs]) if seqs else np.zeros((0, 8), dtype=np.float32)
    df = pd.DataFrame(arr, columns=PHYSCHEM_COLUMNS)
    return arr, df


def compare_physchem_distributions(
    gen_feats: np.ndarray,
    ref_feats: np.ndarray,
) -> Dict[str, float]:
    """
    Quantify how closely generated promoters match real E. coli promoters across 8D physicochemical space.
    Uses standardized Wasserstein-1 distance and two-sample KS statistic per feature.
    Lower values indicate closer match to natural promoter biophysics.
    """
    if len(gen_feats) == 0 or len(ref_feats) == 0:
        return {"physchem_mean_std_w1": float("nan"), "physchem_mean_ks": float("nan")}

    metrics: Dict[str, float] = {}
    std_w1_list: List[float] = []
    ks_list: List[float] = []

    for idx, col in enumerate(PHYSCHEM_COLUMNS):
        g = gen_feats[:, idx]
        r = ref_feats[:, idx]
        r_std = float(np.std(r)) + 1e-8
        w1_raw = float(wasserstein_distance(g, r))
        w1_std = w1_raw / r_std
        ks_stat = float(ks_2samp(g, r).statistic)

        metrics[f"w1_std_{col}"] = w1_std
        metrics[f"ks_{col}"] = ks_stat
        std_w1_list.append(w1_std)
        ks_list.append(ks_stat)

    metrics["physchem_mean_std_w1"] = float(np.mean(std_w1_list))
    metrics["physchem_mean_ks"] = float(np.mean(ks_list))
    return metrics
