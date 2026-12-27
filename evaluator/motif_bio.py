# -*- coding: utf-8 -*-
"""
Biological prior validator for bacterial sigma-70 promoters:
- Classic -35 box (TTGACA) and -10 Pribnow box (TATAAT) PWM scanning
- Optimal spacer constraint (15-19 bp, canonical 17 bp) joint motif scoring
- DNA sequence defect checks (homopolymer runs like AAAAAA, dinucleotide repeats like ATATATAT)
"""

import re
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}

# Canonical E. coli sigma-70 Position Frequency Matrices (Harley & Reynolds / RegulonDB consensus)
# Columns: [A, C, G, T]
PFM_MINUS35 = np.array(
    [
        [0.10, 0.08, 0.07, 0.75],  # T
        [0.09, 0.06, 0.07, 0.78],  # T
        [0.12, 0.08, 0.68, 0.12],  # G
        [0.64, 0.12, 0.12, 0.12],  # A
        [0.15, 0.56, 0.14, 0.15],  # C
        [0.52, 0.16, 0.14, 0.18],  # A
    ],
    dtype=np.float64,
)

PFM_MINUS10 = np.array(
    [
        [0.08, 0.06, 0.06, 0.80],  # T
        [0.82, 0.06, 0.05, 0.07],  # A
        [0.18, 0.14, 0.14, 0.54],  # T
        [0.58, 0.14, 0.14, 0.14],  # A
        [0.20, 0.15, 0.15, 0.50],  # A/T
        [0.05, 0.04, 0.04, 0.87],  # T (highly conserved!)
    ],
    dtype=np.float64,
)


def _pfm_to_norm_log_odds(pfm: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Convert PFM to log2-odds PWM against uniform 0.25 background, plus min/max possible scores."""
    pwm = np.log2(np.clip(pfm, 1e-4, 1.0) / 0.25)
    min_score = float(np.sum(np.min(pwm, axis=1)))
    max_score = float(np.sum(np.max(pwm, axis=1)))
    return pwm, min_score, max_score


PWM_35, MIN_35, MAX_35 = _pfm_to_norm_log_odds(PFM_MINUS35)
PWM_10, MIN_10, MAX_10 = _pfm_to_norm_log_odds(PFM_MINUS10)


def _scan_pwm_normalized(seq: str, pwm: np.ndarray, s_min: float, s_max: float) -> np.ndarray:
    """Slide a 6bp PWM across seq and return normalized [0, 1] scores for every valid start position."""
    k = pwm.shape[0]
    n = len(seq)
    if n < k:
        return np.zeros(0, dtype=np.float64)

    scores = np.zeros(n - k + 1, dtype=np.float64)
    denom = max(s_max - s_min, 1e-8)
    for i in range(n - k + 1):
        sub = seq[i : i + k]
        raw = 0.0
        valid = True
        for pos, ch in enumerate(sub):
            b_idx = BASE_TO_IDX.get(ch, -1)
            if b_idx < 0:
                valid = False
                break
            raw += pwm[pos, b_idx]
        scores[i] = (raw - s_min) / denom if valid else 0.0
    return scores


def max_homopolymer_run(seq: str) -> int:
    """Return longest consecutive identical-base run (e.g. 'AAAAAA' -> 6)."""
    if not seq:
        return 0
    best = 1
    curr = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            curr += 1
            if curr > best:
                best = curr
        else:
            curr = 1
    return best


def max_dinuc_repeat_units(seq: str) -> int:
    """Return max consecutive tandem repeats of any 2-mer (e.g. 'ATATATAT' -> 4 units = 8bp)."""
    if len(seq) < 4:
        return 0
    best = 1
    for m in re.finditer(r"([ACGT]{2})(\1+)", seq):
        unit = m.group(1)
        if unit[0] == unit[1]:
            continue  # homopolymer handled separately
        total_len = len(m.group(0))
        best = max(best, total_len // 2)
    return best


def analyze_single_promoter_bio(
    seq: str,
    spacer_min: int = 15,
    spacer_max: int = 19,
    ideal_spacer: int = 17,
    homopolymer_thresh: int = 6,
) -> Dict[str, float]:
    """
    Analyze biological motif plausibility and sequence quality for a single bacterial promoter.

    Returns:
      - box35_best_score: best normalized -35 box PWM score in [0, 1]
      - box10_best_score: best normalized -10 box PWM score in [0, 1]
      - joint_motif_score: best joint (-35 + -10 + spacer penalty) score in [0, 1]
      - best_spacer_len: spacer length (bp between end of -35 and start of -10) for best pair
      - has_canonical_motif: 1.0 if joint_motif_score >= 0.72 and both boxes >= 0.65 else 0.0
      - max_homopolymer: max consecutive identical bases
      - has_homopolymer_defect: 1.0 if max_homopolymer >= homopolymer_thresh else 0.0
      - max_dinuc_repeat: max tandem 2-mer repeat units (e.g., ATATAT -> 3)
    """
    seq = seq.strip().upper()
    s35 = _scan_pwm_normalized(seq, PWM_35, MIN_35, MAX_35)
    s10 = _scan_pwm_normalized(seq, PWM_10, MIN_10, MAX_10)

    box35_best = float(np.max(s35)) if s35.size > 0 else 0.0
    box10_best = float(np.max(s10)) if s10.size > 0 else 0.0

    best_joint = 0.0
    best_spacer = -1
    best_pair_35 = 0.0
    best_pair_10 = 0.0

    # Pair -35 box at i with -10 box at j = i + 6 + spacer
    if s35.size > 0 and s10.size > 0:
        for i in range(len(s35)):
            for spacer in range(spacer_min, spacer_max + 1):
                j = i + 6 + spacer
                if j >= len(s10):
                    break
                # Small penalty for deviating from canonical 17bp spacer
                spacer_bonus = 1.0 - 0.03 * abs(spacer - ideal_spacer)
                joint = 0.5 * (s35[i] + s10[j]) * spacer_bonus
                if joint > best_joint:
                    best_joint = float(joint)
                    best_spacer = spacer
                    best_pair_35 = float(s35[i])
                    best_pair_10 = float(s10[j])

    has_motif = 1.0 if (best_joint >= 0.72 and best_pair_35 >= 0.62 and best_pair_10 >= 0.65) else 0.0
    homo = max_homopolymer_run(seq)
    dinuc = max_dinuc_repeat_units(seq)

    return {
        "box35_best_score": box35_best,
        "box10_best_score": box10_best,
        "joint_motif_score": best_joint,
        "best_spacer_len": float(best_spacer),
        "has_canonical_motif": has_motif,
        "max_homopolymer": float(homo),
        "has_homopolymer_defect": 1.0 if homo >= homopolymer_thresh else 0.0,
        "max_dinuc_repeat": float(dinuc),
    }


def analyze_batch_promoter_bio(
    seqs: Iterable[str],
    homopolymer_thresh: int = 6,
) -> pd.DataFrame:
    """Batch biological prior analysis returning a DataFrame of motif & defect scores."""
    rows: List[Dict[str, float]] = [
        analyze_single_promoter_bio(s, homopolymer_thresh=homopolymer_thresh) for s in seqs
    ]
    return pd.DataFrame(rows)
