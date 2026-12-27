# -*- coding: utf-8 -*-
"""
5-Dimensional Standardized Promoter Design Metrics & Paired Statistical Significance Tests:
  1. Validity (classifier pass rate, mean probability, canonical -35/-10 motif rate, defect rate)
  2. Effectiveness (Proxy Oracle A & Independent Evaluator B strength, target MAE/hit rate,
                    Reward Hacking gap = Proxy - Independent, 8D physicochemical Wasserstein/KS)
  3. Novelty (max sequence identity to training promoters, 1 - max_id, 4-mer embedding NN cosine dist)
  4. Diversity (unique ratio, internal mean pairwise identity, 1 - MPI, 3-mer Shannon entropy)
  5. Efficiency (mean generation time, peak GPU VRAM)
"""

from collections import Counter
from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t, ttest_rel, wilcoxon

from evaluator.physicochemical import compare_physchem_distributions


# Precompute 4-mer index mapping (256 dims) for fast embedding-space nearest-neighbor novelty
KMERS_4 = ["".join(p) for p in product("ACGT", repeat=4)]
KMER4_TO_IDX = {k: i for i, k in enumerate(KMERS_4)}


def _seqs_to_byte_matrix(seqs: List[str]) -> Optional[np.ndarray]:
    """Convert equal-length DNA strings to uint8 matrix (N, L) for blazing-fast vectorized Hamming."""
    if not seqs:
        return None
    L = len(seqs[0])
    if any(len(s) != L for s in seqs):
        return None
    return np.frombuffer("".join(seqs).encode("ascii", errors="replace"), dtype=np.uint8).reshape(len(seqs), L)


def _seq_identity_varlen(a: str, b: str) -> float:
    """Fallback normalized sequence identity for variable-length sequences."""
    try:
        from rapidfuzz.distance import Levenshtein

        max_l = max(len(a), len(b), 1)
        return 1.0 - (Levenshtein.distance(a, b) / max_l)
    except ImportError:
        from difflib import SequenceMatcher

        return SequenceMatcher(None, a, b).ratio()


def compute_kmer4_embeddings(seqs: List[str]) -> np.ndarray:
    """Compute L2-normalized 256D 4-mer frequency embeddings for a batch of DNA sequences."""
    mat = np.zeros((len(seqs), 256), dtype=np.float32)
    for row_idx, seq in enumerate(seqs):
        s = seq.strip().upper()
        n_k = len(s) - 3
        if n_k <= 0:
            continue
        for j in range(n_k):
            idx = KMER4_TO_IDX.get(s[j : j + 4], -1)
            if idx >= 0:
                mat[row_idx, idx] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
    return mat / norms


def compute_novelty_metrics(
    gen_seqs: List[str],
    train_seqs: List[str],
    chunk_size: int = 256,
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Compute sequence-level & embedding-level novelty against real training promoters.
    Returns (summary_dict, per_seq_max_identity_array).
    """
    if len(gen_seqs) == 0 or len(train_seqs) == 0:
        empty = np.full(len(gen_seqs), np.nan, dtype=np.float32)
        return {
            "max_train_identity_mean": float("nan"),
            "novelty_1_minus_max_id": float("nan"),
            "novel_rate_lt90": float("nan"),
            "novel_rate_lt80": float("nan"),
            "kmer4_nn_cosine_dist": float("nan"),
        }, empty

    gen_mat = _seqs_to_byte_matrix(gen_seqs)
    train_mat = _seqs_to_byte_matrix(train_seqs)

    max_ids = np.zeros(len(gen_seqs), dtype=np.float32)
    if gen_mat is not None and train_mat is not None and gen_mat.shape[1] == train_mat.shape[1]:
        # Vectorized chunked Hamming identity: 1000 x 9500 in < 0.2s!
        L = float(gen_mat.shape[1])
        for start in range(0, len(gen_seqs), chunk_size):
            end = min(start + chunk_size, len(gen_seqs))
            g_chunk = gen_mat[start:end]  # (C, L)
            matches = (g_chunk[:, None, :] == train_mat[None, :, :]).sum(axis=-1) / L
            max_ids[start:end] = matches.max(axis=1)
    else:
        # Fallback for variable lengths (subsample training set if huge to remain fast)
        ref_pool = train_seqs if len(train_seqs) <= 2000 else train_seqs[:2000]
        for i, gs in enumerate(gen_seqs):
            max_ids[i] = max(_seq_identity_varlen(gs, ts) for ts in ref_pool)

    # 4-mer normalized embedding nearest-neighbor cosine distance
    gen_emb = compute_kmer4_embeddings(gen_seqs)
    train_emb = compute_kmer4_embeddings(train_seqs)
    nn_dists = np.zeros(len(gen_seqs), dtype=np.float32)
    for start in range(0, len(gen_seqs), chunk_size):
        end = min(start + chunk_size, len(gen_seqs))
        sims = gen_emb[start:end] @ train_emb.T  # (C, N_train)
        nn_dists[start:end] = 1.0 - sims.max(axis=1)

    metrics = {
        "max_train_identity_mean": float(np.mean(max_ids)),
        "novelty_1_minus_max_id": float(1.0 - np.mean(max_ids)),
        "novel_rate_lt90": float(np.mean(max_ids < 0.90)),
        "novel_rate_lt80": float(np.mean(max_ids < 0.80)),
        "kmer4_nn_cosine_dist": float(np.mean(nn_dists)),
    }
    return metrics, max_ids


def compute_diversity_metrics(
    gen_seqs: List[str],
    max_pairs_n: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Compute intra-set diversity metrics to diagnose Mode Collapse:
      - unique_seq_ratio: fraction of distinct sequences
      - mean_pairwise_identity (MPI): average similarity across sequence pairs
      - diversity_1_minus_mpi: 1 - MPI (higher = more diverse)
      - kmer3_shannon_entropy: Shannon entropy of 3-mer distribution (max = 6.0 bits)
    """
    n = len(gen_seqs)
    if n == 0:
        return {
            "unique_seq_ratio": float("nan"),
            "mean_pairwise_identity": float("nan"),
            "diversity_1_minus_mpi": float("nan"),
            "kmer3_shannon_entropy": float("nan"),
        }

    unique_ratio = len(set(gen_seqs)) / float(n)

    # Pairwise identity (subsample to max_pairs_n if n is large)
    rng = np.random.default_rng(seed)
    sub_seqs = gen_seqs if n <= max_pairs_n else [gen_seqs[i] for i in rng.choice(n, size=max_pairs_n, replace=False)]
    m = len(sub_seqs)

    if m < 2:
        mpi = 1.0
    else:
        sub_mat = _seqs_to_byte_matrix(sub_seqs)
        if sub_mat is not None:
            L = float(sub_mat.shape[1])
            sim_mat = (sub_mat[:, None, :] == sub_mat[None, :, :]).sum(axis=-1) / L
            triu = sim_mat[np.triu_indices(m, k=1)]
            mpi = float(np.mean(triu))
        else:
            vals = [_seq_identity_varlen(sub_seqs[i], sub_seqs[j]) for i in range(m) for j in range(i + 1, m)]
            mpi = float(np.mean(vals))

    # 3-mer Shannon entropy across generated corpus
    kmer_counts = Counter()
    for s in gen_seqs:
        su = s.strip().upper()
        for j in range(max(0, len(su) - 2)):
            tri = su[j : j + 3]
            if len(tri) == 3 and set(tri).issubset({"A", "C", "G", "T"}):
                kmer_counts[tri] += 1
    total_k = sum(kmer_counts.values())
    if total_k > 0:
        probs = np.array(list(kmer_counts.values()), dtype=np.float64) / total_k
        entropy = float(-np.sum(probs * np.log2(probs)))
    else:
        entropy = 0.0

    return {
        "unique_seq_ratio": float(unique_ratio),
        "mean_pairwise_identity": float(mpi),
        "diversity_1_minus_mpi": float(1.0 - mpi),
        "kmer3_shannon_entropy": float(entropy),
    }


def compute_5d_group_metrics(
    per_seq_df: pd.DataFrame,
    train_seqs: List[str],
    ref_physchem: Optional[np.ndarray],
    gen_physchem: np.ndarray,
    target_strength: float,
    target_level: str = "high",
    validity_threshold: float = 0.5,
    target_tolerance: float = 0.05,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute the full 5D metric suite for a single (strategy, backbone, seed, round) run."""
    seqs = per_seq_df["sequence"].tolist()
    n = len(seqs)

    # 1. Validity
    val_probs = per_seq_df["validity_prob"].to_numpy(dtype=np.float64)
    has_val = not np.all(np.isnan(val_probs))
    validity_pass_rate = float(np.nanmean(val_probs >= validity_threshold)) if has_val else float("nan")
    validity_mean_prob = float(np.nanmean(val_probs)) if has_val else float("nan")
    has_ppl = "glm_perplexity" in per_seq_df.columns and not per_seq_df["glm_perplexity"].isna().all()
    glm_ppl_mean = float(np.nanmean(per_seq_df["glm_perplexity"])) if has_ppl else float("nan")

    # 2. Effectiveness (Proxy Oracle A + Independent Evaluator B)
    proxy_s = per_seq_df["proxy_strength"].to_numpy(dtype=np.float64)
    indep_s = per_seq_df["indep_strength"].to_numpy(dtype=np.float64)
    indep_std = per_seq_df["indep_strength_std"].to_numpy(dtype=np.float64)

    has_proxy = not np.all(np.isnan(proxy_s))
    has_indep = not np.all(np.isnan(indep_s))

    lvl_norm = str(target_level).strip().lower()

    def _hit_rate(arr: np.ndarray) -> float:
        if lvl_norm in ("high", "strong"):
            return float(np.nanmean(arr >= target_strength))
        if lvl_norm in ("low", "weak"):
            return float(np.nanmean(arr <= target_strength))
        return float(np.nanmean(np.abs(arr - target_strength) <= target_tolerance))

    if has_proxy and has_indep and np.std(proxy_s) > 1e-8 and np.std(indep_s) > 1e-8:
        proxy_indep_rho = float(spearmanr(proxy_s, indep_s)[0])
    else:
        proxy_indep_rho = float("nan")

    proxy_indep_gap = (
        float(np.nanmean(proxy_s) - np.nanmean(indep_s)) if (has_proxy and has_indep) else float("nan")
    )

    # Physicochemical distribution alignment vs real training promoters
    if ref_physchem is not None and len(gen_physchem) > 0:
        phys_dist = compare_physchem_distributions(gen_physchem, ref_physchem)
    else:
        phys_dist = {"physchem_mean_std_w1": float("nan"), "physchem_mean_ks": float("nan")}

    # 3. Novelty
    novelty_m, max_ids = compute_novelty_metrics(seqs, train_seqs)

    # 4. Diversity
    diversity_m = compute_diversity_metrics(seqs)

    # 5. Efficiency
    gen_time = float(np.nanmean(per_seq_df["gen_time_sec"])) if not per_seq_df["gen_time_sec"].isna().all() else float("nan")
    peak_vram = float(np.nanmax(per_seq_df["peak_vram_gb"])) if not per_seq_df["peak_vram_gb"].isna().all() else float("nan")

    metrics = {
        "n_generated": n,
        "valid_alphabet_rate": float(per_seq_df["is_valid_alphabet"].mean()),
        # Dim 1: Validity
        "validity_pass_rate": validity_pass_rate,
        "validity_mean_prob": validity_mean_prob,
        "glm_perplexity_mean": glm_ppl_mean,
        "canonical_motif_rate": float(per_seq_df["has_canonical_motif"].mean()),
        "joint_motif_mean": float(per_seq_df["joint_motif_score"].mean()),
        "homopolymer_defect_rate": float(per_seq_df["has_homopolymer_defect"].mean()),
        # Dim 2: Effectiveness (Proxy + Independent)
        "target_strength_ref": float(target_strength),
        "proxy_strength_mean": float(np.nanmean(proxy_s)) if has_proxy else float("nan"),
        "proxy_target_mae": float(np.nanmean(np.abs(proxy_s - target_strength))) if has_proxy else float("nan"),
        "proxy_target_hit_rate": _hit_rate(proxy_s) if has_proxy else float("nan"),
        "indep_strength_mean": float(np.nanmean(indep_s)) if has_indep else float("nan"),
        "indep_target_mae": float(np.nanmean(np.abs(indep_s - target_strength))) if has_indep else float("nan"),
        "indep_target_hit_rate": _hit_rate(indep_s) if has_indep else float("nan"),
        "indep_uncertainty_mean": float(np.nanmean(indep_std)) if has_indep else float("nan"),
        "reward_hacking_gap": proxy_indep_gap,
        "proxy_indep_spearman": proxy_indep_rho,
        "physchem_mean_std_w1": phys_dist["physchem_mean_std_w1"],
        "physchem_mean_ks": phys_dist["physchem_mean_ks"],
        # Dim 3: Novelty
        **novelty_m,
        # Dim 4: Diversity
        **diversity_m,
        # Dim 5: Efficiency
        "mean_gen_time_sec": gen_time,
        "peak_vram_gb": peak_vram,
    }
    return metrics, max_ids


def summarize_multi_seed(run_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed metrics into paper-ready mean, std, and 95% CI per (strategy, backbone, round)."""
    group_cols = ["strategy", "backbone", "round", "target_level"]
    metric_cols = [
        c for c in run_df.columns
        if c not in group_cols + ["seed"] and pd.api.types.is_numeric_dtype(run_df[c])
    ]

    summary_rows = []
    for keys, grp in run_df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        n_seeds = len(grp)
        row["n_seeds"] = n_seeds
        for col in metric_cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            if len(vals) == 0:
                row[f"{col}_mean"] = float("nan")
                row[f"{col}_std"] = float("nan")
                row[f"{col}_fmt"] = "N/A"
            else:
                m = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                row[f"{col}_mean"] = m
                row[f"{col}_std"] = sd
                row[f"{col}_fmt"] = f"{m:.4f} ± {sd:.4f}"
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def compute_paired_significance(
    run_df: pd.DataFrame,
    baseline_strategy: str,
    key_metrics: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Run paired t-test and Wilcoxon signed-rank test across matched seeds comparing every
    (strategy, round) against baseline_strategy (course statistical rigor requirement: >=3 seeds).
    """
    if key_metrics is None:
        key_metrics = [
            "validity_pass_rate",
            "indep_strength_mean",
            "indep_target_hit_rate",
            "proxy_strength_mean",
            "novelty_1_minus_max_id",
            "diversity_1_minus_mpi",
            "canonical_motif_rate",
        ]

    base_df = run_df[run_df["strategy"] == baseline_strategy]
    if base_df.empty:
        return pd.DataFrame()
    # If baseline has multiple rounds, pick round 0 or max round consistently
    if base_df["round"].nunique() > 1:
        base_df = base_df[base_df["round"] == base_df["round"].min()]

    results = []
    for (strat, rnd), grp in run_df.groupby(["strategy", "round"]):
        if strat == baseline_strategy:
            continue
        merged = pd.merge(grp, base_df, on="seed", suffixes=("_cand", "_base"))
        n_pairs = len(merged)
        if n_pairs < 2:
            continue

        for m in key_metrics:
            c_col, b_col = f"{m}_cand", f"{m}_base"
            if c_col not in merged.columns or b_col not in merged.columns:
                continue
            valid = merged[[c_col, b_col]].dropna()
            if len(valid) < 2:
                continue
            a = valid[c_col].to_numpy(dtype=np.float64)
            b = valid[b_col].to_numpy(dtype=np.float64)
            diff = a - b
            mean_diff = float(np.mean(diff))
            sd_diff = float(np.std(diff, ddof=1))

            # 95% confidence interval of paired difference & Cohen's d effect size
            se = sd_diff / np.sqrt(len(diff))
            t_crit = float(student_t.ppf(0.975, df=len(diff) - 1)) if len(diff) > 1 else 0.0
            ci_low = mean_diff - t_crit * se
            ci_high = mean_diff + t_crit * se
            cohens_d = float(mean_diff / (sd_diff + 1e-12)) if sd_diff > 1e-12 else (0.0 if np.isclose(mean_diff, 0.0) else float(np.sign(mean_diff) * 99.0))

            if np.allclose(diff, 0.0):
                p_ttest, p_wilcox = 1.0, 1.0
            else:
                p_ttest = float(ttest_rel(a, b).pvalue)
                try:
                    p_wilcox = float(wilcoxon(a, b).pvalue)
                except ValueError:
                    p_wilcox = float("nan")

            # Note: Two-sided Wilcoxon requires n >= 5 to ever achieve p < 0.05 (for n=3 min p = 0.25)
            wilcox_note = "ok" if len(diff) >= 5 else f"n={len(diff)}<5 (min two-sided Wilcoxon p={2*(0.5**len(diff)):.3f}; use paired-t & Cohen's d)"

            results.append(
                {
                    "strategy": strat,
                    "round": rnd,
                    "baseline": baseline_strategy,
                    "metric": m,
                    "n_paired_seeds": len(diff),
                    "mean_diff": mean_diff,
                    "cohens_d": cohens_d,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "paired_t_pvalue": p_ttest,
                    "wilcoxon_pvalue": p_wilcox,
                    "wilcoxon_note": wilcox_note,
                    "significant_005": bool(p_ttest < 0.05),
                }
            )
    return pd.DataFrame(results)
