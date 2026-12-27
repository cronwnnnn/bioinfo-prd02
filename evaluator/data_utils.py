# -*- coding: utf-8 -*-
"""
Data loading, deterministic zero-leakage train/val/test splitting, and team CSV contract utilities.

Key data-audit guarantees:
1. E. coli recognition splits (81bp) are deduplicated across train/dev/test (0 overlap) and
   augmented with empirically aligned 50bp core promoter windows [15:65] matching -35/-10 motif
   positions of the 50bp strength dataset.
2. E. coli strength dataset (11,884 unique 50bp promoters) uses a frozen 80/10/10 stratified split
   saved inside the repository (artifacts/splits/, ~70 KB) for team & Group 17 alignment.
3. Large binary artifacts (model checkpoints, large evaluation dumps) automatically route to
   F:/code/cell (or /mnt/f/code/cell in WSL) when present, avoiding WSL virtual disk bloat.
"""

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


VALID_BASES = set("ACGT")

REQUIRED_GEN_COLUMNS = ["strategy", "sequence"]
STANDARD_GEN_COLUMNS = [
    "strategy",
    "backbone",
    "seed",
    "round",
    "target_level",
    "seq_id",
    "sequence",
    "gen_time_sec",
    "peak_vram_gb",
]


def set_global_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def clean_dna_sequence(seq: str) -> str:
    """Normalize DNA sequence to uppercase string."""
    if isinstance(seq, bytes):
        seq = seq.decode("utf-8")
    return str(seq).strip().upper()


def is_valid_dna(seq: str) -> bool:
    """Check whether sequence is non-empty and contains only A/C/G/T."""
    return len(seq) > 0 and set(seq).issubset(VALID_BASES)


def _resolve_project_data_path(rel_or_abs: str, project_root: str) -> str:
    """
    Resolve data paths seamlessly across Linux/WSL, Windows, and teammate machines.
    Search order:
      1. Already absolute & existing
      2. Env var PRD02_DATA_DIR
      3. <project_root>/<rel_or_abs>
      4. Sibling ../<rel_or_abs> (e.g. F:/code/cell/code -> F:/code/cell/data)
      5. WSL mount /mnt/f/code/cell/<rel_or_abs> or Windows F:/code/cell/<rel_or_abs>
    """
    if os.path.isabs(rel_or_abs) and os.path.exists(rel_or_abs):
        return rel_or_abs

    norm_rel = rel_or_abs.replace("\\", "/")
    sub_after_data = norm_rel[len("data/"):] if norm_rel.startswith("data/") else norm_rel

    candidates = []
    env_data = os.environ.get("PRD02_DATA_DIR")
    if env_data:
        candidates.append(os.path.join(env_data, sub_after_data))
    candidates.append(os.path.join(project_root, norm_rel))
    candidates.append(os.path.join(os.path.dirname(project_root), norm_rel))
    candidates.append(os.path.join("/mnt/f/code/cell", norm_rel))
    candidates.append(os.path.join("F:/code/cell", norm_rel))

    for cand in candidates:
        if os.path.exists(cand):
            return os.path.abspath(cand)
    return os.path.abspath(os.path.join(project_root, norm_rel))


def _resolve_output_dir(key: str, rel_or_abs: str, project_root: str, storage_cfg: Dict) -> str:
    """
    Keep small split JSONs (`splits_dir`, ~70 KB) inside project_root so Git shares them cleanly.
    Route large artifacts (`checkpoints_dir`, `eval_results_dir`) to external storage (e.g. F:/code/cell
    or /mnt/f/code/cell in WSL) when available to avoid filling WSL disk.
    """
    if os.path.isabs(rel_or_abs):
        return rel_or_abs

    # Small split files always stay inside the Git repo
    if key == "splits_dir":
        return os.path.abspath(os.path.join(project_root, rel_or_abs))

    env_out = os.environ.get("PRD02_OUTPUT_DIR")
    if env_out:
        return os.path.abspath(os.path.join(env_out, rel_or_abs))

    if storage_cfg.get("prefer_external_large_storage", True):
        for ext_root in storage_cfg.get("external_roots", ["/mnt/f/code/cell", "F:/code/cell"]):
            if os.path.isdir(ext_root):
                return os.path.abspath(os.path.join(ext_root, rel_or_abs))

    return os.path.abspath(os.path.join(project_root, rel_or_abs))


def load_config(config_path: Optional[str] = None) -> Dict:
    """Load evaluator_config.json and resolve relative data/output paths cross-platform."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if config_path is None:
        config_path = os.path.join(project_root, "configs", "evaluator_config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if "data_paths" in cfg:
        cfg["data_paths"] = {
            k: _resolve_project_data_path(v, project_root)
            for k, v in cfg["data_paths"].items()
        }
    storage_cfg = cfg.get("storage", {})
    if "output_dirs" in cfg:
        cfg["output_dirs"] = {
            k: _resolve_output_dir(k, v, project_root, storage_cfg)
            for k, v in cfg["output_dirs"].items()
        }
    return cfg


def _extract_core_window(seq: str, crop_len: int = 50, preferred_start: int = 15) -> str:
    """
    Extract empirically aligned 50bp core promoter window from ~81bp recognition sequence.
    Empirical motif audit on E. coli data:
      - 81bp positive promoters: -35 box median @ pos 35, -10 box median @ pos 47 ([-60, +20])
      - 50bp strength promoters: -35 box median @ pos 20, -10 box median @ pos 37
    Hence [15:65] aligns both boxes almost to the exact nucleotide!
    """
    n = len(seq)
    if n <= crop_len:
        return seq
    start = min(preferred_start, n - crop_len)
    return seq[start : start + crop_len]


def load_ecoli_validity_splits(
    ecoli_reg_dir: str,
    crop_len: Optional[int] = None,
    augment_crop_len: Optional[int] = 50,
    core_start: int = 15,
    seed: int = 42,
) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """
    Load Escherichia coli promoter recognition dataset (train/dev/test.csv) with strict leakage removal:
    - Removes any train sequences that overlap dev or test (eliminates the 1 official cross-split overlap)
    - Deduplicates exact duplicates within train/dev
    - Applies empirically aligned 50bp core promoter window augmentation [15:65] (+ jitter in train)
    """
    rng = random.Random(seed)
    raw_dfs = {}
    for split_name in ("train", "dev", "test"):
        csv_path = os.path.join(ecoli_reg_dir, f"{split_name}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing recognition split file: {csv_path}")
        df = pd.read_csv(csv_path)
        df["seq_clean"] = df["seq"].map(clean_dna_sequence)
        df = df[df["seq_clean"].map(is_valid_dna)].copy()
        raw_dfs[split_name] = df

    # Strict anti-leakage deduplication: keep test intact, remove test overlaps from dev, remove dev/test from train
    test_set = set(raw_dfs["test"]["seq_clean"])
    raw_dfs["dev"] = raw_dfs["dev"][~raw_dfs["dev"]["seq_clean"].isin(test_set)].drop_duplicates(subset=["seq_clean"])
    heldout_set = test_set | set(raw_dfs["dev"]["seq_clean"])
    raw_dfs["train"] = raw_dfs["train"][~raw_dfs["train"]["seq_clean"].isin(heldout_set)].drop_duplicates(subset=["seq_clean"])

    splits: Dict[str, Tuple[List[str], np.ndarray]] = {}
    for split_name in ("train", "dev", "test"):
        df = raw_dfs[split_name]
        seqs: List[str] = []
        labels: List[int] = []

        for seq, raw_lbl in zip(df["seq_clean"], df["label"]):
            lbl = int(raw_lbl)
            if crop_len is not None and len(seq) > crop_len:
                if split_name == "train":
                    max_s = len(seq) - crop_len
                    lo = max(0, min(core_start - 5, max_s))
                    hi = max(lo, min(core_start + 5, max_s))
                    start = rng.randint(lo, hi)
                    seqs.append(seq[start : start + crop_len])
                else:
                    seqs.append(_extract_core_window(seq, crop_len=crop_len, preferred_start=core_start))
                labels.append(lbl)
            else:
                seqs.append(seq)
                labels.append(lbl)
                if augment_crop_len is not None and len(seq) > augment_crop_len:
                    core_50 = _extract_core_window(seq, crop_len=augment_crop_len, preferred_start=core_start)
                    seqs.append(core_50)
                    labels.append(lbl)
                    if split_name == "train":
                        # Add one jittered 50bp window around the core region for positional robustness
                        max_s = len(seq) - augment_crop_len
                        lo = max(0, min(core_start - 8, max_s))
                        hi = max(lo, min(core_start + 8, max_s))
                        j_start = rng.randint(lo, hi)
                        jitter_50 = seq[j_start : j_start + augment_crop_len]
                        if jitter_50 != core_50:
                            seqs.append(jitter_50)
                            labels.append(lbl)

        splits[split_name] = (seqs, np.asarray(labels, dtype=np.int64))

    return splits


def load_ecoli_strength_data(
    promoter_npy: str,
    expr_npy: str,
    seq_length: int = 50,
) -> Tuple[List[str], np.ndarray, Dict[str, float]]:
    """
    Load E. coli 50bp promoter strength dataset matching strenth/src/dnabert/predict_dnabert.py:
    - Filters to valid unique ACGT sequences of exact seq_length (11,884 unique sequences verified).
    - Applies log10 transform and min-max scales labels to [0, 1].
    """
    promoters = np.load(promoter_npy, allow_pickle=True)
    expressions = np.load(expr_npy, allow_pickle=True)

    seqs: List[str] = []
    raw_scores: List[float] = []
    seen = set()

    for raw_seq, raw_val in zip(promoters, expressions):
        seq = clean_dna_sequence(raw_seq)
        if len(seq) != seq_length or not is_valid_dna(seq) or seq in seen:
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if np.isnan(val) or np.isinf(val) or val <= 0.0:
            continue
        seen.add(seq)
        seqs.append(seq)
        raw_scores.append(val)

    if not seqs:
        raise ValueError(f"No valid {seq_length}bp strength records loaded from {promoter_npy}")

    log_scores = np.log10(np.asarray(raw_scores, dtype=np.float64))
    s_min = float(np.min(log_scores))
    s_max = float(np.max(log_scores))
    norm_labels = (log_scores - s_min) / (s_max - s_min + 1e-12)

    meta = {
        "n_total": len(seqs),
        "seq_length": seq_length,
        "normalization": "log10_minmax_global_matching_course_ref",
        "raw_expr_min": float(np.min(raw_scores)),
        "raw_expr_median": float(np.median(raw_scores)),
        "raw_expr_p80": float(np.percentile(raw_scores, 80)),
        "raw_expr_max": float(np.max(raw_scores)),
        "log10_min": s_min,
        "log10_max": s_max,
        "p10_norm": float(np.percentile(norm_labels, 10)),
        "p20_norm": float(np.percentile(norm_labels, 20)),
        "p40_norm": float(np.percentile(norm_labels, 40)),
        "p50_norm": float(np.percentile(norm_labels, 50)),
        "p60_norm": float(np.percentile(norm_labels, 60)),
        "p80_norm": float(np.percentile(norm_labels, 80)),
        "p90_norm": float(np.percentile(norm_labels, 90)),
        "p95_norm": float(np.percentile(norm_labels, 95)),
        "mean_norm": float(np.mean(norm_labels)),
        "std_norm": float(np.std(norm_labels)),
    }
    return seqs, norm_labels.astype(np.float32), meta


def get_or_create_strength_split(
    promoter_npy: str,
    expr_npy: str,
    splits_dir: str,
    seq_length: int = 50,
    seed: int = 42,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> Dict:
    """
    Create or load a FROZEN 80/10/10 train/val/test split for E. coli strength data.
    Guarantees zero data leakage across Proxy Oracle, Independent Evaluator, and PRD-01/PRD-02.
    """
    os.makedirs(splits_dir, exist_ok=True)
    split_file = os.path.join(splits_dir, f"ecoli_strength_len{seq_length}_seed{seed}.json")

    seqs, labels, meta = load_ecoli_strength_data(promoter_npy, expr_npy, seq_length=seq_length)

    if os.path.exists(split_file):
        with open(split_file, "r", encoding="utf-8") as f:
            split_obj = json.load(f)
        if split_obj.get("meta", {}).get("n_total") == len(seqs):
            return {
                "seqs": seqs,
                "labels": labels,
                "meta": split_obj["meta"],
                "train_idx": np.asarray(split_obj["train_idx"], dtype=np.int64),
                "val_idx": np.asarray(split_obj["val_idx"], dtype=np.int64),
                "test_idx": np.asarray(split_obj["test_idx"], dtype=np.int64),
                "split_file": split_file,
            }

    indices = np.arange(len(seqs))
    bins = pd.qcut(labels, q=10, labels=False, duplicates="drop")
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
        stratify=bins,
    )
    rel_test = test_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=rel_test,
        random_state=seed,
        stratify=bins[temp_idx],
    )

    # Also record train-only log10 min/max for transparency on scaling audit
    train_norm_vals = labels[train_idx]
    meta["train_size"] = int(len(train_idx))
    meta["val_size"] = int(len(val_idx))
    meta["test_size"] = int(len(test_idx))
    meta["train_p20_norm"] = float(np.percentile(train_norm_vals, 20))
    meta["train_p50_norm"] = float(np.percentile(train_norm_vals, 50))
    meta["train_p80_norm"] = float(np.percentile(train_norm_vals, 80))

    payload = {
        "seed": seed,
        "meta": meta,
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
    }
    with open(split_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return {
        "seqs": seqs,
        "labels": labels,
        "meta": meta,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "split_file": split_file,
    }


def load_generated_csv(csv_path: str) -> pd.DataFrame:
    """Load a candidate sequence CSV adhering to Team Interface Contract 1."""
    df = pd.read_csv(csv_path)
    if "sequence" not in df.columns and "seq" in df.columns:
        df = df.rename(columns={"seq": "sequence"})
    if "strategy" not in df.columns:
        df["strategy"] = os.path.splitext(os.path.basename(csv_path))[0]

    for col in REQUIRED_GEN_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Input CSV {csv_path} missing required column: '{col}'")

    defaults = {
        "backbone": "unknown",
        "seed": 42,
        "round": 0,
        "target_level": "high",
        "gen_time_sec": np.nan,
        "peak_vram_gb": np.nan,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
    if "seq_id" not in df.columns:
        df["seq_id"] = [f"gen_{i:05d}" for i in range(len(df))]

    df["sequence"] = df["sequence"].map(clean_dna_sequence)
    df["is_valid_alphabet"] = df["sequence"].map(is_valid_dna)
    return df
