# -*- coding: utf-8 -*-
"""
Data loading, deterministic zero-leakage train/val/test splitting, and team CSV contract utilities.
"""

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


VALID_BASES = set("ACGT")

# Team Interface Contract 1: standardized columns for all generated promoter CSVs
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


def _resolve_project_data_path(rel_or_abs: str, project_root: str) -> str:
    """
    Resolve data paths seamlessly across Linux/WSL, Windows, and teammate machines.
    Search order:
      1. Already absolute & existing
      2. Env var PRD02_DATA_DIR (replacing leading 'data/')
      3. <project_root>/<rel_or_abs>
      4. Sibling ../data/<subpath> (e.g. F:/code/cell/code -> F:/code/cell/data)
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
    if "output_dirs" in cfg:
        cfg["output_dirs"] = {
            k: (v if os.path.isabs(v) else os.path.abspath(os.path.join(project_root, v)))
            for k, v in cfg["output_dirs"].items()
        }
    return cfg


def clean_dna_sequence(seq: str) -> str:
    """Normalize DNA sequence to uppercase string."""
    if isinstance(seq, bytes):
        seq = seq.decode("utf-8")
    return str(seq).strip().upper()


def is_valid_dna(seq: str) -> bool:
    """Check whether sequence is non-empty and contains only A/C/G/T."""
    return len(seq) > 0 and set(seq).issubset(VALID_BASES)


def load_ecoli_validity_splits(
    ecoli_reg_dir: str,
    crop_len: Optional[int] = None,
    augment_crop_len: Optional[int] = 50,
    seed: int = 42,
) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """
    Load Escherichia coli promoter recognition dataset (train/dev/test.csv).

    Why augment_crop_len=50 matters:
    - Recognition dataset sequences are ~81bp, while E. coli strength/design sequences are 50bp.
    - Adding deterministic 50bp sub-windows to training/dev prevents length-shift bias when
      evaluating 50bp designed promoters.
    """
    rng = random.Random(seed)
    splits: Dict[str, Tuple[List[str], np.ndarray]] = {}

    for split_name in ("train", "dev", "test"):
        csv_path = os.path.join(ecoli_reg_dir, f"{split_name}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing recognition split file: {csv_path}")

        df = pd.read_csv(csv_path)
        seqs: List[str] = []
        labels: List[int] = []

        for raw_seq, raw_lbl in zip(df["seq"], df["label"]):
            seq = clean_dna_sequence(raw_seq)
            if not is_valid_dna(seq):
                continue
            lbl = int(raw_lbl)

            if crop_len is not None and len(seq) > crop_len:
                # Center-crop for deterministic evaluation; random crop for training
                if split_name == "train":
                    start = rng.randint(0, len(seq) - crop_len)
                else:
                    start = (len(seq) - crop_len) // 2
                seqs.append(seq[start : start + crop_len])
                labels.append(lbl)
            else:
                seqs.append(seq)
                labels.append(lbl)
                # Dual-length training augmentation (keeps full ~81bp + adds 50bp core window)
                if augment_crop_len is not None and len(seq) > augment_crop_len:
                    if split_name == "train":
                        # Downstream-biased window (captures -35/-10 core promoter region)
                        start = len(seq) - augment_crop_len
                        seqs.append(seq[start:])
                        labels.append(lbl)
                        # Also add a random window for positional robustness
                        r_start = rng.randint(0, len(seq) - augment_crop_len)
                        if r_start != start:
                            seqs.append(seq[r_start : r_start + augment_crop_len])
                            labels.append(lbl)
                    else:
                        # Include 50bp downstream core window in dev/test too
                        seqs.append(seq[-augment_crop_len:])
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
    - Filters to valid ACGT sequences of exact seq_length.
    - Applies log10 transform (if all positive) and min-max scales labels to [0, 1].
    """
    promoters = np.load(promoter_npy, allow_pickle=True)
    expressions = np.load(expr_npy, allow_pickle=True)

    seqs: List[str] = []
    raw_scores: List[float] = []

    for raw_seq, raw_val in zip(promoters, expressions):
        seq = clean_dna_sequence(raw_seq)
        if len(seq) != seq_length or not is_valid_dna(seq):
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if np.isnan(val) or np.isinf(val) or val <= 0.0:
            continue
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
        "log10_min": s_min,
        "log10_max": s_max,
        "p20_norm": float(np.percentile(norm_labels, 20)),
        "p50_norm": float(np.percentile(norm_labels, 50)),
        "p80_norm": float(np.percentile(norm_labels, 80)),
        "p90_norm": float(np.percentile(norm_labels, 90)),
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

    # Stratified split by 10 expression quantiles so train/val/test have identical strength distributions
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
    """
    Load a candidate sequence CSV adhering to Team Interface Contract 1.
    Fills optional metadata columns with clean defaults if omitted.
    """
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
