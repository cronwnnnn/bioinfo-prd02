# -*- coding: utf-8 -*-
"""
Unified data loaders aligned 100% with the frozen Group 17 x Group 18 benchmark package:
  `G18-PRD-01_数据分类` (matching `configs/w2_judge_freeze.json`).

Data Roles & Anti-Leakage Architecture:
  1. Recognition (Validity, 80/81bp, de-leaked with NW identity >= 0.9 removed):
     - Train (5 species, n=10,684): 01_训练用/识别数据_5物种_train_dev/<sp>/train.jsonl
     - Dev   (5 species, n=1,529):  01_训练用/识别数据_5物种_train_dev/<sp>/dev.jsonl
                                    (also used exclusively for S2 guidance classifier)
     - Test  (5 species, n=3,094):  02_仅评估用/识别数据_5物种_test/<sp>/test.jsonl
     - OOD Cross-Species (Baumanii, never trained): 02_仅评估用/跨物种留出_Baumanii/{train,dev,test}.jsonl

  2. Strength Supervision (Yeast GSE135464 proxy domain, 50bp, strictly disjoint 3-way split):
     - gen_train   (n=53,795): generator SFT/migration + Final Independent Strength Judge training
                               + Novelty reference pool!
     - pred_design (n=11,528): Proxy Strength Oracle training ONLY (for S3 rerank / DPLM-2 guidance / DPO)
     - pred_judge  (n=11,528): Final Strength Judge held-out evaluation ONLY (never trained!)
     - Target bins (raw yeast scale [-0.9, 2.0]): low=-0.9, mid=-0.1, high=0.7, tol=0.3351210546801682

  3. Negative Control (E. coli 50bp strength, cross-domain sanity check):
     - 03_负对照_Ecoli强度组/{promoter.npy, gene_expression.npy}

  4. Storage Protection:
     - Raw datasets and bulky checkpoints (.pt) stay in F:/code/cell (/mnt/f/code/cell in WSL),
       never bloating WSL virtual disk or Git.
"""

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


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


def _resolve_benchmark_path(rel_or_abs: str, project_root: str, storage_cfg: Dict) -> str:
    """
    Resolve paths inside `G18-PRD-01_数据分类` seamlessly across WSL, Windows, and teammate machines.
    Search order:
      1. Already absolute & existing
      2. Env var PRD02_BENCHMARK_DIR (replacing leading 'G18-PRD-01_数据分类/')
      3. External roots (/mnt/f/code/cell, F:/code/cell)
      4. Project root and parent directory of project root
    """
    if os.path.isabs(rel_or_abs) and os.path.exists(rel_or_abs):
        return rel_or_abs

    norm_rel = rel_or_abs.replace("\\", "/")
    prefix = "G18-PRD-01_数据分类/"
    sub_path = norm_rel[len(prefix):] if norm_rel.startswith(prefix) else (
        "" if norm_rel == "G18-PRD-01_数据分类" else norm_rel
    )

    candidates = []
    env_dir = os.environ.get("PRD02_BENCHMARK_DIR")
    if env_dir:
        candidates.append(os.path.join(env_dir, sub_path) if sub_path else env_dir)

    for ext_root in storage_cfg.get("external_roots", ["/mnt/f/code/cell", "F:/code/cell"]):
        candidates.append(os.path.join(ext_root, norm_rel))

    candidates.append(os.path.join(project_root, norm_rel))
    candidates.append(os.path.join(os.path.dirname(project_root), norm_rel))

    for cand in candidates:
        if os.path.exists(cand):
            return os.path.abspath(cand)
    return os.path.abspath(os.path.join(project_root, norm_rel))


def _resolve_output_dir(rel_or_abs: str, project_root: str, storage_cfg: Dict) -> str:
    """
    Route large artifacts (`checkpoints_dir`, `eval_results_dir`) to F:/code/cell (/mnt/f/code/cell in WSL)
    when present, avoiding WSL virtual disk bloat.
    """
    if os.path.isabs(rel_or_abs):
        return rel_or_abs

    env_out = os.environ.get("PRD02_OUTPUT_DIR")
    if env_out:
        return os.path.abspath(os.path.join(env_out, rel_or_abs))

    if storage_cfg.get("prefer_external_large_storage", True):
        for ext_root in storage_cfg.get("external_roots", ["/mnt/f/code/cell", "F:/code/cell"]):
            if os.path.isdir(ext_root):
                return os.path.abspath(os.path.join(ext_root, rel_or_abs))

    return os.path.abspath(os.path.join(project_root, rel_or_abs))


def load_config(config_path: Optional[str] = None) -> Dict:
    """Load evaluator_config.json and resolve all data/output paths cross-platform."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if config_path is None:
        config_path = os.path.join(project_root, "configs", "evaluator_config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    storage_cfg = cfg.get("storage", {})
    if "data_paths" in cfg:
        cfg["data_paths"] = {
            k: _resolve_benchmark_path(v, project_root, storage_cfg)
            for k, v in cfg["data_paths"].items()
        }
    if "output_dirs" in cfg:
        cfg["output_dirs"] = {
            k: _resolve_output_dir(v, project_root, storage_cfg)
            for k, v in cfg["output_dirs"].items()
        }
    return cfg


def load_jsonl_records(jsonl_path: str) -> List[Dict]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")
    records: List[Dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_recognition_5species_and_ood(
    train_dev_dir: str,
    test_dir: str,
    baumanii_ood_dir: str,
    species_list: Optional[List[str]] = None,
    augment_50bp: bool = False,
    core_start: int = 15,
    seed: int = 42,
) -> Dict[str, Tuple[List[str], np.ndarray, List[str]]]:
    """
    Load Group 17 x Group 18 frozen de-leaked promoter recognition splits (80/81bp):
      - 'train': 5 training species train.jsonl (n=10,684)
      - 'dev':   5 training species dev.jsonl   (n=1,529; also used for isolated S2 guidance classifier)
      - 'test':  5 training species test.jsonl  (n=3,094)
      - 'ood_baumanii_test': Baumanii held-out test.jsonl (n=580)
      - 'ood_baumanii_all':  Baumanii all splits combined (n=2,746, never seen in training)

    Returns dict mapping split_name -> (seqs, labels_int64, species_tags).
    By default preserves native 80/81bp lengths matching w2_judge_freeze (`design_length=81`).
    Set `augment_50bp=True` only if also evaluating 50bp candidate sequences with the same classifier.
    """
    if species_list is None:
        species_list = [
            "Bacillus subtilis",
            "Bradyrhizobium",
            "Diphtheria",
            "Escherichia coli",
            "Staphylococcus",
        ]

    def _collect(file_entries: List[Tuple[str, str]], add_50bp: bool) -> Tuple[List[str], np.ndarray, List[str]]:
        seqs: List[str] = []
        labels: List[int] = []
        sp_tags: List[str] = []
        for sp_name, fp in file_entries:
            for rec in load_jsonl_records(fp):
                seq = clean_dna_sequence(rec["seq"])
                if not is_valid_dna(seq):
                    continue
                lbl = int(rec["label"])
                sp = str(rec.get("species", sp_name))
                seqs.append(seq)
                labels.append(lbl)
                sp_tags.append(sp)
                if add_50bp and len(seq) > 50:
                    s0 = min(core_start, len(seq) - 50)
                    seqs.append(seq[s0 : s0 + 50])
                    labels.append(lbl)
                    sp_tags.append(sp)
        return seqs, np.asarray(labels, dtype=np.int64), sp_tags

    train_files = [(sp, os.path.join(train_dev_dir, sp, "train.jsonl")) for sp in species_list]
    dev_files = [(sp, os.path.join(train_dev_dir, sp, "dev.jsonl")) for sp in species_list]
    test_files = [(sp, os.path.join(test_dir, sp, "test.jsonl")) for sp in species_list]

    ood_test_files = [("Baumanii", os.path.join(baumanii_ood_dir, "test.jsonl"))]
    ood_all_files = [
        ("Baumanii", os.path.join(baumanii_ood_dir, fn))
        for fn in ("train.jsonl", "dev.jsonl", "test.jsonl")
    ]

    return {
        "train": _collect(train_files, add_50bp=augment_50bp),
        "dev": _collect(dev_files, add_50bp=augment_50bp),
        "test": _collect(test_files, add_50bp=False),
        "ood_baumanii_test": _collect(ood_test_files, add_50bp=False),
        "ood_baumanii_all": _collect(ood_all_files, add_50bp=False),
    }


def load_yeast_strength_jsonl(jsonl_path: str) -> Tuple[List[str], np.ndarray, List[str], Dict[str, float]]:
    """
    Load one of the three mutually-disjoint yeast GSE135464 strength splits (50bp, raw strength in [-0.9, 2.0]):
      - gen_train   (53,795)
      - pred_design (11,528)
      - pred_judge  (11,528)

    Returns: (seqs, strengths_float32, bins_list, stats_dict)
    """
    seqs: List[str] = []
    strengths: List[float] = []
    bins: List[str] = []

    for rec in load_jsonl_records(jsonl_path):
        seq = clean_dna_sequence(rec["seq"])
        if not is_valid_dna(seq):
            continue
        val = float(rec["strength"])
        if np.isnan(val) or np.isinf(val):
            continue
        seqs.append(seq)
        strengths.append(val)
        bins.append(str(rec.get("bin", "")))

    arr = np.asarray(strengths, dtype=np.float32)
    stats = {
        "n": len(seqs),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p20": float(np.percentile(arr, 20)),
        "p50": float(np.percentile(arr, 50)),
        "p80": float(np.percentile(arr, 80)),
    }
    return seqs, arr, bins, stats


def load_yeast_strength_three_way(cfg: Dict, verify_disjoint: bool = True) -> Dict[str, Dict]:
    """
    Load all three frozen yeast strength splits and optionally verify 0 pairwise sequence overlap:
      - 'gen_train'   (53,795): generator training + Final Judge training + Novelty reference
      - 'pred_design' (11,528): Proxy Oracle training ONLY (for guidance / rerank / DPO)
      - 'pred_judge'  (11,528): Final Judge evaluation ONLY (never trained!)
    """
    paths = cfg["data_paths"]
    out = {}
    for key, path_key in (
        ("gen_train", "strength_gen_train_jsonl"),
        ("pred_design", "strength_pred_design_jsonl"),
        ("pred_judge", "strength_pred_judge_jsonl"),
    ):
        seqs, y, bins, stats = load_yeast_strength_jsonl(paths[path_key])
        out[key] = {"seqs": seqs, "strengths": y, "bins": bins, "stats": stats, "path": paths[path_key]}

    if verify_disjoint:
        s_gt = set(out["gen_train"]["seqs"])
        s_pd = set(out["pred_design"]["seqs"])
        s_pj = set(out["pred_judge"]["seqs"])
        ov_gt_pd = len(s_gt & s_pd)
        ov_gt_pj = len(s_gt & s_pj)
        ov_pd_pj = len(s_pd & s_pj)
        if ov_gt_pd > 0 or ov_gt_pj > 0 or ov_pd_pj > 0:
            raise AssertionError(
                f"Strength 3-way split leakage detected! overlaps: "
                f"gen_train&pred_design={ov_gt_pd}, gen_train&pred_judge={ov_gt_pj}, pred_design&pred_judge={ov_pd_pj}"
            )
    return out


def load_ecoli_negative_control(promoter_npy: str, expr_npy: str) -> Tuple[List[str], np.ndarray]:
    """
    Load `03_负对照_Ecoli强度组` (11,884 x 50bp) for cross-domain negative control evaluation.
    Returns (seqs, log10_expr_float32).
    """
    promoters = np.load(promoter_npy, allow_pickle=True)
    expressions = np.load(expr_npy, allow_pickle=True)
    seqs: List[str] = []
    vals: List[float] = []
    for raw_s, raw_v in zip(promoters, expressions):
        s = clean_dna_sequence(raw_s)
        if len(s) != 50 or not is_valid_dna(s):
            continue
        try:
            v = float(raw_v)
        except (TypeError, ValueError):
            continue
        if np.isnan(v) or np.isinf(v) or v <= 0.0:
            continue
        seqs.append(s)
        vals.append(np.log10(v))
    return seqs, np.asarray(vals, dtype=np.float32)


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
