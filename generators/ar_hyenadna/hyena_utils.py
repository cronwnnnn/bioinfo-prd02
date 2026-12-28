# -*- coding: utf-8 -*-
"""
Utilities for HyenaDNA-small-32k causal DNA language model adaptation & generation.

Key HyenaDNA constraints handled explicitly (verified against LongSafari/hyenadna-small-32k-seqlen-hf):
  1. HyenaDNAForCausalLM.forward() does NOT accept `attention_mask` or `past_key_values`.
  2. Its tokenizer appends `[SEP]` (id=1) at the end instead of prepending `[BOS]` (id=2);
     training manually builds `[BOS] + ACGT_ids`.
  3. `lm_head` is padded to vocab_size=16 (pad_vocab_size_multiple=8); valid bases are A/C/G/T (ids 7..10).
     Sampling strictly masks non-ACGT logits; KL regularization is computed strictly on the ACGT subspace.
  4. HyenaOperator has `in_proj`/`out_proj` (no `q_proj`/`k_proj`/`v_proj`), and HyenaMlp has `fc1`/`fc2`.
"""

import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluator.data_utils import (
    STANDARD_GEN_COLUMNS,
    clean_dna_sequence,
    is_valid_dna,
    load_yeast_strength_three_way,
)

VALID_BASES: Tuple[str, ...] = ("A", "C", "G", "T")
HYENA_LORA_TARGETS: List[str] = ["in_proj", "out_proj", "fc1", "fc2"]


def load_hyenadna_and_tokenizer(
    backbone: str,
    device: torch.device,
    tuning_mode: str = "lora",
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
) -> Tuple[nn.Module, object, Dict[str, object]]:
    """
    Load HyenaDNA causal LM and tokenizer, verify special/base token IDs at startup,
    and optionally attach PEFT LoRA adapters targeting Hyena operator & MLP projections.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(backbone, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(backbone, trust_remote_code=True)

    bos_id = tokenizer.bos_token_id
    unk_id = tokenizer.unk_token_id
    acgt_ids = [tokenizer.convert_tokens_to_ids(b) for b in VALID_BASES]
    vocab_out = int(model.get_output_embeddings().out_features)

    assert bos_id is not None and 0 <= bos_id < vocab_out, f"Invalid bos_token_id: {bos_id}"
    assert len(set(acgt_ids)) == 4, f"ACGT token IDs are not distinct: {acgt_ids}"
    for b, tid in zip(VALID_BASES, acgt_ids):
        assert tid is not None and tid != unk_id and 0 <= tid < vocab_out, (
            f"Invalid token id for base '{b}': {tid} (unk={unk_id}, vocab_out={vocab_out})"
        )

    total_params = sum(p.numel() for p in model.parameters())
    if tuning_mode == "none":
        for p in model.parameters():
            p.requires_grad = False
    elif tuning_mode == "lora":
        from peft import LoraConfig, get_peft_model

        module_names = [n for n, _ in model.named_modules()]
        matched = [t for t in HYENA_LORA_TARGETS if any(n.endswith(f".{t}") or n == t for n in module_names)]
        if not matched:
            raise RuntimeError(
                f"None of LoRA target modules {HYENA_LORA_TARGETS} found in {backbone}."
            )
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=matched,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
    elif tuning_mode == "full":
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unsupported tuning_mode: {tuning_mode}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.to(device)

    meta = {
        "backbone": backbone,
        "bos_id": int(bos_id),
        "acgt_ids": [int(x) for x in acgt_ids],
        "base_to_id": {b: int(tid) for b, tid in zip(VALID_BASES, acgt_ids)},
        "id_to_base": {int(tid): b for b, tid in zip(VALID_BASES, acgt_ids)},
        "vocab_out": vocab_out,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "tuning_mode": tuning_mode,
    }
    return model, tokenizer, meta


def encode_sequences_with_bos(
    seqs: Sequence[str],
    bos_id: int,
    base_to_id: Dict[str, int],
) -> torch.Tensor:
    """Encode equal-length uppercase DNA strings into LongTensor (N, 1 + L) prefixed by [BOS]."""
    if len(seqs) == 0:
        return torch.empty((0, 0), dtype=torch.long)
    seq_len = len(seqs[0])
    arr = np.empty((len(seqs), seq_len + 1), dtype=np.int64)
    arr[:, 0] = bos_id
    for i, s in enumerate(seqs):
        if len(s) != seq_len:
            raise ValueError(f"Expected uniform sequence length {seq_len}, got {len(s)} at index {i}")
        for j, ch in enumerate(s):
            tid = base_to_id.get(ch)
            if tid is None:
                raise ValueError(f"Non-ACGT base '{ch}' found in sequence at index {i}")
            arr[i, j + 1] = tid
    return torch.from_numpy(arr)


def build_gen_train_subsets(
    cfg: Dict,
    target_level: str = "high",
    subset_mode: str = "tol",
    fewshot_k: int = 0,
    val_size_cap: int = 512,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str], Dict]:
    """
    Build strictly leak-free train/val subsets from `gen_train` (53,795 yeast 50bp promoters).
    Never reads `pred_design` or `pred_judge`.

    Fixed validation split is carved out BEFORE downsampling `fewshot_k` so validation NLL/KL
    stays comparable across different few-shot sizes `k`.
    """
    splits = load_yeast_strength_three_way(cfg, verify_disjoint=True)
    gt = splits["gen_train"]
    all_seqs: List[str] = gt["seqs"]
    all_strengths: np.ndarray = gt["strengths"]
    all_bins: List[str] = gt["bins"]

    lvl = target_level.strip().lower()
    bin_target = cfg["evaluation"]["bin_target"]
    tol = float(cfg["evaluation"]["target_tolerance"])
    if lvl not in bin_target:
        raise ValueError(f"Unknown target_level '{target_level}', expected one of {list(bin_target.keys())}")
    target_val = float(bin_target[lvl])

    if subset_mode == "tol":
        mask = np.abs(all_strengths - target_val) <= tol
    elif subset_mode == "bin":
        mask = np.array([str(b).strip().lower() == lvl for b in all_bins], dtype=bool)
    else:
        raise ValueError(f"Unknown subset_mode '{subset_mode}', choose 'tol' or 'bin'")

    cand_indices = np.nonzero(mask)[0]
    if len(cand_indices) < 32:
        raise RuntimeError(f"Filtered gen_train pool too small ({len(cand_indices)}) for {lvl}/{subset_mode}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(cand_indices)

    val_n = min(val_size_cap, max(64, int(len(perm) * val_ratio)))
    val_idx = perm[:val_n]
    pool_idx = perm[val_n:]

    if fewshot_k and fewshot_k > 0:
        if fewshot_k > len(pool_idx):
            raise ValueError(f"fewshot_k={fewshot_k} exceeds available train pool {len(pool_idx)}")
        train_idx = pool_idx[:fewshot_k]
    else:
        train_idx = pool_idx

    train_seqs = [all_seqs[i] for i in train_idx]
    val_seqs = [all_seqs[i] for i in val_idx]

    info = {
        "target_level": lvl,
        "target_value": target_val,
        "tol": tol,
        "subset_mode": subset_mode,
        "filtered_pool_size": int(len(cand_indices)),
        "train_size": int(len(train_seqs)),
        "val_size": int(len(val_seqs)),
        "fewshot_k": int(fewshot_k),
        "train_strength_mean": float(np.mean(all_strengths[train_idx])),
        "train_strength_std": float(np.std(all_strengths[train_idx])),
        "val_strength_mean": float(np.mean(all_strengths[val_idx])),
        "train_seq_len": len(train_seqs[0]),
    }
    return train_seqs, val_seqs, info


def compute_nll_and_acgt_kl(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    acgt_ids_t: torch.Tensor,
    ref_logits: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Compute:
      - Standard next-token NLL loss over the full vocab (teaches model to suppress special/N tokens).
      - Forward KL divergence KL(pi_theta(. in ACGT) || pi_ref(. in ACGT)) over valid base tokens.
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    nll = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
    )

    kl = None
    if ref_logits is not None:
        shift_ref = ref_logits[:, :-1, :].float()
        cur_acgt = shift_logits.index_select(-1, acgt_ids_t)
        ref_acgt = shift_ref.index_select(-1, acgt_ids_t)
        cur_log_p = F.log_softmax(cur_acgt, dim=-1)
        ref_log_p = F.log_softmax(ref_acgt, dim=-1)
        cur_p = cur_log_p.exp()
        kl = (cur_p * (cur_log_p - ref_log_p)).sum(dim=-1).mean()
    return nll, kl


def _apply_top_k_top_p(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """Apply top-k / nucleus filtering on (B, 4) ACGT logits."""
    out = logits
    if 0 < top_k < out.size(-1):
        kth = torch.topk(out, top_k, dim=-1).values[:, -1:].contiguous()
        out = out.masked_fill(out < kth, -1e9)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(out, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        remove_orig = torch.zeros_like(remove).scatter(1, sorted_idx, remove)
        out = out.masked_fill(remove_orig, -1e9)
    return out


@torch.no_grad()
def generate_dna_sequences(
    model: nn.Module,
    bos_id: int,
    acgt_ids: Sequence[int],
    id_to_base: Dict[int, str],
    seq_len: int = 81,
    n_samples: int = 500,
    batch_size: int = 128,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    max_homopolymer: int = 0,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Tuple[List[str], float, float]:
    """
    Batched autoregressive sampling for HyenaDNA (no KV cache / no attention_mask).
    Strictly emits uppercase A/C/G/T sequences of exact length `seq_len`.

    Returns: (sequences, total_gen_time_sec, peak_vram_gb)
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    acgt_ids_t = torch.tensor(list(acgt_ids), dtype=torch.long, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    generated_seqs: List[str] = []
    temp = max(float(temperature), 1e-5)

    remaining = n_samples
    while remaining > 0:
        bs = min(batch_size, remaining)
        cur = torch.full((bs, 1), bos_id, dtype=torch.long, device=device)
        for step in range(seq_len):
            logits = model(input_ids=cur).logits[:, -1, :].float()
            acgt_logits = logits.index_select(-1, acgt_ids_t)

            # Optional local homopolymer constraint (prevents runs >= max_homopolymer)
            if max_homopolymer > 1 and step >= max_homopolymer - 1:
                tail = cur[:, -(max_homopolymer - 1) :]  # (bs, r)
                all_same = (tail == tail[:, :1]).all(dim=1)
                if all_same.any():
                    run_tok = tail[:, 0]  # vocab id
                    for b_idx in range(4):
                        hit = all_same & (run_tok == acgt_ids_t[b_idx])
                        if hit.any():
                            acgt_logits[hit, b_idx] = -1e9

            scaled = acgt_logits / temp
            filtered = _apply_top_k_top_p(scaled, top_k=top_k, top_p=top_p)
            probs = F.softmax(filtered, dim=-1)
            next_base_idx = torch.multinomial(probs, num_samples=1, generator=gen)  # (bs, 1)
            next_tok = acgt_ids_t[next_base_idx.squeeze(-1)].unsqueeze(-1)
            cur = torch.cat([cur, next_tok], dim=1)

        tok_np = cur[:, 1:].cpu().numpy()
        for row in tok_np:
            s = "".join(id_to_base[int(t)] for t in row)
            if len(s) != seq_len or not is_valid_dna(s):
                raise RuntimeError(f"Generated invalid sequence: len={len(s)}, seq={s}")
            generated_seqs.append(s)
        remaining -= bs

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    else:
        peak_vram_gb = 0.0
    gen_time_sec = float(time.perf_counter() - t0)
    return generated_seqs, gen_time_sec, peak_vram_gb


def write_standard_csv(
    csv_path: str,
    strategy: str,
    backbone: str,
    seed: int,
    round_idx: int,
    target_level: str,
    seqs: Sequence[str],
    expected_len: int,
    gen_time_sec: float,
    peak_vram_gb: float,
) -> None:
    """Validate sequences and export CSV adhering strictly to Team Interface Contract 1."""
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    rows = []
    for i, raw_s in enumerate(seqs):
        s = clean_dna_sequence(raw_s)
        if len(s) != expected_len or not is_valid_dna(s):
            raise ValueError(f"Sequence validation failed at {i}: len={len(s)} (expected {expected_len})")
        rows.append(
            {
                "strategy": strategy,
                "backbone": backbone,
                "seed": int(seed),
                "round": int(round_idx),
                "target_level": str(target_level),
                "seq_id": f"{strategy}_s{seed}_r{round_idx}_{i:05d}",
                "sequence": s,
                "gen_time_sec": round(float(gen_time_sec), 4),
                "peak_vram_gb": round(float(peak_vram_gb), 4),
            }
        )
    df = pd.DataFrame(rows, columns=STANDARD_GEN_COLUMNS)
    df.to_csv(csv_path, index=False, encoding="utf-8")


def save_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def estimate_epochs_for_fewshot(n_train: int, batch_size: int, base_epochs: int, min_steps: int = 80, max_epochs: int = 40) -> int:
    """Ensure very small few-shot sets (e.g. k=64) get enough optimizer steps to converge."""
    steps_per_ep = max(1, math.ceil(n_train / max(batch_size, 1)))
    needed = math.ceil(min_steps / steps_per_ep)
    return int(max(base_epochs, min(max_epochs, needed)))
