# -*- coding: utf-8 -*-
"""
Dual-Oracle model architectures for PRD-02 Promoter Design Evaluation:

1. Proxy Oracles (gLM-based, e.g. DNABERT-2-117M + LoRA):
   - GLMValidityClassifier: binary promoter vs. non-promoter classifier
   - GLMStrengthRegressor: continuous promoter expression strength regressor

2. Independent Evaluator (architecturally heterogeneous, never used during generation/DPO):
   - HeterogeneousConvBiGRUPhysRegressor: Multi-scale Motif CNN + BiGRU + Attention Pooling
     fused with 8D DNA physicochemical features. Trained as a multi-seed ensemble.

3. Fast Offline Debug/Fallback Backbone:
   - FastMotifCNNClassifier: lightweight multi-scale CNN classifier for quick CPU/offline
     pipeline verification before downloading HuggingFace gLMs.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


BASE_VOCAB = {"A": 0, "C": 1, "G": 2, "T": 3}


def encode_onehot_batch(seqs: List[str], target_len: Optional[int] = None) -> torch.Tensor:
    """
    Encode DNA sequences to one-hot tensor of shape (B, 4, L).
    If sequences vary in length and target_len is None, pads/crops to max length in batch.
    """
    if target_len is None:
        target_len = max((len(s) for s in seqs), default=50)

    arr = np.zeros((len(seqs), 4, target_len), dtype=np.float32)
    for i, seq in enumerate(seqs):
        s = seq.strip().upper()
        # Keep downstream core if longer than target_len (preserves -35/-10 region)
        if len(s) > target_len:
            s = s[-target_len:]
        offset = target_len - len(s)
        for j, ch in enumerate(s):
            idx = BASE_VOCAB.get(ch, -1)
            if idx >= 0:
                arr[i, idx, offset + j] = 1.0
    return torch.from_numpy(arr)


def pearson_correlation_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable negative Pearson correlation loss (matches course strenth/src convention)."""
    pred_c = pred - pred.mean()
    tgt_c = target - target.mean()
    num = (pred_c * tgt_c).sum()
    denom = torch.sqrt((pred_c ** 2).sum() + 1e-8) * torch.sqrt((tgt_c ** 2).sum() + 1e-8)
    return -(num / (denom + 1e-8))


def load_glm_encoder_and_tokenizer(
    model_name: str = "zhihan1996/DNABERT-2-117M",
    tuning_mode: str = "lora",
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
):
    """
    Load a HuggingFace genomic language model (DNABERT-2 / Nucleotide Transformer v2 / etc.)
    with safe Windows compatibility and optional PEFT LoRA adaptation (4GB VRAM friendly).
    """
    from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)

    # Some gLMs (e.g., Nucleotide Transformer v2) register AutoModelForMaskedLM in auto_map
    # rather than AutoModel; fall back cleanly and unwrap `.base_model` (`.esm` / `.bert`).
    try:
        encoder = AutoModel.from_pretrained(model_name, config=config, trust_remote_code=True)
    except ValueError as val_exc:
        if "Unrecognized configuration class" in str(val_exc):
            mlm_model = AutoModelForMaskedLM.from_pretrained(model_name, config=config, trust_remote_code=True)
            encoder = getattr(mlm_model, "base_model", getattr(mlm_model, "esm", mlm_model))
        else:
            raise
    except Exception as exc:
        err_msg = str(exc).lower()
        if "triton" in err_msg:
            raise RuntimeError(
                f"Failed to load {model_name} because its remote code imports 'triton' (Linux-only).\n"
                "Fix options on Windows:\n"
                "  1) Use standard HF gLM without triton, e.g. --base_model InstaDeepAI/nucleotide-transformer-v2-50m-multi-species\n"
                "     or --base_model zhihan1996/DNA_bert_6\n"
                "  2) Or patch flash_attn_triton.py in your HuggingFace cache to set flash_attn_qkvpacked_func = None.\n"
                f"Original error: {exc}"
            ) from exc
        raise

    if tuning_mode == "linear_probe":
        for p in encoder.parameters():
            p.requires_grad = False
    elif tuning_mode == "lora":
        try:
            from peft import LoraConfig, get_peft_model

            # Auto-detect common projection layer names across DNABERT-2 (Wqkv) and BERT/NT (query/value)
            module_names = [name for name, _ in encoder.named_modules()]
            if any("Wqkv" in n for n in module_names):
                target_modules = ["Wqkv"]
            elif any("q_proj" in n for n in module_names):
                target_modules = ["q_proj", "v_proj"]
            else:
                target_modules = ["query", "value"]

            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
            )
            encoder = get_peft_model(encoder, lora_cfg)
        except ImportError as exc:
            raise ImportError(
                "tuning_mode='lora' requires 'peft'. Install via `pip install peft` "
                "or pass --tuning_mode linear_probe / full."
            ) from exc
    elif tuning_mode == "full":
        for p in encoder.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unknown tuning_mode: {tuning_mode}. Choose from lora, linear_probe, full.")

    return encoder, tokenizer


def _masked_mean_pool(encoder_outputs, attention_mask: torch.Tensor) -> torch.Tensor:
    """Safely extract hidden states from both tuple outputs (DNABERT-2) and ModelOutput objects."""
    if isinstance(encoder_outputs, (tuple, list)):
        hidden = encoder_outputs[0]
    else:
        hidden = encoder_outputs.last_hidden_state

    mask = attention_mask.unsqueeze(-1).type_as(hidden)
    summed = (hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


class GLMValidityClassifier(nn.Module):
    """Pretrained gLM + masked mean pooling + MLP head for promoter validity classification."""

    def __init__(self, encoder: nn.Module, hidden_size: Optional[int] = None, dropout: float = 0.2):
        super().__init__()
        self.encoder = encoder
        if hidden_size is None:
            hidden_size = int(encoder.config.hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = _masked_mean_pool(outputs, attention_mask)
        return self.head(pooled).squeeze(-1)


class GLMStrengthRegressor(nn.Module):
    """Pretrained gLM + masked mean pooling + MLP regression head (Proxy Oracle A)."""

    def __init__(self, encoder: nn.Module, hidden_size: Optional[int] = None, dropout: float = 0.2):
        super().__init__()
        self.encoder = encoder
        if hidden_size is None:
            hidden_size = int(encoder.config.hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = _masked_mean_pool(outputs, attention_mask)
        return self.head(pooled).squeeze(-1)


class FastMotifCNNClassifier(nn.Module):
    """
    Lightweight multi-scale 1D-CNN promoter classifier.
    Useful for fast offline pipeline verification or as a secondary independent validity check.
    """

    def __init__(self, channels: int = 64, dropout: float = 0.25):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(4, channels, kernel_size=k, padding=k // 2),
                    nn.BatchNorm1d(channels),
                    nn.GELU(),
                )
                for k in (3, 6, 9, 12)
            ]
        )
        in_dim = channels * 4
        self.res_conv = nn.Sequential(
            nn.Conv1d(in_dim, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, onehot_x: torch.Tensor) -> torch.Tensor:
        # onehot_x: (B, 4, L)
        feats = [conv(onehot_x)[:, :, : onehot_x.size(2)] for conv in self.convs]
        h = torch.cat(feats, dim=1)
        h = self.res_conv(h)
        pooled = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.head(pooled).squeeze(-1)


class HeterogeneousConvBiGRUPhysRegressor(nn.Module):
    """
    Independent Evaluator B (strictly orthogonal to gLM/DNABERT-2):
    - Input 1: One-hot DNA sequence -> Multi-scale Motif CNN (k=3,6,9,12) -> 2-layer BiGRU -> Attention Pool
    - Input 2: Standardized 8D DNA physicochemical features -> MLP branch
    - Output: Gated fusion regression prediction of normalized expression strength in [0, 1].
    """

    def __init__(
        self,
        physchem_dim: int = 8,
        cnn_channels: int = 48,
        gru_hidden: int = 96,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.motif_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(4, cnn_channels, kernel_size=k, padding=k // 2),
                    nn.BatchNorm1d(cnn_channels),
                    nn.GELU(),
                )
                for k in (3, 6, 9, 12)
            ]
        )
        conv_out = cnn_channels * 4
        self.conv_proj = nn.Sequential(
            nn.Conv1d(conv_out, gru_hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(gru_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.bigru = nn.GRU(
            input_size=gru_hidden,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attn_score = nn.Linear(gru_hidden * 2, 1)

        self.phys_net = nn.Sequential(
            nn.Linear(physchem_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 64),
            nn.GELU(),
        )

        # Gated fusion of sequence representation (2*gru_hidden*2) and physicochemical branch (64)
        seq_repr_dim = gru_hidden * 4  # concat(attn_pool, max_pool)
        self.gate = nn.Sequential(
            nn.Linear(seq_repr_dim + 64, 64),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(seq_repr_dim + 64),
            nn.Linear(seq_repr_dim + 64, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, onehot_x: torch.Tensor, physchem_x: torch.Tensor) -> torch.Tensor:
        seq_len = onehot_x.size(2)
        motif_maps = [conv(onehot_x)[:, :, :seq_len] for conv in self.motif_convs]
        h = torch.cat(motif_maps, dim=1)
        h = self.conv_proj(h).transpose(1, 2)  # (B, L, gru_hidden)

        gru_out, _ = self.bigru(h)  # (B, L, 2*gru_hidden)
        attn_w = F.softmax(self.attn_score(gru_out), dim=1)  # (B, L, 1)
        attn_pool = (gru_out * attn_w).sum(dim=1)
        max_pool = gru_out.max(dim=1).values
        seq_repr = torch.cat([attn_pool, max_pool], dim=-1)

        phys_repr = self.phys_net(physchem_x)
        gate_w = self.gate(torch.cat([seq_repr, phys_repr], dim=-1))
        fused = torch.cat([seq_repr, phys_repr * gate_w], dim=-1)
        return self.head(fused).squeeze(-1)
