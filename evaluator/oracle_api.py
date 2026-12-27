# -*- coding: utf-8 -*-
"""
Clean inference APIs separating Proxy Oracle (for generation/DPO) from Independent Evaluator (for final audit).

Usage for Members B / C / D (Guided Diffusion, ProtGPT2 filtering, DPO preference construction):
    from evaluator.oracle_api import ProxyOracle
    oracle = ProxyOracle()
    rewards = oracle.compute_reward(seqs, target_level="high")
"""

import json
import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from evaluator.data_utils import load_config
from evaluator.models import (
    FastMotifCNNClassifier,
    GLMStrengthRegressor,
    GLMValidityClassifier,
    HeterogeneousConvBiGRUPhysRegressor,
    encode_onehot_batch,
    load_glm_encoder_and_tokenizer,
)
from evaluator.motif_bio import analyze_batch_promoter_bio
from evaluator.physicochemical import extract_batch_physchem


class ProxyOracle:
    """
    Training-time Proxy Oracle ONLY (Validity Classifier + Proxy Strength gLM Regressor).
    Intentionally does NOT expose Independent Evaluator B to prevent accidental data/reward leakage.
    """

    def __init__(
        self,
        checkpoints_dir: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 64,
        load_validity: bool = True,
        load_strength: bool = True,
    ):
        self.cfg = load_config()
        self.checkpoints_dir = checkpoints_dir or self.cfg["output_dirs"]["checkpoints_dir"]
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.use_amp = bool(self.cfg["training"]["use_amp_fp16"] and self.device.type == "cuda")

        self.validity_model = None
        self.validity_arch = None
        self.validity_tokenizer = None
        self.validity_target_len = 81

        self.strength_model = None
        self.strength_tokenizer = None
        self.strength_meta: Dict[str, float] = dict(
            self.cfg.get("evaluation", {}).get("default_strength_quantiles", {
                "p20_norm": 0.1542,
                "p50_norm": 0.2179,
                "p80_norm": 0.3209,
                "p90_norm": 0.4003,
            })
        )
        # Load exact frozen split metadata if available
        split_file = os.path.join(
            self.cfg["output_dirs"]["splits_dir"],
            f"ecoli_strength_len{self.cfg['sequence']['target_length']}_seed{self.cfg['split_seed']}.json",
        )
        if os.path.exists(split_file):
            with open(split_file, "r", encoding="utf-8") as f:
                self.strength_meta.update(json.load(f).get("meta", {}))

        if load_validity:
            self._load_validity()
        if load_strength:
            self._load_proxy_strength()

    def _load_validity(self) -> None:
        ckpt_path = os.path.join(self.checkpoints_dir, "validity_oracle", "validity_model.pt")
        if not os.path.exists(ckpt_path):
            print(f"[ProxyOracle] Warning: validity checkpoint not found at {ckpt_path}")
            return
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.validity_arch = ckpt["arch"]
        if self.validity_arch == "cnn_fast":
            self.validity_target_len = int(ckpt.get("target_len", 81))
            model = FastMotifCNNClassifier().to(self.device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.validity_model = model
        else:
            encoder, tokenizer = load_glm_encoder_and_tokenizer(
                model_name=ckpt["base_model"],
                tuning_mode=ckpt["tuning_mode"],
                lora_r=int(ckpt.get("lora_r", 8)),
                lora_alpha=int(ckpt.get("lora_alpha", 16)),
            )
            model = GLMValidityClassifier(encoder, hidden_size=int(ckpt["hidden_size"])).to(self.device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.validity_model = model
            self.validity_tokenizer = tokenizer

    def _load_proxy_strength(self) -> None:
        ckpt_path = os.path.join(self.checkpoints_dir, "proxy_strength_glm", "proxy_strength_model.pt")
        if not os.path.exists(ckpt_path):
            print(f"[ProxyOracle] Warning: proxy strength checkpoint not found at {ckpt_path}")
            return
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        encoder, tokenizer = load_glm_encoder_and_tokenizer(
            model_name=ckpt["base_model"],
            tuning_mode=ckpt["tuning_mode"],
            lora_r=int(ckpt.get("lora_r", 8)),
            lora_alpha=int(ckpt.get("lora_alpha", 16)),
        )
        model = GLMStrengthRegressor(encoder, hidden_size=int(ckpt["hidden_size"])).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.strength_model = model
        self.strength_tokenizer = tokenizer
        self.strength_meta = ckpt.get("strength_meta", {})

    @torch.no_grad()
    def predict_validity(self, seqs: List[str]) -> np.ndarray:
        """Return promoter validity probabilities in [0, 1] for each sequence."""
        if self.validity_model is None or len(seqs) == 0:
            return np.full(len(seqs), np.nan, dtype=np.float32)

        outputs = []
        for i in range(0, len(seqs), self.batch_size):
            batch = seqs[i : i + self.batch_size]
            if self.validity_arch == "cnn_fast":
                x = encode_onehot_batch(batch, target_len=self.validity_target_len).to(self.device)
                logits = self.validity_model(x)
                probs = torch.sigmoid(logits).cpu().numpy()
            else:
                enc = self.validity_tokenizer(
                    batch, padding=True, truncation=True, max_length=128, return_tensors="pt"
                )
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.validity_model(
                        input_ids=enc["input_ids"].to(self.device),
                        attention_mask=enc["attention_mask"].to(self.device),
                    )
                probs = torch.sigmoid(logits).float().cpu().numpy()
            outputs.append(probs)
        return np.concatenate(outputs).astype(np.float32)

    @torch.no_grad()
    def predict_strength(self, seqs: List[str]) -> np.ndarray:
        """Return predicted normalized expression strength (approx [0, 1]) from Proxy Oracle A."""
        if self.strength_model is None or len(seqs) == 0:
            return np.full(len(seqs), np.nan, dtype=np.float32)

        outputs = []
        for i in range(0, len(seqs), self.batch_size):
            batch = seqs[i : i + self.batch_size]
            enc = self.strength_tokenizer(
                batch, padding=True, truncation=True, max_length=128, return_tensors="pt"
            )
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                preds = self.strength_model(
                    input_ids=enc["input_ids"].to(self.device),
                    attention_mask=enc["attention_mask"].to(self.device),
                )
            outputs.append(preds.float().cpu().numpy())
        return np.concatenate(outputs).astype(np.float32)

    def resolve_target_strength(self, target_level: Union[str, float]) -> float:
        """Map target_level ('low'/'medium'/'high' or float) to normalized [0, 1] strength target."""
        if isinstance(target_level, (int, float)):
            return float(target_level)
        lvl = str(target_level).strip().lower()
        try:
            return float(lvl)
        except ValueError:
            pass
        if lvl in ("high", "strong"):
            return float(self.strength_meta.get("p80_norm", 0.3209))
        if lvl in ("medium", "mid", "moderate"):
            return float(self.strength_meta.get("p50_norm", 0.2179))
        if lvl in ("low", "weak"):
            return float(self.strength_meta.get("p20_norm", 0.1542))
        return float(self.strength_meta.get("p80_norm", 0.3209))

    def compute_reward(
        self,
        seqs: List[str],
        target_level: Union[str, float] = "high",
        maximize_if_high: bool = True,
        weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Compute composite scalar reward for Guided Diffusion / DPO preference ranking:
          R(y) = w_val * P_valid(y) + w_str * strength_term(y) + w_motif * joint_motif(y) - w_homo * homo_defect(y)
        """
        w = weights or self.cfg["evaluation"]["reward_weights"]
        val_probs = self.predict_validity(seqs)
        str_preds = self.predict_strength(seqs)
        bio_df = analyze_batch_promoter_bio(
            seqs, homopolymer_thresh=int(self.cfg["sequence"]["homopolymer_threshold"])
        )
        motif_scores = bio_df["joint_motif_score"].to_numpy(dtype=np.float32)
        homo_defects = bio_df["has_homopolymer_defect"].to_numpy(dtype=np.float32)

        target_val = self.resolve_target_strength(target_level)
        if maximize_if_high and str(target_level).strip().lower() in ("high", "strong"):
            strength_term = np.nan_to_num(str_preds, nan=0.0)
        else:
            strength_term = -np.abs(np.nan_to_num(str_preds, nan=target_val) - target_val)

        reward = (
            float(w.get("validity", 1.0)) * np.nan_to_num(val_probs, nan=0.0)
            + float(w.get("strength", 1.5)) * strength_term
            + float(w.get("motif", 0.3)) * motif_scores
            - float(w.get("homopolymer_penalty", 0.5)) * homo_defects
        )
        return {
            "reward": reward.astype(np.float32),
            "validity_prob": val_probs,
            "proxy_strength": str_preds,
            "joint_motif_score": motif_scores,
            "homopolymer_defect": homo_defects,
        }


class IndependentStrengthEvaluator:
    """
    Independent Evaluator B: 3-seed Heterogeneous Conv-BiGRU-PhysChem Ensemble.
    Strictly reserved for final audit in evaluate.py to detect Reward Hacking.
    """

    def __init__(
        self,
        checkpoints_dir: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 128,
    ):
        self.cfg = load_config()
        self.checkpoints_dir = checkpoints_dir or self.cfg["output_dirs"]["checkpoints_dir"]
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size

        self.models: List[HeterogeneousConvBiGRUPhysRegressor] = []
        self.seq_len: int = 50
        self.phys_mean: Optional[np.ndarray] = None
        self.phys_scale: Optional[np.ndarray] = None
        self.ref_physchem: Optional[np.ndarray] = None
        self.strength_meta: Dict[str, float] = {}

        self._load_ensemble()

    def _load_ensemble(self) -> None:
        ens_dir = os.path.join(self.checkpoints_dir, "independent_strength_ensemble")
        meta_path = os.path.join(ens_dir, "independent_meta.json")
        if not os.path.exists(meta_path):
            print(f"[IndependentEvaluator] Warning: independent ensemble not found at {meta_path}")
            return

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.strength_meta = meta.get("strength_meta", {})

        ref_path = meta.get("ref_physchem_path")
        if ref_path and os.path.exists(ref_path):
            self.ref_physchem = np.load(ref_path)

        for member in meta.get("members", []):
            ckpt_file = member["checkpoint"]
            if not os.path.exists(ckpt_file):
                ckpt_file = os.path.join(ens_dir, os.path.basename(ckpt_file))
            if not os.path.exists(ckpt_file):
                continue
            ckpt = torch.load(ckpt_file, map_location=self.device, weights_only=False)
            self.seq_len = int(ckpt.get("seq_len", 50))
            self.phys_mean = np.asarray(ckpt["physchem_mean"], dtype=np.float32)
            self.phys_scale = np.asarray(ckpt["physchem_scale"], dtype=np.float32)
            m = HeterogeneousConvBiGRUPhysRegressor(physchem_dim=8).to(self.device)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            self.models.append(m)

    @property
    def is_ready(self) -> bool:
        return len(self.models) > 0

    @torch.no_grad()
    def predict_strength(self, seqs: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns:
          - mean_pred: ensemble mean predicted strength (N,)
          - std_pred: ensemble epistemic uncertainty std (N,)
          - raw_physchem: 8D raw physicochemical features (N, 8)
        """
        raw_phys, _ = extract_batch_physchem(seqs)
        if not self.is_ready or len(seqs) == 0:
            nans = np.full(len(seqs), np.nan, dtype=np.float32)
            return nans, nans, raw_phys

        norm_phys = (raw_phys - self.phys_mean) / (self.phys_scale + 1e-8)
        all_member_preds = []

        for model in self.models:
            preds = []
            for i in range(0, len(seqs), self.batch_size):
                b_seqs = seqs[i : i + self.batch_size]
                x = encode_onehot_batch(b_seqs, target_len=self.seq_len).to(self.device)
                p = torch.from_numpy(norm_phys[i : i + self.batch_size]).float().to(self.device)
                out = model(x, p)
                preds.append(out.cpu().numpy())
            all_member_preds.append(np.concatenate(preds))

        stacked = np.stack(all_member_preds, axis=0)  # (M, N)
        return (
            np.mean(stacked, axis=0).astype(np.float32),
            np.std(stacked, axis=0).astype(np.float32),
            raw_phys,
        )
