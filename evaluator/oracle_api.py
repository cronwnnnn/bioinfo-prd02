# -*- coding: utf-8 -*-
"""
Clean inference APIs strictly aligned with `G18-PRD-01_数据分类` anti-leakage boundaries:

1. `ProxyOracle` (for Members B / C / D during generation, guidance, rerank, and DPO):
   - Validity: `s2_guidance_validity` (trained strictly on 5-species dev n=1,529, isolated from final judge!)
               OR `validity_oracle` (when auditing legality in evaluate.py)
   - Strength: `proxy_strength_glm` (trained strictly on `pred_design` n=11,528, ZERO overlap with gen_train & pred_judge!)
   - Target bins (yeast raw scale [-0.9, 2.0]): low=-0.9, mid=-0.1, high=0.7, tol=0.3351210546801682

2. `IndependentStrengthEvaluator` (strictly for final audit in evaluate.py):
   - 3-seed Heterogeneous Conv-BiGRU-PhysChem Ensemble trained on `gen_train` (53,795)
   - Supports BOTH 50bp native inference and sliding-50bp aggregation for 81bp designed promoters!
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
    Training/Design-time Proxy Oracle ONLY.
    Never loads IndependentStrengthEvaluator to guarantee zero reward leakage.
    """

    def __init__(
        self,
        checkpoints_dir: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 64,
        load_validity: bool = True,
        load_strength: bool = True,
        use_s2_guidance_validity: bool = False,
    ):
        self.cfg = load_config()
        self.checkpoints_dir = checkpoints_dir or self.cfg["output_dirs"]["checkpoints_dir"]
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.use_amp = bool(self.cfg["training"]["use_amp_fp16"] and self.device.type == "cuda")
        self.use_s2_guidance_validity = use_s2_guidance_validity

        self.validity_model = None
        self.validity_arch = None
        self.validity_tokenizer = None
        self.validity_target_len = int(self.cfg["sequence"]["design_length"])

        self.strength_model = None
        self.strength_tokenizer = None
        self.bin_target: Dict[str, float] = dict(self.cfg["evaluation"]["bin_target"])
        self.tol: float = float(self.cfg["evaluation"]["target_tolerance"])

        if load_validity:
            self._load_validity()
        if load_strength:
            self._load_proxy_strength()

    def _load_validity(self) -> None:
        sub_dir = "s2_guidance_validity" if self.use_s2_guidance_validity else "validity_oracle"
        ckpt_path = os.path.join(self.checkpoints_dir, sub_dir, "validity_model.pt")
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
        if "bin_target" in ckpt:
            self.bin_target = ckpt["bin_target"]
        if "tol" in ckpt:
            self.tol = float(ckpt["tol"])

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
        """Return predicted strength (yeast proxy scale [-0.9, 2.0]) from pred_design Proxy Oracle A."""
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
        """Map target_level ('low'/'mid'/'high' or float) to w2_judge_freeze target value."""
        if isinstance(target_level, (int, float)):
            return float(target_level)
        lvl = str(target_level).strip().lower()
        try:
            return float(lvl)
        except ValueError:
            pass
        if lvl in ("high", "strong"):
            return float(self.bin_target.get("high", 0.7))
        if lvl in ("mid", "medium", "moderate"):
            return float(self.bin_target.get("mid", -0.1))
        if lvl in ("low", "weak"):
            return float(self.bin_target.get("low", -0.9))
        return float(self.bin_target.get("high", 0.7))

    def compute_reward(
        self,
        seqs: List[str],
        target_level: Union[str, float] = "high",
        weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Compute composite scalar reward for Guided Diffusion / DPO preference ranking:
          R(y) = w_val * P_valid(y) - w_str * |pred(y) - target| / tol + w_motif * joint_motif(y) - w_homo * homo_defect(y)
        Note: Uses distance to w2_judge_freeze target (-0.9 / -0.1 / 0.7) normalized by tol (0.3351)
        so all three bins (low/mid/high) share a unified, well-scaled reward objective!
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
        norm_err = np.abs(np.nan_to_num(str_preds, nan=target_val) - target_val) / max(self.tol, 1e-6)
        strength_term = -norm_err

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
    Independent Final Strength Judge B: 3-seed Heterogeneous Conv-BiGRU-PhysChem Ensemble
    trained on `gen_train` (53,795 x 50bp), strictly reserved for final audit in `evaluate.py`.

    Cross-length handling (81bp designed sequences on 50bp-trained judge):
      When input seq length > 50bp, evaluates sliding 50bp windows (stride=10bp + trailing 50bp)
      and averages predictions across windows so every forward pass stays strictly in-distribution (50bp).
    """

    def __init__(
        self,
        checkpoints_dir: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 256,
        sliding_stride: int = 10,
    ):
        self.cfg = load_config()
        self.checkpoints_dir = checkpoints_dir or self.cfg["output_dirs"]["checkpoints_dir"]
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.sliding_stride = sliding_stride

        self.models: List[HeterogeneousConvBiGRUPhysRegressor] = []
        self.seq_len: int = 50
        self.phys_mean: Optional[np.ndarray] = None
        self.phys_scale: Optional[np.ndarray] = None
        self.ref_physchem: Optional[np.ndarray] = None

        self._load_ensemble()

    def _load_ensemble(self) -> None:
        ens_dir = os.path.join(self.checkpoints_dir, "independent_strength_ensemble")
        meta_path = os.path.join(ens_dir, "independent_meta.json")
        if not os.path.exists(meta_path):
            print(f"[IndependentEvaluator] Warning: independent ensemble not found at {meta_path}")
            return

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        ref_path = meta.get("ref_physchem_path")
        if ref_path and not os.path.exists(ref_path):
            ref_path = os.path.join(ens_dir, os.path.basename(ref_path))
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

    def _expand_windows(self, seqs: List[str]) -> Tuple[List[str], List[int]]:
        """Expand sequences > seq_len into 50bp sliding windows; return (window_seqs, parent_indices)."""
        win_seqs: List[str] = []
        parents: List[int] = []
        L = self.seq_len
        for idx, s in enumerate(seqs):
            s = s.strip().upper()
            if len(s) <= L:
                win_seqs.append(s)
                parents.append(idx)
            else:
                starts = list(range(0, len(s) - L + 1, self.sliding_stride))
                if starts[-1] != len(s) - L:
                    starts.append(len(s) - L)
                for st in starts:
                    win_seqs.append(s[st : st + L])
                    parents.append(idx)
        return win_seqs, parents

    @torch.no_grad()
    def predict_strength(self, seqs: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns:
          - mean_pred: ensemble mean predicted strength (N,)
          - std_pred: ensemble epistemic uncertainty std (N,)
          - raw_physchem: 8D raw physicochemical features of full sequences (N, 8)
        """
        raw_phys, _ = extract_batch_physchem(seqs)
        if not self.is_ready or len(seqs) == 0:
            nans = np.full(len(seqs), np.nan, dtype=np.float32)
            return nans, nans, raw_phys

        win_seqs, parents = self._expand_windows(seqs)
        win_phys, _ = extract_batch_physchem(win_seqs)
        norm_win_phys = (win_phys - self.phys_mean) / (self.phys_scale + 1e-8)

        n_seqs = len(seqs)
        parents_arr = np.asarray(parents, dtype=np.int64)
        counts = np.bincount(parents_arr, minlength=n_seqs).astype(np.float64)

        all_member_preds = []
        for model in self.models:
            win_preds = []
            for i in range(0, len(win_seqs), self.batch_size):
                b_seqs = win_seqs[i : i + self.batch_size]
                x = encode_onehot_batch(b_seqs, target_len=self.seq_len).to(self.device)
                p = torch.from_numpy(norm_win_phys[i : i + self.batch_size]).float().to(self.device)
                out = model(x, p)
                win_preds.append(out.cpu().numpy())
            wp = np.concatenate(win_preds)
            # Average across windows belonging to the same parent sequence
            seq_sums = np.bincount(parents_arr, weights=wp, minlength=n_seqs)
            all_member_preds.append(seq_sums / np.maximum(counts, 1.0))

        stacked = np.stack(all_member_preds, axis=0)  # (M, N)
        return (
            np.mean(stacked, axis=0).astype(np.float32),
            np.std(stacked, axis=0).astype(np.float32),
            raw_phys,
        )
