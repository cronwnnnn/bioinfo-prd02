# -*- coding: utf-8 -*-
"""
Optional gLM Sequence Naturalness / Perplexity Scorer (Course PDF 2 Section 4.5.2).

Computes per-sequence Negative Log-Likelihood (NLL) and Perplexity (PPL) using a frozen
pretrained causal genomic language model (default: LongSafari/hyenadna-small-32k-seqlen-hf).
Lower perplexity indicates sequences that better follow natural prokaryotic genomic grammar.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class CausalGLMPerplexityScorer:
    """Compute per-sequence NLL and Perplexity with a frozen causal gLM."""

    def __init__(
        self,
        model_name: str = "LongSafari/hyenadna-small-32k-seqlen-hf",
        device: Optional[str] = None,
        batch_size: int = 64,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def score_sequences(self, seqs: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (nll_array, perplexity_array) for each sequence."""
        if not seqs:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty

        all_nll = []
        pad_id = self.tokenizer.pad_token_id
        for i in range(0, len(seqs), self.batch_size):
            batch = seqs[i : i + self.batch_size]
            enc = self.tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            input_ids = enc["input_ids"].to(self.device)
            logits = self.model(input_ids=input_ids).logits  # (B, T, V)

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            mask = (shift_labels != pad_id).float()

            token_nll = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
            ).view(shift_labels.shape)

            seq_nll = (token_nll * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            all_nll.append(seq_nll.float().cpu().numpy())

        nll_arr = np.concatenate(all_nll).astype(np.float32)
        ppl_arr = np.exp(np.clip(nll_arr, -20.0, 20.0)).astype(np.float32)
        return nll_arr, ppl_arr
