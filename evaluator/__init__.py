"""
PRD-02 Unified Promoter Design Evaluation Suite.

Modules:
- data_utils: Dataset loading, deterministic zero-leakage splits, CSV contract I/O.
- physicochemical: 8D DNA physicochemical features & distribution distance metrics.
- motif_bio: Bacterial sigma-70 (-35/-10 box) PWM scanning, spacer & homopolymer checks.
- models: Dual-Oracle architectures (DNABERT-2 Proxy + Heterogeneous Independent Ensemble).
- metrics: 5D standardized evaluation metrics (Validity, Effectiveness, Novelty, Diversity, Efficiency).
- oracle_api: Clean ProxyOracle API for downstream generation (Guided Diffusion / DPO / Sampling).
"""
