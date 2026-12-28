# -*- coding: utf-8 -*-
"""
Unified training & generation CLI for PRD-02 Member B (Yang Siqi):
  - `native_zero_shot`:  Frozen HyenaDNA-small-32k prior sampling (no training).
  - `native_lora_sft`:   Group baseline — LoRA causal LM SFT (NLL only) on gen_train target subset.
  - `protgpt2_kl_sft`:   ProtGPT2 paradigm migration — few-shot LoRA with KL regularization to
                         frozen pretrained prior pi_ref: L = NLL + beta_kl * KL(pi_theta || pi_ref).
  - `protgpt2_kl_rerank`: Samples K * n_samples candidates from `protgpt2_kl_sft` and reranks strictly
                          with ProxyOracle(use_s2_guidance_validity=True) (isolated from final judges!).

ANTI-LEAKAGE GUARANTEE:
  - Training uses ONLY `gen_train` (53,795 yeast 50bp promoters).
  - Reranking uses ONLY `ProxyOracle(use_s2_guidance_validity=True)`.
  - Never imports or invokes `IndependentStrengthEvaluator`, `pred_judge`, or `validity_oracle`.
"""

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from evaluator.data_utils import load_config, set_global_seed
from generators.ar_hyenadna.hyena_utils import (
    build_gen_train_subsets,
    compute_nll_and_acgt_kl,
    encode_sequences_with_bos,
    estimate_epochs_for_fewshot,
    generate_dna_sequences,
    load_hyenadna_and_tokenizer,
    save_json,
    write_standard_csv,
)


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    acgt_ids_t: torch.Tensor,
    use_ref_kl: bool,
    beta_kl: float,
) -> Dict[str, float]:
    model.eval()
    total_nll = 0.0
    total_kl = 0.0
    total_n = 0
    for (x,) in loader:
        x = x.to(device)
        bs = x.size(0)
        ref_logits = None
        if use_ref_kl:
            with model.disable_adapter():
                ref_logits = model(input_ids=x).logits.detach()
        logits = model(input_ids=x).logits
        nll, kl = compute_nll_and_acgt_kl(logits, x, acgt_ids_t, ref_logits=ref_logits)
        total_nll += float(nll.item()) * bs
        if kl is not None:
            total_kl += float(kl.item()) * bs
        total_n += bs
    avg_nll = total_nll / max(total_n, 1)
    avg_kl = total_kl / max(total_n, 1) if use_ref_kl else 0.0
    return {
        "nll": avg_nll,
        "kl": avg_kl,
        "total": avg_nll + beta_kl * avg_kl,
        "ppl": float(math.exp(min(avg_nll, 20.0))),
    }


def train_lora_model(
    model: torch.nn.Module,
    train_tensor: torch.Tensor,
    val_tensor: torch.Tensor,
    acgt_ids: List[int],
    device: torch.device,
    beta_kl: float = 0.0,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    patience: int = 4,
    seed: int = 42,
) -> Dict:
    """Train LoRA adapter on fixed-length BOS-prefixed sequences with optional forward KL to pi_ref."""
    set_global_seed(seed)
    acgt_ids_t = torch.tensor(acgt_ids, dtype=torch.long, device=device)
    use_ref_kl = beta_kl > 0.0
    has_adapter = hasattr(model, "disable_adapter")
    if use_ref_kl and not has_adapter:
        raise RuntimeError("KL regularization via disable_adapter() requires PEFT LoRA tuning_mode='lora'.")

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=min(batch_size, len(train_tensor)),
        shuffle=True,
        generator=g,
    )
    val_loader = DataLoader(
        TensorDataset(val_tensor),
        batch_size=min(max(batch_size, 128), len(val_tensor)),
        shuffle=False,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.1)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    # Record epoch-0 baseline before any update
    val0 = evaluate_loss(model, val_loader, device, acgt_ids_t, use_ref_kl=has_adapter, beta_kl=beta_kl)
    best_score = val0["total"]
    best_epoch = 0
    best_val = val0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    no_improve = 0
    history = [{"epoch": 0, "train_nll": None, "train_kl": None, **{f"val_{k}": v for k, v in val0.items()}}]

    for ep in range(1, epochs + 1):
        model.train()
        ep_nll = 0.0
        ep_kl = 0.0
        ep_n = 0
        for (x,) in train_loader:
            x = x.to(device)
            bs = x.size(0)
            optimizer.zero_grad(set_to_none=True)

            ref_logits = None
            if use_ref_kl:
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = model(input_ids=x).logits

            logits = model(input_ids=x).logits
            nll, kl = compute_nll_and_acgt_kl(logits, x, acgt_ids_t, ref_logits=ref_logits)
            loss = nll + (beta_kl * kl if kl is not None else 0.0)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {ep}: nll={nll.item()}, kl={kl}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            optimizer.step()
            scheduler.step()

            ep_nll += float(nll.item()) * bs
            if kl is not None:
                ep_kl += float(kl.item()) * bs
            ep_n += bs

        val_m = evaluate_loss(model, val_loader, device, acgt_ids_t, use_ref_kl=has_adapter, beta_kl=beta_kl)
        rec = {
            "epoch": ep,
            "train_nll": ep_nll / max(ep_n, 1),
            "train_kl": ep_kl / max(ep_n, 1) if use_ref_kl else 0.0,
            **{f"val_{k}": v for k, v in val_m.items()},
        }
        history.append(rec)

        if val_m["total"] < best_score - 1e-5:
            best_score = val_m["total"]
            best_epoch = ep
            best_val = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Restore best LoRA weights
    model.load_state_dict(best_state, strict=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    else:
        peak_vram = 0.0
    train_sec = float(time.perf_counter() - t0)

    return {
        "train_time_sec": train_sec,
        "train_peak_vram_gb": peak_vram,
        "epochs_run": len(history) - 1,
        "epochs_max": epochs,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "epoch0_val": val0,
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PRD-02 Member B: HyenaDNA-small-32k + ProtGPT2 KL Migration CLI")
    p.add_argument(
        "--strategy",
        type=str,
        required=True,
        choices=["native_zero_shot", "native_lora_sft", "protgpt2_kl_sft", "protgpt2_kl_rerank"],
    )
    p.add_argument("--strategy_label", type=str, default=None, help="Optional custom strategy name written to CSV.")
    p.add_argument("--backbone", type=str, default="LongSafari/hyenadna-small-32k-seqlen-hf")
    p.add_argument("--target_level", type=str, default="high", choices=["low", "mid", "high"])
    p.add_argument("--subset_mode", type=str, default="tol", choices=["tol", "bin"])
    p.add_argument("--fewshot_k", type=int, default=0, help="0 = full filtered gen_train pool; >0 = few-shot size.")
    p.add_argument("--beta_kl", type=float, default=0.1, help="KL weight for protgpt2_kl_sft / rerank.")
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--auto_fewshot_epochs", action="store_true", help="Scale epochs up for small k (min 80 steps).")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=81)
    p.add_argument("--n_samples", type=int, default=500)
    p.add_argument("--gen_batch_size", type=int, default=128)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--max_homopolymer", type=int, default=0, help="0=disabled; e.g. 6 forbids >=6 identical runs.")
    p.add_argument("--rerank_k", type=int, default=4, help="Oversampling factor K for protgpt2_kl_rerank.")
    p.add_argument("--round_idx", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 99])
    p.add_argument("--output_dir", type=str, required=True, help="Directory to write generated CSV files.")
    p.add_argument("--save_ckpt_dir", type=str, default=None, help="Directory to save LoRA checkpoints & logs.")
    p.add_argument("--load_ckpt_dir", type=str, default=None, help="Optional dir containing seed_<seed> adapters for rerank.")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def run_one_seed(args: argparse.Namespace, cfg: Dict, seed: int, device: torch.device, proxy_oracle=None) -> Dict:
    strat_name = args.strategy_label or args.strategy
    csv_path = os.path.join(
        args.output_dir,
        f"{strat_name}_{args.target_level}_len{args.seq_len}_seed{seed}.csv",
    )
    meta_path = os.path.join(
        args.output_dir,
        "logs",
        f"{strat_name}_{args.target_level}_len{args.seq_len}_seed{seed}.json",
    )
    if args.skip_existing and os.path.exists(csv_path):
        print(f"[SKIP] Exists: {csv_path}")
        return {"skipped": True, "csv_path": csv_path}

    set_global_seed(seed)
    tuning_mode = "none" if args.strategy == "native_zero_shot" else "lora"
    beta_kl = 0.0 if args.strategy in ("native_zero_shot", "native_lora_sft") else float(args.beta_kl)

    model, _, model_meta = load_hyenadna_and_tokenizer(
        backbone=args.backbone,
        device=device,
        tuning_mode=tuning_mode,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    train_info: Optional[Dict] = None
    data_info: Optional[Dict] = None
    ckpt_file: Optional[str] = None
    if args.load_ckpt_dir:
        cand = os.path.join(args.load_ckpt_dir, f"lora_seed{seed}.pt")
        if os.path.exists(cand):
            state = torch.load(cand, map_location=device, weights_only=True)
            model.load_state_dict(state, strict=False)
            ckpt_file = cand
            print(f"[{strat_name} s={seed}] Loaded LoRA adapter: {cand}")

    if args.strategy in ("native_lora_sft", "protgpt2_kl_sft") or (
        args.strategy == "protgpt2_kl_rerank" and ckpt_file is None
    ):
        train_seqs, val_seqs, data_info = build_gen_train_subsets(
            cfg=cfg,
            target_level=args.target_level,
            subset_mode=args.subset_mode,
            fewshot_k=args.fewshot_k,
            seed=seed,
        )
        train_tensor = encode_sequences_with_bos(train_seqs, model_meta["bos_id"], model_meta["base_to_id"])
        val_tensor = encode_sequences_with_bos(val_seqs, model_meta["bos_id"], model_meta["base_to_id"])

        epochs = args.epochs
        if args.auto_fewshot_epochs:
            epochs = estimate_epochs_for_fewshot(len(train_seqs), args.batch_size, args.epochs)

        print(
            f"[{strat_name} s={seed}] Training LoRA ({model_meta['trainable_params']:,}/{model_meta['total_params']:,} params) "
            f"n_train={len(train_seqs)}, n_val={len(val_seqs)}, beta_kl={beta_kl}, epochs={epochs}"
        )
        train_info = train_lora_model(
            model=model,
            train_tensor=train_tensor,
            val_tensor=val_tensor,
            acgt_ids=model_meta["acgt_ids"],
            device=device,
            beta_kl=beta_kl,
            epochs=epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            seed=seed,
        )
        print(
            f"  -> best_ep={train_info['best_epoch']}/{train_info['epochs_run']} "
            f"val_nll={train_info['best_val']['nll']:.4f} val_kl={train_info['best_val']['kl']:.4f} "
            f"time={train_info['train_time_sec']:.2f}s"
        )
        if args.save_ckpt_dir:
            os.makedirs(args.save_ckpt_dir, exist_ok=True)
            ckpt_file = os.path.join(args.save_ckpt_dir, f"lora_seed{seed}.pt")
            lora_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
            torch.save(lora_state, ckpt_file)

    rerank_info: Optional[Dict] = None
    if args.strategy == "protgpt2_kl_rerank":
        n_cand = args.n_samples * max(args.rerank_k, 1)
        cand_seqs, gen_sec, peak_vram = generate_dna_sequences(
            model=model,
            bos_id=model_meta["bos_id"],
            acgt_ids=model_meta["acgt_ids"],
            id_to_base=model_meta["id_to_base"],
            seq_len=args.seq_len,
            n_samples=n_cand,
            batch_size=args.gen_batch_size,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_homopolymer=args.max_homopolymer,
            seed=seed + 10000,
            device=device,
        )
        # STRICT ISOLATION: use ONLY ProxyOracle(use_s2_guidance_validity=True)
        t_score = time.perf_counter()
        if proxy_oracle is None:
            from evaluator.oracle_api import ProxyOracle

            proxy_oracle = ProxyOracle(use_s2_guidance_validity=True, device=str(device))
        res = proxy_oracle.compute_reward(cand_seqs, target_level=args.target_level)
        score_sec = float(time.perf_counter() - t_score)
        if device.type == "cuda":
            peak_vram = max(peak_vram, float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)))

        order = np.argsort(-res["reward"])[: args.n_samples]
        final_seqs = [cand_seqs[i] for i in order]
        gen_time_total = gen_sec + score_sec
        rerank_info = {
            "rerank_k": int(args.rerank_k),
            "n_candidates": int(n_cand),
            "gen_only_sec": gen_sec,
            "proxy_score_sec": score_sec,
            "pool_reward_mean": float(np.mean(res["reward"])),
            "selected_reward_mean": float(np.mean(res["reward"][order])),
            "pool_validity_mean": float(np.mean(res["validity_prob"])),
            "selected_validity_mean": float(np.mean(res["validity_prob"][order])),
            "pool_proxy_strength_mean": float(np.mean(res["proxy_strength"])),
            "selected_proxy_strength_mean": float(np.mean(res["proxy_strength"][order])),
            "pool_motif_mean": float(np.mean(res["joint_motif_score"])),
            "selected_motif_mean": float(np.mean(res["joint_motif_score"][order])),
            "pool_homo_defect_rate": float(np.mean(res["homopolymer_defect"])),
            "selected_homo_defect_rate": float(np.mean(res["homopolymer_defect"][order])),
        }
        print(
            f"[{strat_name} s={seed}] Rerank {n_cand}->{args.n_samples}: "
            f"reward {rerank_info['pool_reward_mean']:.3f}->{rerank_info['selected_reward_mean']:.3f}, "
            f"val_p {rerank_info['pool_validity_mean']:.3f}->{rerank_info['selected_validity_mean']:.3f}, "
            f"str {rerank_info['pool_proxy_strength_mean']:.3f}->{rerank_info['selected_proxy_strength_mean']:.3f}"
        )
    else:
        final_seqs, gen_time_total, peak_vram = generate_dna_sequences(
            model=model,
            bos_id=model_meta["bos_id"],
            acgt_ids=model_meta["acgt_ids"],
            id_to_base=model_meta["id_to_base"],
            seq_len=args.seq_len,
            n_samples=args.n_samples,
            batch_size=args.gen_batch_size,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_homopolymer=args.max_homopolymer,
            seed=seed + 10000,
            device=device,
        )
        print(
            f"[{strat_name} s={seed}] Generated {len(final_seqs)} x {args.seq_len}bp "
            f"in {gen_time_total:.2f}s (peak VRAM {peak_vram:.3f} GB)"
        )

    write_standard_csv(
        csv_path=csv_path,
        strategy=strat_name,
        backbone=args.backbone,
        seed=seed,
        round_idx=args.round_idx,
        target_level=args.target_level,
        seqs=final_seqs,
        expected_len=args.seq_len,
        gen_time_sec=gen_time_total,
        peak_vram_gb=peak_vram,
    )

    payload = {
        "strategy": strat_name,
        "base_strategy": args.strategy,
        "seed": seed,
        "seq_len": args.seq_len,
        "n_samples": args.n_samples,
        "args": vars(args),
        "model_meta": model_meta,
        "data_info": data_info,
        "train_info": train_info,
        "rerank_info": rerank_info,
        "gen_time_sec": gen_time_total,
        "peak_vram_gb": peak_vram,
        "ckpt_file": ckpt_file,
        "csv_path": csv_path,
    }
    save_json(meta_path, payload)
    return payload


def main() -> None:
    args = parse_args()
    cfg = load_config()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[AR-HyenaDNA] Device={device}, strategy={args.strategy}, label={args.strategy_label or args.strategy}")

    proxy_oracle = None
    if args.strategy == "protgpt2_kl_rerank":
        from evaluator.oracle_api import ProxyOracle

        # Preload once across all seeds; strictly isolated S2 guidance validity + proxy strength!
        proxy_oracle = ProxyOracle(use_s2_guidance_validity=True, device=str(device))

    for seed in args.seeds:
        run_one_seed(args, cfg, seed, device, proxy_oracle=proxy_oracle)


if __name__ == "__main__":
    main()
