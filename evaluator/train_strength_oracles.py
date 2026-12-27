# -*- coding: utf-8 -*-
"""
Train and freeze BOTH Strength Oracles on the exact same frozen 80/10/10 E. coli split:

1. Proxy Oracle A (`proxy`):
   - Pretrained gLM (DNABERT-2-117M + LoRA) + MLP Regressor
   - Trained with MSE + 0.3 * Pearson Correlation Loss (consistent with course strenth/src/dnabert)
   - Used during Guided Diffusion / DPO preference construction

2. Independent Evaluator B (`independent`):
   - 3-seed Ensemble of HeterogeneousConvBiGRUPhysRegressor (Multi-scale Motif CNN + BiGRU + 8D Physicochemical)
   - 100% architecturally orthogonal to gLM/DNABERT-2
   - Strictly held out from generation/DPO training to catch Reward Hacking!

Usage:
  python evaluator/train_strength_oracles.py --which both
  python evaluator/train_strength_oracles.py --which independent   # fast offline run
"""

import argparse
import copy
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.data_utils import get_or_create_strength_split, load_config, set_global_seed
from evaluator.models import (
    GLMStrengthRegressor,
    HeterogeneousConvBiGRUPhysRegressor,
    encode_onehot_batch,
    load_glm_encoder_and_tokenizer,
    pearson_correlation_loss,
)
from evaluator.physicochemical import extract_batch_physchem


class SeqRegDataset(Dataset):
    def __init__(self, seqs: List[str], labels: np.ndarray, physchem: np.ndarray = None):
        self.seqs = seqs
        self.labels = labels.astype(np.float32)
        self.physchem = physchem.astype(np.float32) if physchem is not None else None

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        if self.physchem is None:
            return self.seqs[idx], self.labels[idx]
        return self.seqs[idx], self.physchem[idx], self.labels[idx]


def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    p_r = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-8 else 0.0
    s_rho = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-8 else 0.0
    return {
        "pearson_r": p_r,
        "spearman_rho": s_rho,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def eval_glm_regressor(model, loader, tokenizer, device, use_amp: bool) -> Tuple[Dict[str, float], np.ndarray]:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for seqs, y in loader:
            enc = tokenizer(list(seqs), padding=True, truncation=True, max_length=128, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
            preds.append(out.float().cpu().numpy())
            targets.append(y.numpy())
    preds_arr = np.concatenate(preds)
    targets_arr = np.concatenate(targets)
    return compute_reg_metrics(targets_arr, preds_arr), preds_arr


def eval_indep_regressor(model, loader, device, seq_len: int = 50) -> Tuple[Dict[str, float], np.ndarray]:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for seqs, phys, y in loader:
            x = encode_onehot_batch(list(seqs), target_len=seq_len).to(device)
            p = phys.to(device)
            out = model(x, p)
            preds.append(out.cpu().numpy())
            targets.append(y.numpy())
    preds_arr = np.concatenate(preds)
    targets_arr = np.concatenate(targets)
    return compute_reg_metrics(targets_arr, preds_arr), preds_arr


def train_proxy_glm(split_data: Dict, cfg: Dict, args, device, use_amp: bool) -> Dict:
    out_dir = os.path.join(args.output_dir, "proxy_strength_glm")
    os.makedirs(out_dir, exist_ok=True)
    set_global_seed(args.seed)

    seqs = split_data["seqs"]
    labels = split_data["labels"]
    train_seqs = [seqs[i] for i in split_data["train_idx"]]
    val_seqs = [seqs[i] for i in split_data["val_idx"]]
    test_seqs = [seqs[i] for i in split_data["test_idx"]]

    train_loader = DataLoader(SeqRegDataset(train_seqs, labels[split_data["train_idx"]]), batch_size=args.glm_batch_size, shuffle=True)
    val_loader = DataLoader(SeqRegDataset(val_seqs, labels[split_data["val_idx"]]), batch_size=args.glm_batch_size, shuffle=False)
    test_loader = DataLoader(SeqRegDataset(test_seqs, labels[split_data["test_idx"]]), batch_size=args.glm_batch_size, shuffle=False)

    print(f"\n[Proxy Strength Oracle A] Loading {args.base_model} (mode={args.tuning_mode})...")
    encoder, tokenizer = load_glm_encoder_and_tokenizer(
        model_name=args.base_model,
        tuning_mode=args.tuning_mode,
        lora_r=cfg["models"]["strength_lora_r"],
        lora_alpha=cfg["models"]["strength_lora_alpha"],
    )
    model = GLMStrengthRegressor(encoder).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable):,} / {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(trainable, lr=args.glm_lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.glm_epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    mse_fn = nn.MSELoss()
    corr_w = cfg["training"]["corr_loss_weight"]

    best_score = -1e9
    best_state = None
    no_improve = 0
    t0 = time.time()

    for epoch in range(1, args.glm_epochs + 1):
        model.train()
        optimizer.zero_grad()
        losses = []
        for step, (b_seqs, b_y) in enumerate(train_loader, start=1):
            enc = tokenizer(list(b_seqs), padding=True, truncation=True, max_length=128, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            y = b_y.to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = (mse_fn(pred, y) + corr_w * pearson_correlation_loss(pred, y)) / args.grad_accum

            scaler.scale(loss).backward()
            losses.append(float(loss.item() * args.grad_accum))

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        scheduler.step()
        val_m, _ = eval_glm_regressor(model, val_loader, tokenizer, device, use_amp)
        score = 0.5 * (val_m["pearson_r"] + val_m["spearman_rho"])
        print(
            f"[Proxy] Ep {epoch:02d}/{args.glm_epochs} | loss={np.mean(losses):.4f} | "
            f"val_r={val_m['pearson_r']:.4f} | val_rho={val_m['spearman_rho']:.4f} | val_rmse={val_m['rmse']:.4f}"
        )
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[Proxy] Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    val_metrics, _ = eval_glm_regressor(model, val_loader, tokenizer, device, use_amp)
    test_metrics, _ = eval_glm_regressor(model, test_loader, tokenizer, device, use_amp)

    ckpt_path = os.path.join(out_dir, "proxy_strength_model.pt")
    torch.save(
        {
            "arch": "glm",
            "base_model": args.base_model,
            "tuning_mode": args.tuning_mode,
            "lora_r": cfg["models"]["strength_lora_r"],
            "lora_alpha": cfg["models"]["strength_lora_alpha"],
            "hidden_size": int(encoder.config.hidden_size),
            "strength_meta": split_data["meta"],
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    report = {
        "base_model": args.base_model,
        "tuning_mode": args.tuning_mode,
        "train_seconds": round(time.time() - t0, 2),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "checkpoint_path": ckpt_path,
    }
    with open(os.path.join(out_dir, "proxy_meta.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[Proxy Oracle A] Frozen! Test metrics: {test_metrics}")
    return report


def train_independent_ensemble(split_data: Dict, cfg: Dict, args, device) -> Dict:
    out_dir = os.path.join(args.output_dir, "independent_strength_ensemble")
    os.makedirs(out_dir, exist_ok=True)

    seqs = split_data["seqs"]
    labels = split_data["labels"]
    seq_len = split_data["meta"]["seq_length"]

    print("\n[Independent Evaluator B] Computing 8D physicochemical features for E. coli dataset...")
    all_phys, _ = extract_batch_physchem(seqs)

    train_idx = split_data["train_idx"]
    val_idx = split_data["val_idx"]
    test_idx = split_data["test_idx"]

    # Fit StandardScaler STRICTLY on train_idx to guarantee zero data leakage
    scaler = StandardScaler()
    train_phys = scaler.fit_transform(all_phys[train_idx])
    val_phys = scaler.transform(all_phys[val_idx])
    test_phys = scaler.transform(all_phys[test_idx])

    train_seqs = [seqs[i] for i in train_idx]
    val_seqs = [seqs[i] for i in val_idx]
    test_seqs = [seqs[i] for i in test_idx]

    val_loader = DataLoader(SeqRegDataset(val_seqs, labels[val_idx], val_phys), batch_size=args.indep_batch_size, shuffle=False)
    test_loader = DataLoader(SeqRegDataset(test_seqs, labels[test_idx], test_phys), batch_size=args.indep_batch_size, shuffle=False)

    ensemble_seeds = cfg["models"]["independent_ensemble_seeds"]
    mse_fn = nn.MSELoss()
    corr_w = cfg["training"]["corr_loss_weight"]

    val_preds_list = []
    test_preds_list = []
    member_reports = []
    t0 = time.time()

    for m_seed in ensemble_seeds:
        set_global_seed(m_seed)
        train_loader = DataLoader(
            SeqRegDataset(train_seqs, labels[train_idx], train_phys),
            batch_size=args.indep_batch_size,
            shuffle=True,
        )
        model = HeterogeneousConvBiGRUPhysRegressor(physchem_dim=8).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.indep_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.indep_epochs, 1))

        best_score = -1e9
        best_state = None
        no_improve = 0

        print(f"\n--- Training Independent Member (seed={m_seed}) ---")
        for epoch in range(1, args.indep_epochs + 1):
            model.train()
            losses = []
            for b_seqs, b_phys, b_y in train_loader:
                x = encode_onehot_batch(list(b_seqs), target_len=seq_len).to(device)
                p = b_phys.to(device)
                y = b_y.to(device)

                optimizer.zero_grad()
                pred = model(x, p)
                loss = mse_fn(pred, y) + corr_w * pearson_correlation_loss(pred, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.item()))

            scheduler.step()
            val_m, _ = eval_indep_regressor(model, val_loader, device, seq_len=seq_len)
            score = 0.5 * (val_m["pearson_r"] + val_m["spearman_rho"])
            if epoch == 1 or epoch % 5 == 0:
                print(
                    f"[Indep s={m_seed}] Ep {epoch:02d}/{args.indep_epochs} | loss={np.mean(losses):.4f} | "
                    f"val_r={val_m['pearson_r']:.4f} | val_rho={val_m['spearman_rho']:.4f} | val_rmse={val_m['rmse']:.4f}"
                )
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"[Indep s={m_seed}] Early stopping at epoch {epoch}.")
                    break

        model.load_state_dict(best_state)
        vm, vp = eval_indep_regressor(model, val_loader, device, seq_len=seq_len)
        tm, tp = eval_indep_regressor(model, test_loader, device, seq_len=seq_len)
        val_preds_list.append(vp)
        test_preds_list.append(tp)

        ckpt_file = os.path.join(out_dir, f"indep_member_seed{m_seed}.pt")
        torch.save(
            {
                "arch": "conv_bigru_physchem",
                "seed": m_seed,
                "seq_len": seq_len,
                "physchem_mean": scaler.mean_.tolist(),
                "physchem_scale": scaler.scale_.tolist(),
                "strength_meta": split_data["meta"],
                "state_dict": model.state_dict(),
            },
            ckpt_file,
        )
        member_reports.append({"seed": m_seed, "val_metrics": vm, "test_metrics": tm, "checkpoint": ckpt_file})

    ens_val_metrics = compute_reg_metrics(labels[val_idx], np.mean(val_preds_list, axis=0))
    ens_test_metrics = compute_reg_metrics(labels[test_idx], np.mean(test_preds_list, axis=0))

    # Save reference physicochemical distribution of real training promoters for Wasserstein/KS checks
    ref_phys_path = os.path.join(out_dir, "real_train_physchem.npy")
    np.save(ref_phys_path, all_phys[train_idx])

    report = {
        "arch": "HeterogeneousConvBiGRUPhysRegressor_Ensemble",
        "ensemble_seeds": ensemble_seeds,
        "train_seconds": round(time.time() - t0, 2),
        "ensemble_val_metrics": ens_val_metrics,
        "ensemble_test_metrics": ens_test_metrics,
        "members": member_reports,
        "ref_physchem_path": ref_phys_path,
        "strength_meta": split_data["meta"],
    }
    with open(os.path.join(out_dir, "independent_meta.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[Independent Evaluator B] 3-Seed Ensemble Frozen! Test metrics: {ens_test_metrics}")
    return report


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Train and freeze Dual Strength Oracles (Proxy A + Independent B).")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--which", type=str, default="both", choices=["both", "proxy", "independent"])
    parser.add_argument("--promoter_npy", type=str, default=cfg["data_paths"]["strength_promoter_npy"])
    parser.add_argument("--expr_npy", type=str, default=cfg["data_paths"]["strength_expr_npy"])
    parser.add_argument("--splits_dir", type=str, default=cfg["output_dirs"]["splits_dir"])
    parser.add_argument("--output_dir", type=str, default=cfg["output_dirs"]["checkpoints_dir"])
    parser.add_argument("--base_model", type=str, default=cfg["models"]["dnabert_model_name"])
    parser.add_argument("--tuning_mode", type=str, default="lora", choices=["lora", "linear_probe", "full"])
    parser.add_argument("--glm_epochs", type=int, default=cfg["training"]["strength_dnabert_epochs"])
    parser.add_argument("--glm_batch_size", type=int, default=cfg["training"]["batch_size_dnabert"])
    parser.add_argument("--grad_accum", type=int, default=cfg["training"]["grad_accum_steps"])
    parser.add_argument("--glm_lr", type=float, default=cfg["training"]["strength_dnabert_lr"])
    parser.add_argument("--indep_epochs", type=int, default=cfg["training"]["strength_independent_epochs"])
    parser.add_argument("--indep_batch_size", type=int, default=cfg["training"]["batch_size_independent"])
    parser.add_argument("--indep_lr", type=float, default=cfg["training"]["strength_independent_lr"])
    parser.add_argument("--patience", type=int, default=cfg["training"]["early_stop_patience"])
    parser.add_argument("--seed", type=int, default=cfg["split_seed"])
    args = parser.parse_args()

    if args.config is not None:
        cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["use_amp_fp16"] and device.type == "cuda")
    print(f"[Strength Oracles] Device={device}, AMP={use_amp}, Which={args.which}")

    split_data = get_or_create_strength_split(
        promoter_npy=args.promoter_npy,
        expr_npy=args.expr_npy,
        splits_dir=args.splits_dir,
        seq_length=cfg["sequence"]["target_length"],
        seed=args.seed,
    )
    print(
        f"Frozen split loaded ({split_data['split_file']}): "
        f"train={len(split_data['train_idx'])}, val={len(split_data['val_idx'])}, test={len(split_data['test_idx'])}"
    )
    print(f"Strength target quantiles (normalized [0,1]): p20={split_data['meta']['p20_norm']:.3f}, "
          f"p50={split_data['meta']['p50_norm']:.3f}, p80={split_data['meta']['p80_norm']:.3f}")

    summary = {"split_file": split_data["split_file"], "strength_meta": split_data["meta"]}
    if args.which in ("both", "proxy"):
        summary["proxy_oracle"] = train_proxy_glm(split_data, cfg, args, device, use_amp)
    if args.which in ("both", "independent"):
        summary["independent_evaluator"] = train_independent_ensemble(split_data, cfg, args, device)

    report_path = os.path.join(args.output_dir, "strength_oracles_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nAll requested strength oracles saved. Report: {report_path}")


if __name__ == "__main__":
    main()
