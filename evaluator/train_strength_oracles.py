# -*- coding: utf-8 -*-
"""
Train and freeze BOTH Strength Oracles strictly aligned with `G18-PRD-01_数据分类`
(Yeast GSE135464 proxy domain, 3-way zero-overlap split):

1. Proxy Strength Oracle A (`--which proxy`):
   - Trained STRICTLY on `pred_design` (n=11,528; 90/10 internal train/val split)
   - ZERO sequence overlap with `gen_train` (53,795) and `pred_judge` (11,528)!
   - Used ONLY during generation / S3 rerank / DPLM-2 guidance / DPO preference scoring!
   - Backbone: pretrained gLM (`DNABERT-2-117M` / `NT-v2-50m` + LoRA) or `fast_conv` for offline test.

2. Independent Final Strength Judge B (`--which independent`):
   - Trained STRICTLY on `gen_train` (n=53,795; 90/10 stratified internal train/val split)
   - Architecture: 3-seed Ensemble of HeterogeneousConvBiGRUPhysRegressor (completely orthogonal to gLM!)
   - Evaluated STRICTLY on held-out `pred_judge` (n=11,528) with 1,000x Bootstrap 95% CI for PCC/Spearman
   - Also audits cross-domain negative control on `03_负对照_Ecoli强度组` (11,884 E. coli promoters)
     to document the domain gap transparently!

Storage note:
  All checkpoints automatically save to `F:/code/cell/artifacts/checkpoints/` (`/mnt/f/code/cell/...` in WSL).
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.data_utils import (
    load_config,
    load_ecoli_negative_control,
    load_yeast_strength_three_way,
    set_global_seed,
)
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


def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray, with_bootstrap: bool = False, seed: int = 42) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    p_r = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-8 and np.std(y_true) > 1e-8 else 0.0
    s_rho = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-8 and np.std(y_true) > 1e-8 else 0.0
    out = {
        "n": int(len(y_true)),
        "pearson_r": p_r,
        "spearman_rho": s_rho,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }
    if with_bootstrap and len(y_true) >= 100:
        rng = np.random.default_rng(seed)
        n = len(y_true)
        boot_pcc = []
        for _ in range(1000):
            idx = rng.integers(0, n, size=n)
            yt, yp = y_true[idx], y_pred[idx]
            if np.std(yp) > 1e-8 and np.std(yt) > 1e-8:
                boot_pcc.append(float(np.corrcoef(yt, yp)[0, 1]))
        if boot_pcc:
            out["pearson_ci95_low"] = float(np.percentile(boot_pcc, 2.5))
            out["pearson_ci95_high"] = float(np.percentile(boot_pcc, 97.5))
    return out


def eval_glm_regressor(model, loader, tokenizer, device, use_amp: bool, with_bootstrap: bool = False) -> Tuple[Dict[str, float], np.ndarray]:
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
    return compute_reg_metrics(targets_arr, preds_arr, with_bootstrap=with_bootstrap), preds_arr


def eval_indep_regressor(model, loader, device, seq_len: int = 50, with_bootstrap: bool = False) -> Tuple[Dict[str, float], np.ndarray]:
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
    return compute_reg_metrics(targets_arr, preds_arr, with_bootstrap=with_bootstrap), preds_arr


def train_proxy_on_pred_design(three_way: Dict, cfg: Dict, args, device, use_amp: bool) -> Dict:
    """Train Proxy Strength Oracle A strictly on `pred_design` (n=11,528), disjoint from gen_train & pred_judge."""
    out_dir = os.path.join(args.output_dir, "proxy_strength_glm")
    os.makedirs(out_dir, exist_ok=True)
    set_global_seed(args.seed)

    pd_seqs = three_way["pred_design"]["seqs"]
    pd_y = three_way["pred_design"]["strengths"]
    pd_bins = three_way["pred_design"]["bins"]

    idx = np.arange(len(pd_seqs))
    tr_i, va_i = train_test_split(idx, test_size=0.10, random_state=args.seed, stratify=pd_bins)

    train_seqs = [pd_seqs[i] for i in tr_i]
    val_seqs = [pd_seqs[i] for i in va_i]
    judge_seqs = three_way["pred_judge"]["seqs"]
    judge_y = three_way["pred_judge"]["strengths"]

    train_loader = DataLoader(SeqRegDataset(train_seqs, pd_y[tr_i]), batch_size=args.glm_batch_size, shuffle=True)
    val_loader = DataLoader(SeqRegDataset(val_seqs, pd_y[va_i]), batch_size=args.glm_batch_size, shuffle=False)
    judge_loader = DataLoader(SeqRegDataset(judge_seqs, judge_y), batch_size=args.glm_batch_size, shuffle=False)

    print(
        f"\n[Proxy Strength Oracle A (trained ONLY on pred_design n={len(train_seqs)}, val={len(val_seqs)})] "
        f"Loading {args.base_model} (mode={args.tuning_mode})..."
    )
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
            f"[Proxy pred_design] Ep {epoch:02d}/{args.glm_epochs} | loss={np.mean(losses):.4f} | "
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
    judge_audit, _ = eval_glm_regressor(model, judge_loader, tokenizer, device, use_amp, with_bootstrap=True)

    ckpt_path = os.path.join(out_dir, "proxy_strength_model.pt")
    torch.save(
        {
            "arch": "glm",
            "trained_on": "pred_design",
            "base_model": args.base_model,
            "tuning_mode": args.tuning_mode,
            "lora_r": cfg["models"]["strength_lora_r"],
            "lora_alpha": cfg["models"]["strength_lora_alpha"],
            "hidden_size": int(encoder.config.hidden_size),
            "bin_target": cfg["evaluation"]["bin_target"],
            "tol": cfg["evaluation"]["target_tolerance"],
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    report = {
        "trained_on": "pred_design (11,528, disjoint from gen_train & pred_judge)",
        "base_model": args.base_model,
        "tuning_mode": args.tuning_mode,
        "train_seconds": round(time.time() - t0, 2),
        "val_metrics": val_metrics,
        "pred_judge_audit_metrics": judge_audit,
        "checkpoint_path": ckpt_path,
    }
    with open(os.path.join(out_dir, "proxy_meta.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[Proxy Oracle A] Frozen! pred_judge audit: {judge_audit}")
    return report


def train_independent_judge_on_gen_train(three_way: Dict, cfg: Dict, args, device) -> Dict:
    """
    Train Independent Final Strength Judge B strictly on `gen_train` (n=53,795) and evaluate
    strictly on held-out `pred_judge` (n=11,528) + E. coli cross-domain negative control.
    """
    out_dir = os.path.join(args.output_dir, "independent_strength_ensemble")
    os.makedirs(out_dir, exist_ok=True)

    gt_seqs = three_way["gen_train"]["seqs"]
    gt_y = three_way["gen_train"]["strengths"]
    gt_bins = three_way["gen_train"]["bins"]
    pj_seqs = three_way["pred_judge"]["seqs"]
    pj_y = three_way["pred_judge"]["strengths"]
    seq_len = int(cfg["sequence"]["strength_train_length"])

    print(f"\n[Independent Final Judge B] Computing 8D physicochemical features (gen_train={len(gt_seqs)}, pred_judge={len(pj_seqs)})...")
    gt_phys, _ = extract_batch_physchem(gt_seqs)
    pj_phys, _ = extract_batch_physchem(pj_seqs)

    idx = np.arange(len(gt_seqs))
    tr_i, va_i = train_test_split(idx, test_size=0.10, random_state=args.seed, stratify=gt_bins)

    # Fit StandardScaler STRICTLY on gen_train training fold
    scaler = StandardScaler()
    tr_phys = scaler.fit_transform(gt_phys[tr_i])
    va_phys = scaler.transform(gt_phys[va_i])
    pj_phys_norm = scaler.transform(pj_phys)

    train_seqs = [gt_seqs[i] for i in tr_i]
    val_seqs = [gt_seqs[i] for i in va_i]

    val_loader = DataLoader(SeqRegDataset(val_seqs, gt_y[va_i], va_phys), batch_size=args.indep_batch_size, shuffle=False)
    judge_loader = DataLoader(SeqRegDataset(pj_seqs, pj_y, pj_phys_norm), batch_size=args.indep_batch_size, shuffle=False)

    ensemble_seeds = cfg["models"]["independent_ensemble_seeds"]
    mse_fn = nn.MSELoss()
    corr_w = cfg["training"]["corr_loss_weight"]

    val_preds_list = []
    judge_preds_list = []
    member_reports = []
    t0 = time.time()

    for m_seed in ensemble_seeds:
        set_global_seed(m_seed)
        train_loader = DataLoader(
            SeqRegDataset(train_seqs, gt_y[tr_i], tr_phys),
            batch_size=args.indep_batch_size,
            shuffle=True,
        )
        model = HeterogeneousConvBiGRUPhysRegressor(physchem_dim=8).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.indep_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.indep_epochs, 1))

        best_score = -1e9
        best_state = None
        no_improve = 0

        print(f"\n--- Training Independent Judge Member (seed={m_seed}, gen_train={len(train_seqs)}) ---")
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
        jm, jp = eval_indep_regressor(model, judge_loader, device, seq_len=seq_len)
        val_preds_list.append(vp)
        judge_preds_list.append(jp)

        ckpt_file = os.path.join(out_dir, f"indep_member_seed{m_seed}.pt")
        torch.save(
            {
                "arch": "conv_bigru_physchem",
                "trained_on": "gen_train",
                "seed": m_seed,
                "seq_len": seq_len,
                "physchem_mean": scaler.mean_.tolist(),
                "physchem_scale": scaler.scale_.tolist(),
                "bin_target": cfg["evaluation"]["bin_target"],
                "tol": cfg["evaluation"]["target_tolerance"],
                "state_dict": model.state_dict(),
            },
            ckpt_file,
        )
        member_reports.append({"seed": m_seed, "val_metrics": vm, "pred_judge_metrics": jm, "checkpoint": ckpt_file})

    ens_val_metrics = compute_reg_metrics(gt_y[va_i], np.mean(val_preds_list, axis=0))
    ens_judge_metrics = compute_reg_metrics(pj_y, np.mean(judge_preds_list, axis=0), with_bootstrap=True)

    # Cross-domain negative control audit on E. coli strength dataset (expected PCC ~ 0)
    ecoli_neg_metrics = None
    ec_p = cfg["data_paths"].get("neg_ctrl_ecoli_promoter_npy")
    ec_e = cfg["data_paths"].get("neg_ctrl_ecoli_expr_npy")
    if ec_p and ec_e and os.path.exists(ec_p) and os.path.exists(ec_e):
        ec_seqs, ec_y = load_ecoli_negative_control(ec_p, ec_e)
        ec_phys, _ = extract_batch_physchem(ec_seqs)
        ec_loader = DataLoader(
            SeqRegDataset(ec_seqs, ec_y, scaler.transform(ec_phys)),
            batch_size=args.indep_batch_size,
            shuffle=False,
        )
        ec_preds = []
        for rep in member_reports:
            ck = torch.load(rep["checkpoint"], map_location=device, weights_only=False)
            m = HeterogeneousConvBiGRUPhysRegressor(physchem_dim=8).to(device)
            m.load_state_dict(ck["state_dict"])
            _, ep = eval_indep_regressor(m, ec_loader, device, seq_len=50)
            ec_preds.append(ep)
        ecoli_neg_metrics = compute_reg_metrics(ec_y, np.mean(ec_preds, axis=0))
        print(f"[Negative Control E. coli n={len(ec_seqs)}] Yeast Judge cross-domain PCC={ecoli_neg_metrics['pearson_r']:.4f}, Spearman={ecoli_neg_metrics['spearman_rho']:.4f}")

    ref_phys_path = os.path.join(out_dir, "real_gen_train_physchem.npy")
    np.save(ref_phys_path, gt_phys)

    report = {
        "arch": "HeterogeneousConvBiGRUPhysRegressor_Ensemble",
        "trained_on": "gen_train (53,795)",
        "evaluated_on": "pred_judge (11,528, strictly held-out)",
        "ensemble_seeds": ensemble_seeds,
        "train_seconds": round(time.time() - t0, 2),
        "ensemble_val_metrics": ens_val_metrics,
        "ensemble_pred_judge_metrics": ens_judge_metrics,
        "negative_control_ecoli_metrics": ecoli_neg_metrics,
        "members": member_reports,
        "ref_physchem_path": ref_phys_path,
        "bin_target": cfg["evaluation"]["bin_target"],
        "tol": cfg["evaluation"]["target_tolerance"],
    }
    with open(os.path.join(out_dir, "independent_meta.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[Independent Final Judge B] 3-Seed Ensemble Frozen!")
    print(f"Held-out pred_judge (n={ens_judge_metrics['n']}): PCC={ens_judge_metrics['pearson_r']:.4f} "
          f"(95% CI [{ens_judge_metrics.get('pearson_ci95_low', 0):.4f}, {ens_judge_metrics.get('pearson_ci95_high', 0):.4f}]), "
          f"Spearman={ens_judge_metrics['spearman_rho']:.4f}, RMSE={ens_judge_metrics['rmse']:.4f}")
    return report


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Train Dual Strength Oracles on Group 17 x Group 18 3-way yeast splits.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--which", type=str, default="both", choices=["both", "proxy", "independent"])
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
    print(f"[Strength Oracles] Device={device}, AMP={use_amp}, Which={args.which}, Output={args.output_dir}")

    three_way = load_yeast_strength_three_way(cfg, verify_disjoint=True)
    for k in ("gen_train", "pred_design", "pred_judge"):
        st = three_way[k]["stats"]
        print(f"  {k:12s}: n={st['n']:6d}, mean={st['mean']:.4f}, std={st['std']:.4f}, range=[{st['min']:.2f}, {st['max']:.2f}]")

    summary = {
        "aligned_benchmark": cfg["aligned_benchmark"],
        "bin_target": cfg["evaluation"]["bin_target"],
        "tol": cfg["evaluation"]["target_tolerance"],
    }
    if args.which in ("both", "proxy"):
        summary["proxy_oracle_pred_design"] = train_proxy_on_pred_design(three_way, cfg, args, device, use_amp)
    if args.which in ("both", "independent"):
        summary["independent_judge_gen_train"] = train_independent_judge_on_gen_train(three_way, cfg, args, device)

    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, "strength_oracles_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nAll requested strength oracles saved to {args.output_dir}. Report: {report_path}")


if __name__ == "__main__":
    main()
