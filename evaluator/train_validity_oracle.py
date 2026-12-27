# -*- coding: utf-8 -*-
"""
Train and freeze the Promoter Validity Classifier (Oracle 1: Promoter vs. Non-Promoter).

Supports:
- Default course-compliant gLM mode: `--backbone zhihan1996/DNABERT-2-117M` (with LoRA + AMP fp16 for 4GB VRAM)
- Alternative HF gLMs: `--backbone InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`
- Fast offline verification mode: `--backbone cnn_fast`

Saves frozen checkpoint & test metrics to:
  F:/code/cell/code/artifacts/checkpoints/validity_oracle/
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
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.data_utils import load_config, load_ecoli_validity_splits, set_global_seed
from evaluator.models import (
    FastMotifCNNClassifier,
    GLMValidityClassifier,
    encode_onehot_batch,
    load_glm_encoder_and_tokenizer,
)


class SeqClsDataset(Dataset):
    def __init__(self, seqs: List[str], labels: np.ndarray):
        self.seqs = seqs
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        return self.seqs[idx], self.labels[idx]


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    preds = (probs >= threshold).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
        "auprc": float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
    }


def eval_glm_classifier(model, loader, tokenizer, device, use_amp: bool) -> Tuple[Dict[str, float], np.ndarray]:
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for seqs, labels in loader:
            enc = tokenizer(list(seqs), padding=True, truncation=True, max_length=128, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(logits).float().cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    probs_arr = np.concatenate(all_probs)
    labels_arr = np.concatenate(all_labels).astype(np.int64)
    return compute_binary_metrics(labels_arr, probs_arr), probs_arr


def eval_cnn_classifier(model, loader, device, target_len: int) -> Tuple[Dict[str, float], np.ndarray]:
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for seqs, labels in loader:
            x = encode_onehot_batch(list(seqs), target_len=target_len).to(device)
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    probs_arr = np.concatenate(all_probs)
    labels_arr = np.concatenate(all_labels).astype(np.int64)
    return compute_binary_metrics(labels_arr, probs_arr), probs_arr


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Train and freeze PRD-02 Promoter Validity Oracle.")
    parser.add_argument("--config", type=str, default=None, help="Path to evaluator_config.json")
    parser.add_argument("--ecoli_reg_dir", type=str, default=cfg["data_paths"]["ecoli_reg_dir"])
    parser.add_argument("--output_dir", type=str, default=os.path.join(cfg["output_dirs"]["checkpoints_dir"], "validity_oracle"))
    parser.add_argument(
        "--backbone",
        type=str,
        default=cfg["models"]["dnabert_model_name"],
        help="HF gLM name (e.g. zhihan1996/DNABERT-2-117M) or 'cnn_fast' for offline testing",
    )
    parser.add_argument("--tuning_mode", type=str, default="lora", choices=["lora", "linear_probe", "full"])
    parser.add_argument("--epochs", type=int, default=cfg["training"]["validity_epochs"])
    parser.add_argument("--batch_size", type=int, default=cfg["training"]["batch_size_dnabert"])
    parser.add_argument("--grad_accum", type=int, default=cfg["training"]["grad_accum_steps"])
    parser.add_argument("--lr", type=float, default=cfg["training"]["validity_lr"])
    parser.add_argument("--patience", type=int, default=cfg["training"]["early_stop_patience"])
    parser.add_argument("--seed", type=int, default=cfg["split_seed"])
    args = parser.parse_args()

    if args.config is not None:
        cfg = load_config(args.config)

    set_global_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["use_amp_fp16"] and device.type == "cuda")

    print(f"[Validity Oracle] Device={device}, AMP={use_amp}, Backbone={args.backbone}, Mode={args.tuning_mode}")
    core_start = int(cfg.get("sequence", {}).get("reg_core_window_start", 15))
    splits = load_ecoli_validity_splits(
        args.ecoli_reg_dir, augment_crop_len=50, core_start=core_start, seed=args.seed
    )
    test_50_splits = load_ecoli_validity_splits(
        args.ecoli_reg_dir, crop_len=50, augment_crop_len=None, core_start=core_start, seed=args.seed
    )

    train_loader = DataLoader(SeqClsDataset(*splits["train"]), batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(SeqClsDataset(*splits["dev"]), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(SeqClsDataset(*splits["test"]), batch_size=args.batch_size, shuffle=False)
    test50_loader = DataLoader(SeqClsDataset(*test_50_splits["test"]), batch_size=args.batch_size, shuffle=False)

    print(
        f"Loaded E. coli recognition splits (with 50bp core augmentation): "
        f"train={len(splits['train'][0])}, dev={len(splits['dev'][0])}, "
        f"test_dual={len(splits['test'][0])}, test_50bp={len(test_50_splits['test'][0])}"
    )

    criterion = nn.BCEWithLogitsLoss()
    start_time = time.time()

    if args.backbone == "cnn_fast":
        target_len = 81
        model = FastMotifCNNClassifier().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

        best_auc = -1.0
        best_state = None
        no_improve = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            for seqs, labels in train_loader:
                x = encode_onehot_batch(list(seqs), target_len=target_len).to(device)
                y = labels.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.item()))
            scheduler.step()

            dev_metrics, _ = eval_cnn_classifier(model, dev_loader, device, target_len=target_len)
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={np.mean(losses):.4f} | "
                f"dev_acc={dev_metrics['accuracy']:.4f} | dev_f1={dev_metrics['f1']:.4f} | "
                f"dev_auc={dev_metrics['auc_roc']:.4f}"
            )
            if dev_metrics["auc_roc"] > best_auc:
                best_auc = dev_metrics["auc_roc"]
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch}.")
                    break

        model.load_state_dict(best_state)
        test_dual_metrics, _ = eval_cnn_classifier(model, test_loader, device, target_len=target_len)
        test_50_metrics, _ = eval_cnn_classifier(model, test50_loader, device, target_len=target_len)

        ckpt_path = os.path.join(args.output_dir, "validity_model.pt")
        torch.save(
            {
                "arch": "cnn_fast",
                "target_len": target_len,
                "state_dict": model.state_dict(),
            },
            ckpt_path,
        )
    else:
        encoder, tokenizer = load_glm_encoder_and_tokenizer(
            model_name=args.backbone,
            tuning_mode=args.tuning_mode,
            lora_r=cfg["models"]["validity_lora_r"],
            lora_alpha=cfg["models"]["validity_lora_alpha"],
        )
        model = GLMValidityClassifier(encoder).to(device)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        print(f"Trainable params: {sum(p.numel() for p in trainable_params):,} / {sum(p.numel() for p in model.parameters()):,}")

        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_auc = -1.0
        best_state = None
        no_improve = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            losses = []
            for step, (seqs, labels) in enumerate(train_loader, start=1):
                enc = tokenizer(list(seqs), padding=True, truncation=True, max_length=128, return_tensors="pt")
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)
                y = labels.to(device)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(logits, y) / args.grad_accum

                scaler.scale(loss).backward()
                losses.append(float(loss.item() * args.grad_accum))

                if step % args.grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

            scheduler.step()
            dev_metrics, _ = eval_glm_classifier(model, dev_loader, tokenizer, device, use_amp)
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={np.mean(losses):.4f} | "
                f"dev_acc={dev_metrics['accuracy']:.4f} | dev_f1={dev_metrics['f1']:.4f} | "
                f"dev_auc={dev_metrics['auc_roc']:.4f}"
            )
            if dev_metrics["auc_roc"] > best_auc:
                best_auc = dev_metrics["auc_roc"]
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch}.")
                    break

        model.load_state_dict(best_state)
        test_dual_metrics, _ = eval_glm_classifier(model, test_loader, tokenizer, device, use_amp)
        test_50_metrics, _ = eval_glm_classifier(model, test50_loader, tokenizer, device, use_amp)

        ckpt_path = os.path.join(args.output_dir, "validity_model.pt")
        torch.save(
            {
                "arch": "glm",
                "base_model": args.backbone,
                "tuning_mode": args.tuning_mode,
                "lora_r": cfg["models"]["validity_lora_r"],
                "lora_alpha": cfg["models"]["validity_lora_alpha"],
                "hidden_size": int(encoder.config.hidden_size),
                "state_dict": model.state_dict(),
            },
            ckpt_path,
        )

    elapsed = time.time() - start_time
    meta = {
        "backbone": args.backbone,
        "tuning_mode": args.tuning_mode,
        "seed": args.seed,
        "train_seconds": round(elapsed, 2),
        "best_dev_auc": best_auc,
        "test_dual_metrics": test_dual_metrics,
        "test_50bp_metrics": test_50_metrics,
        "checkpoint_path": ckpt_path,
    }
    meta_path = os.path.join(args.output_dir, "validity_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\n=== Validity Oracle Frozen Successfully ===")
    print(f"Test (dual 81bp+50bp): {test_dual_metrics}")
    print(f"Test (strict 50bp):    {test_50_metrics}")
    print(f"Saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
