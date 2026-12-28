# -*- coding: utf-8 -*-
"""
Train and freeze Promoter Validity Classifiers aligned with `G18-PRD-01_数据分类`:

Roles (`--role`):
  1. `judge` (default): Final Validity Judge
     - Train: 5 training species train.jsonl (n=10,684, 80/81bp, de-leaked)
     - Val:   5 training species dev.jsonl   (n=1,529)
     - Eval:  5 species test.jsonl (n=3,094, overall + per-species)
              AND cross-species held-out Baumanii (test n=580, all n=2,746; zero training exposure!)
     - Saves to: <checkpoints_dir>/validity_oracle/

  2. `s2_guidance`: Isolated S2 Guidance Classifier (for Guided Decoding / Guided Diffusion)
     - Train/Val: strictly inside 5-species dev.jsonl (n=1,529, 85/15 stratified split)
     - Completely isolated from Final Validity Judge!
     - Saves to: <checkpoints_dir>/s2_guidance_validity/

Supports:
  - Default gLM + LoRA: `--backbone zhihan1996/DNABERT-2-117M` or `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`
  - Fast offline verification: `--backbone cnn_fast`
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
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.data_utils import load_config, load_recognition_5species_and_ood, set_global_seed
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
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
        "auprc": float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
    }


def compute_per_species_metrics(
    y_true: np.ndarray, probs: np.ndarray, species_tags: List[str], threshold: float = 0.5
) -> Dict[str, Dict[str, float]]:
    sp_arr = np.asarray(species_tags)
    out: Dict[str, Dict[str, float]] = {}
    for sp in sorted(set(species_tags)):
        mask = sp_arr == sp
        out[sp] = compute_binary_metrics(y_true[mask], probs[mask], threshold=threshold)
    return out


def eval_glm_classifier(model, loader, tokenizer, device, use_amp: bool, threshold: float = 0.5) -> Tuple[Dict[str, float], np.ndarray]:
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
    return compute_binary_metrics(labels_arr, probs_arr, threshold=threshold), probs_arr


def eval_cnn_classifier(model, loader, device, target_len: int, threshold: float = 0.5) -> Tuple[Dict[str, float], np.ndarray]:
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
    return compute_binary_metrics(labels_arr, probs_arr, threshold=threshold), probs_arr


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Train and freeze PRD-02 Promoter Validity Classifier (Group 17 aligned).")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--role", type=str, default="judge", choices=["judge", "s2_guidance"])
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument(
        "--backbone",
        type=str,
        default=cfg["models"]["dnabert_model_name"],
        help="HF gLM name (e.g. zhihan1996/DNABERT-2-117M) or 'cnn_fast' for offline testing",
    )
    parser.add_argument("--tuning_mode", type=str, default="lora", choices=["lora", "linear_probe", "full"])
    parser.add_argument("--augment_50bp", action="store_true", help="Optionally add [15:65] 50bp windows alongside native 81bp.")
    parser.add_argument("--epochs", type=int, default=cfg["training"]["validity_epochs"])
    parser.add_argument("--batch_size", type=int, default=cfg["training"]["batch_size_dnabert"])
    parser.add_argument("--grad_accum", type=int, default=cfg["training"]["grad_accum_steps"])
    parser.add_argument("--lr", type=float, default=cfg["training"]["validity_lr"])
    parser.add_argument("--patience", type=int, default=cfg["training"]["early_stop_patience"])
    parser.add_argument("--seed", type=int, default=cfg["split_seed"])
    args = parser.parse_args()

    if args.config is not None:
        cfg = load_config(args.config)

    if args.output_dir is None:
        sub = "validity_oracle" if args.role == "judge" else "s2_guidance_validity"
        args.output_dir = os.path.join(cfg["output_dirs"]["checkpoints_dir"], sub)

    set_global_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["use_amp_fp16"] and device.type == "cuda")
    thresh = float(cfg["evaluation"]["legality_threshold"])

    print(
        f"[Validity {args.role}] Device={device}, AMP={use_amp}, Backbone={args.backbone}, "
        f"Mode={args.tuning_mode}, augment_50bp={args.augment_50bp}"
    )

    splits = load_recognition_5species_and_ood(
        train_dev_dir=cfg["data_paths"]["reg_5species_train_dev_dir"],
        test_dir=cfg["data_paths"]["reg_5species_test_dir"],
        baumanii_ood_dir=cfg["data_paths"]["reg_baumanii_ood_dir"],
        species_list=cfg.get("recognition_species_train"),
        augment_50bp=args.augment_50bp,
        core_start=int(cfg["sequence"]["reg_core_window_start"]),
        seed=args.seed,
    )

    if args.role == "judge":
        train_seqs, train_y, _ = splits["train"]
        dev_seqs, dev_y, _ = splits["dev"]
    else:
        # S2 guidance classifier uses strictly 5-species dev (n=1,529), isolated from Final Judge
        all_dev_seqs, all_dev_y, _ = splits["dev"]
        idx = np.arange(len(all_dev_seqs))
        tr_i, va_i = train_test_split(idx, test_size=0.15, random_state=args.seed, stratify=all_dev_y)
        train_seqs = [all_dev_seqs[i] for i in tr_i]
        train_y = all_dev_y[tr_i]
        dev_seqs = [all_dev_seqs[i] for i in va_i]
        dev_y = all_dev_y[va_i]

    test_seqs, test_y, test_sp = splits["test"]
    ood_test_seqs, ood_test_y, _ = splits["ood_baumanii_test"]
    ood_all_seqs, ood_all_y, _ = splits["ood_baumanii_all"]

    print(
        f"Splits -> train={len(train_seqs)}, dev={len(dev_seqs)}, "
        f"5sp_test={len(test_seqs)}, ood_baumanii_test={len(ood_test_seqs)}, ood_baumanii_all={len(ood_all_seqs)}"
    )

    train_loader = DataLoader(SeqClsDataset(train_seqs, train_y), batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(SeqClsDataset(dev_seqs, dev_y), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(SeqClsDataset(test_seqs, test_y), batch_size=args.batch_size, shuffle=False)
    ood_test_loader = DataLoader(SeqClsDataset(ood_test_seqs, ood_test_y), batch_size=args.batch_size, shuffle=False)
    ood_all_loader = DataLoader(SeqClsDataset(ood_all_seqs, ood_all_y), batch_size=args.batch_size, shuffle=False)

    criterion = nn.BCEWithLogitsLoss()
    start_time = time.time()

    if args.backbone == "cnn_fast":
        target_len = int(cfg["sequence"]["design_length"])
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

            dev_metrics, _ = eval_cnn_classifier(model, dev_loader, device, target_len=target_len, threshold=thresh)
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
        test_metrics, test_probs = eval_cnn_classifier(model, test_loader, device, target_len=target_len, threshold=thresh)
        ood_test_metrics, _ = eval_cnn_classifier(model, ood_test_loader, device, target_len=target_len, threshold=thresh)
        ood_all_metrics, _ = eval_cnn_classifier(model, ood_all_loader, device, target_len=target_len, threshold=thresh)

        ckpt_path = os.path.join(args.output_dir, "validity_model.pt")
        torch.save(
            {"arch": "cnn_fast", "role": args.role, "target_len": target_len, "state_dict": model.state_dict()},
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
            dev_metrics, _ = eval_glm_classifier(model, dev_loader, tokenizer, device, use_amp, threshold=thresh)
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
        test_metrics, test_probs = eval_glm_classifier(model, test_loader, tokenizer, device, use_amp, threshold=thresh)
        ood_test_metrics, _ = eval_glm_classifier(model, ood_test_loader, tokenizer, device, use_amp, threshold=thresh)
        ood_all_metrics, _ = eval_glm_classifier(model, ood_all_loader, tokenizer, device, use_amp, threshold=thresh)

        ckpt_path = os.path.join(args.output_dir, "validity_model.pt")
        torch.save(
            {
                "arch": "glm",
                "role": args.role,
                "base_model": args.backbone,
                "tuning_mode": args.tuning_mode,
                "lora_r": cfg["models"]["validity_lora_r"],
                "lora_alpha": cfg["models"]["validity_lora_alpha"],
                "hidden_size": int(encoder.config.hidden_size),
                "state_dict": model.state_dict(),
            },
            ckpt_path,
        )

    per_species_test = compute_per_species_metrics(test_y, test_probs, test_sp, threshold=thresh)
    elapsed = time.time() - start_time
    meta = {
        "role": args.role,
        "backbone": args.backbone,
        "tuning_mode": args.tuning_mode,
        "augment_50bp": args.augment_50bp,
        "seed": args.seed,
        "train_seconds": round(elapsed, 2),
        "best_dev_auc": best_auc,
        "test_5species_overall": test_metrics,
        "test_5species_breakdown": per_species_test,
        "ood_baumanii_test": ood_test_metrics,
        "ood_baumanii_all": ood_all_metrics,
        "checkpoint_path": ckpt_path,
    }
    with open(os.path.join(args.output_dir, "validity_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\n=== Validity Classifier ({args.role}) Frozen Successfully ===")
    print(f"5-Species In-Domain Test (n={test_metrics['n']}):   acc={test_metrics['accuracy']:.4f}, f1={test_metrics['f1']:.4f}, auc={test_metrics['auc_roc']:.4f}")
    print(f"Baumanii Cross-Species OOD (n={ood_test_metrics['n']}): acc={ood_test_metrics['accuracy']:.4f}, f1={ood_test_metrics['f1']:.4f}, auc={ood_test_metrics['auc_roc']:.4f}")
    print(f"Saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
