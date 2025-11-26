import os
import argparse
from typing import Dict
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from utils import set_seed, get_logger, EarlyStopping, logits_to_probs, compute_metrics, save_json
from preprocess import AMPBaselineDataset, AMPProtBERTDataset
from model_amplify import AMPlifyBaseline
from model_protbert import ProtBERTClassifier

try:
    from transformers import AutoTokenizer
except Exception:
    AutoTokenizer = None


def linear_warmup_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))
    return LambdaLR(optimizer, lr_lambda)


def get_dataloaders(args, logger):
    if args.model == "amplify":
        train_ds = AMPBaselineDataset(args.pos_train, args.neg_train, max_len=args.max_len, split="train",
                                      val_ratio=args.val_ratio, seed=args.seed)
        val_ds = AMPBaselineDataset(args.pos_train, args.neg_train, max_len=args.max_len, split="val",
                                    val_ratio=args.val_ratio, seed=args.seed)
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
        val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
        tokenizer = None
    else:
        if AutoTokenizer is None:
            raise ImportError("Transformers is required for ProtBERT.")
        tokenizer = AutoTokenizer.from_pretrained("Rostlab/prot_bert_bfd", do_lower_case=False)
        train_ds = AMPProtBERTDataset(args.pos_train, args.neg_train, tokenizer, max_len=args.max_len,
                                      split="train", val_ratio=args.val_ratio, seed=args.seed)
        val_ds = AMPProtBERTDataset(args.pos_train, args.neg_train, tokenizer, max_len=args.max_len,
                                    split="val", val_ratio=args.val_ratio, seed=args.seed)
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
        val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    logger.info(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")
    return train_dl, val_dl, tokenizer


def train_one_epoch(model, dl, device, optimizer, scheduler, args, mode="amplify"):
    model.train()
    total_loss = 0.0
    all_probs, all_labels = [], []
    for batch in dl:
        optimizer.zero_grad()
        if mode == "amplify":
            x, lengths, y = batch
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            logits = model(x, lengths)
            loss = torch.nn.functional.cross_entropy(logits, y)
        else:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out["loss"]
            logits = out["logits"]
            y = batch["labels"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * y.size(0)
        probs = logits_to_probs(logits).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.detach().cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    metrics = compute_metrics(all_labels, all_probs)
    metrics["loss"] = total_loss / len(dl.dataset)
    return metrics


@torch.no_grad()
def evaluate(model, dl, device, mode="amplify"):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    for batch in dl:
        if mode == "amplify":
            x, lengths, y = batch
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            logits = model(x, lengths)
            loss = torch.nn.functional.cross_entropy(logits, y)
        else:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out["loss"]
            logits = out["logits"]
            y = batch["labels"]

        total_loss += loss.item() * y.size(0)
        probs = logits_to_probs(logits).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.detach().cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    metrics = compute_metrics(all_labels, all_probs)
    metrics["loss"] = total_loss / len(dl.dataset)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["amplify", "protbert"], default="protbert")
    parser.add_argument("--pos_train", type=str, required=True, help="Path to positive FASTA (train set)")
    parser.add_argument("--neg_train", type=str, required=True, help="Path to negative FASTA (train set)")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_len", type=int, default=200)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    logger = get_logger("train")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    train_dl, val_dl, tokenizer = get_dataloaders(args, logger)

    if args.model == "amplify":
        model = AMPlifyBaseline()
        total_steps = len(train_dl) * args.epochs
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = None  # Often not critical for baseline; can add warmup if desired
        mode = "amplify"
    else:
        model = ProtBERTClassifier()
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        total_steps = len(train_dl) * args.epochs
        warmup_steps = int(total_steps * args.warmup_ratio)
        scheduler = linear_warmup_scheduler(optimizer, warmup_steps, total_steps)
        mode = "protbert"

    model.to(device)
    stopper = EarlyStopping(patience=args.patience, mode="min")
    best_val = None

    history = {"train": [], "val": []}

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_dl, device, optimizer, scheduler, args, mode=mode)
        val_metrics = evaluate(model, val_dl, device, mode=mode)

        history["train"].append({"epoch": epoch, **train_metrics})
        history["val"].append({"epoch": epoch, **val_metrics})

        logger.info(f"Epoch {epoch:02d} | "
                    f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
                    f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1']:.4f} val_auc={val_metrics['roc_auc']:.4f}")

        # Early stopping on val_loss
        if stopper.step(val_metrics["loss"]):
            logger.info("Early stopping triggered.")
            break

        # Save best
        if best_val is None or val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            save_path = os.path.join(args.output_dir, f"{args.model}_best.pt")
            torch.save(model.state_dict(), save_path)
            logger.info(f"Saved best model to {save_path}")
            if tokenizer is not None:
                tok_dir = os.path.join(args.output_dir, "tokenizer")
                os.makedirs(tok_dir, exist_ok=True)
                tokenizer.save_pretrained(tok_dir)

    # Save training curves / metrics
    save_json(history, os.path.join(args.output_dir, f"{args.model}_history.json"))
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
