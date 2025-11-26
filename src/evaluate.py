import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import (
    set_seed, get_logger, logits_to_probs, compute_metrics, save_json
)
from preprocess import AMPBaselineDataset, AMPProtBERTDataset
from model_amplify import AMPlifyBaseline
from model_protbert import ProtBERTClassifier

try:
    from transformers import AutoTokenizer
except Exception:
    AutoTokenizer = None


@torch.no_grad()
def predict(model, dl, device, mode="amplify"):
    model.eval()
    all_probs, all_labels = [], []
    for batch in dl:
        if mode == "amplify":
            x, lengths, y = batch
            x, lengths = x.to(device), lengths.to(device)
            logits = model(x, lengths)
            labels = y.numpy()
        else:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            logits = out["logits"]
            labels = batch["labels"].cpu().numpy()

        probs = logits_to_probs(logits).cpu().numpy()  # positive-class probs
        all_probs.append(probs)
        all_labels.append(labels)

    return np.concatenate(all_probs), np.concatenate(all_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["amplify", "protbert"], required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--pos_test", type=str, required=True, help="Path to positive FASTA (test set)")
    parser.add_argument("--neg_test", type=str, required=True, help="Path to negative FASTA (test set)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_len", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="outputs/eval/metrics.json",
                        help="Path for metrics JSON")
    # NEW: arrays + export options
    parser.add_argument("--save_arrays", action="store_true", default=True,
                        help="Save y_true.npy and y_prob.npy next to metrics.json")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Threshold for confusion matrix & derived metrics")
    parser.add_argument("--export_plots_dir", type=str, default="results/plots",
                        help="If set, copies arrays into this dir for plotting")
    parser.add_argument("--export_prefix", type=str, default=None,
                        help="Filename prefix to use when exporting arrays (e.g., 'protbert')")
    args = parser.parse_args()

    set_seed(args.seed)
    logger = get_logger("eval")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # build dataset/dataloader
    if args.model == "amplify":
        ds = AMPBaselineDataset(args.pos_test, args.neg_test, max_len=args.max_len, split="test", val_ratio=0.0)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        model = AMPlifyBaseline()
        mode = "amplify"
    else:
        if AutoTokenizer is None:
            raise ImportError("Transformers is required for ProtBERT.")
        # if tokenizer saved with the checkpoint dir, prefer it
        tokenizer_dir = os.path.join(os.path.dirname(args.checkpoint), "tokenizer")
        from transformers import AutoTokenizer as _AT
        tokenizer = _AT.from_pretrained(tokenizer_dir if os.path.exists(tokenizer_dir) else "Rostlab/prot_bert_bfd",
                                        do_lower_case=False)
        ds = AMPProtBERTDataset(args.pos_test, args.neg_test, tokenizer, max_len=args.max_len, split="test", val_ratio=0.0)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        model = ProtBERTClassifier()
        mode = "protbert"

    # load checkpoint
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.to(device)

    # predictions
    probs, labels = predict(model, dl, device, mode=mode)

    # metrics (thresholded confusion matrix included)
    from sklearn.metrics import confusion_matrix
    y_pred = (probs >= args.threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, y_pred).ravel()

    base_metrics = compute_metrics(labels, probs)
    base_metrics.update({
        "threshold_used": float(args.threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "model": args.model,
        "num_samples": int(labels.shape[0]),
    })

    # ensure output dir
    out_dir = os.path.dirname(args.out)
    os.makedirs(out_dir, exist_ok=True)

    # save arrays (next to metrics)
    if args.save_arrays:
        np.save(os.path.join(out_dir, "y_true.npy"), labels)
        np.save(os.path.join(out_dir, "y_prob.npy"), probs)

    # optional export for global plotting (results/plots/prefix_y_true.npy)
    if args.export_prefix:
        os.makedirs(args.export_plots_dir, exist_ok=True)
        np.save(os.path.join(args.export_plots_dir, f"{args.export_prefix}_y_true.npy"), labels)
        np.save(os.path.join(args.export_plots_dir, f"{args.export_prefix}_y_prob.npy"), probs)

    # write metrics JSON
    save_json(base_metrics, args.out)
    logger.info(f"Evaluation metrics saved to {args.out}")
    logger.info(base_metrics)

    # friendly summary
    logger.info(f"Arrays saved: {args.save_arrays} (dir: {out_dir})")
    if args.export_prefix:
        logger.info(f"Exported arrays to {args.export_plots_dir} with prefix '{args.export_prefix}'")


if __name__ == "__main__":
    main()
