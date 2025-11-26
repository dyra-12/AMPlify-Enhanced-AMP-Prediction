import os
from typing import List, Tuple, Optional, Dict
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")  # 20 standard
AA2IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


def read_fasta(path: str) -> List[Tuple[str, str]]:
    """
    Returns list of (header, sequence)
    """
    entries = []
    if not os.path.exists(path):
        return entries
    with open(path) as f:
        header = None
        seq_chunks = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    entries.append((header, "".join(seq_chunks).upper()))
                header = line[1:]
                seq_chunks = []
            else:
                seq_chunks.append(line)
        if header is not None:
            entries.append((header, "".join(seq_chunks).upper()))
    return entries


def one_hot_encode(seq: str, max_len: int = 200) -> np.ndarray:
    """
    Shape: (max_len, 20)
    Unknown aa -> all zeros
    """
    x = np.zeros((max_len, len(AMINO_ACIDS)), dtype=np.float32)
    for i, ch in enumerate(seq[:max_len]):
        if ch in AA2IDX:
            x[i, AA2IDX[ch]] = 1.0
    return x


class AMPBaselineDataset(Dataset):
    """
    For AMPlify baseline (one-hot → BiLSTM).
    """
    def __init__(self,
                 pos_fasta: str,
                 neg_fasta: str,
                 max_len: int = 200,
                 split: str = "train",
                 val_ratio: float = 0.1,
                 seed: int = 42):
        pos = read_fasta(pos_fasta)
        neg = read_fasta(neg_fasta)
        data = [(s, 1) for _, s in pos] + [(s, 0) for _, s in neg]
        random.Random(seed).shuffle(data)

        n = len(data)
        n_val = int(n * val_ratio)
        if split == "train":
            self.samples = data[n_val:]
        elif split == "val":
            self.samples = data[:n_val]
        else:
            self.samples = data  # for a dedicated test file, pass that file instead
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, y = self.samples[idx]
        x = one_hot_encode(seq, self.max_len)  # (L,20)
        length = min(len(seq), self.max_len)
        return torch.from_numpy(x), torch.tensor(length, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class AMPProtBERTDataset(Dataset):
    """
    For ProtBERT fine-tuning (tokenizer provided externally).
    """
    def __init__(self,
                 pos_fasta: str,
                 neg_fasta: str,
                 tokenizer,
                 max_len: int = 200,
                 split: str = "train",
                 val_ratio: float = 0.1,
                 seed: int = 42):
        pos = read_fasta(pos_fasta)
        neg = read_fasta(neg_fasta)
        data = [(s, 1) for _, s in pos] + [(s, 0) for _, s in neg]
        random.Random(seed).shuffle(data)

        n = len(data)
        n_val = int(n * val_ratio)
        if split == "train":
            self.samples = data[n_val:]
        elif split == "val":
            self.samples = data[:n_val]
        else:
            self.samples = data
        self.max_len = max_len
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, y = self.samples[idx]
        # ProtBERT expects space-separated amino acids, e.g., "A B C ..."
        spaced = " ".join(list(seq[:self.max_len]))
        tok = self.tokenizer(
            spaced,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in tok.items()}
        item["labels"] = torch.tensor(y, dtype=torch.long)
        return item
