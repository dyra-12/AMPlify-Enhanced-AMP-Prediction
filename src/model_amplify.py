from typing import Tuple
import torch
import torch.nn as nn


class ContextAttention(nn.Module):
    """
    Simple context attention pooling over time.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.att = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """
        x: (B, T, H)
        mask: (B, T) with 1 for valid, 0 for pad
        """
        scores = self.att(x).squeeze(-1)  # (B,T)
        # mask invalid positions with large negative
        scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)  # (B,T)
        pooled = torch.bmm(attn.unsqueeze(1), x).squeeze(1)  # (B,H)
        return pooled, attn


class AMPlifyBaseline(nn.Module):
    """
    AMPlify-like baseline: BiLSTM -> Multi-Head Self-Attention -> Context Attention -> Classifier
    Input is one-hot of size 20 over max_len.
    """
    def __init__(self,
                 input_dim: int = 20,
                 lstm_hidden: int = 128,
                 lstm_layers: int = 1,
                 mh_heads: int = 4,
                 dropout: float = 0.3,
                 num_classes: int = 2):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=True
        )
        self.mh = nn.MultiheadAttention(
            embed_dim=2 * lstm_hidden, num_heads=mh_heads, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(2 * lstm_hidden)
        self.context_att = ContextAttention(2 * lstm_hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * lstm_hidden, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        """
        x: (B, T, 20), lengths: (B,)
        """
        B, T, _ = x.size()
        # pack/pad optional: here we use mask
        mask = torch.arange(T, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)  # (B,T)

        lstm_out, _ = self.bilstm(x)  # (B,T,2H)
        # Multi-head self-attention
        attn_out, _ = self.mh(lstm_out, lstm_out, lstm_out, key_padding_mask=~mask)
        x = self.layer_norm(lstm_out + attn_out)
        x = self.dropout(x)
        pooled, _ = self.context_att(x, mask=mask.long())
        logits = self.classifier(self.dropout(pooled))  # (B,2)
        return logits
