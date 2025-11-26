from typing import Optional
import torch
import torch.nn as nn

try:
    from transformers import AutoModel, AutoConfig
except Exception as e:
    AutoModel = None
    AutoConfig = None


class ProtBERTClassifier(nn.Module):
    """
    Fine-tune ProtBERT (Rostlab/prot-bert-bfd) for binary classification.
    """
    def __init__(self,
                 model_name: str = "Rostlab/prot_bert_bfd",
                 num_labels: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        if AutoConfig is None:
            raise ImportError("Transformers is required for ProtBERT.")
        self.config = AutoConfig.from_pretrained(model_name, num_labels=num_labels)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        hidden = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # [CLS]
        logits = self.classifier(self.dropout(cls))
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        return {"loss": loss, "logits": logits}
