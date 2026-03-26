from .pooling import CLSPooling, LastTokenPooling, MeanPooling, AttentionPooling
from .head import LinearHead, MLPHead

from transformers import AutoTokenizer, AutoModel

import torch.nn as nn
import torch
import numpy as np


# Custom Log-Cosh Loss
class LogCoshLoss(nn.Module):
    def __init__(self):
        super(LogCoshLoss, self).__init__()
    
    def forward(self, y_pred, y_true):
        def _log_cosh(x):
            return x + torch.nn.functional.softplus(-2. * x) - np.log(2.)
        return torch.mean(_log_cosh(y_pred - y_true))


# Custom Quantile Loss
class QuantileLoss(nn.Module):
    def __init__(self, quantile=0.5):
        super(QuantileLoss, self).__init__()
        self.quantile = quantile
    
    def forward(self, y_pred, y_true):
        errors = y_true - y_pred
        return torch.mean(torch.max((self.quantile - 1) * errors, self.quantile * errors))


# Custom Hybrid MSE + MAE Loss
class HybridMSEMAE(nn.Module):
    def __init__(self, alpha=0.7):
        super(HybridMSEMAE, self).__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()
    
    def forward(self, y_pred, y_true):
        return self.alpha * self.mse(y_pred, y_true) + (1 - self.alpha) * self.mae(y_pred, y_true)


# Custom Hybrid MSE + LogCosh Loss
class HybridMSELogCosh(nn.Module):
    def __init__(self, alpha=0.7):
        super(HybridMSELogCosh, self).__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()
        self.log_cosh = LogCoshLoss()
    
    def forward(self, y_pred, y_true):
        return self.alpha * self.mse(y_pred, y_true) + (1 - self.alpha) * self.log_cosh(y_pred, y_true)


# Encoder-based regression model
class EncoderRegressor(nn.Module):
    def __init__(self, model_id, pooling_type):
        super(EncoderRegressor, self).__init__()

        # Load pre-trained encoder backbone
        self.encoder = AutoModel.from_pretrained(model_id)
        hidden_size = self.encoder.config.hidden_size

        # Apply layer normalization, dropouts, and a linear regression head
        self.norm = nn.LayerNorm(hidden_size)
        # Select the pooler based on the specified type
        pooling_map = {
            "CLS": CLSPooling(),
            "LAST": LastTokenPooling(),
            "MEAN": MeanPooling(),
            "ATTN": AttentionPooling(hidden_dim=hidden_size),
        }
        self.pooler = pooling_map[pooling_type]
        self.dropouts = nn.ModuleList([nn.Dropout(0.1 * (i + 1)) for i in range(5)])
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, **input_dicts):
        # Extract input tensors from the batch dictionary
        input_ids = input_dicts["input_ids"]
        attention_mask = input_dicts["attention_mask"]

        # Perform encoder backbone inferencing
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )

        # Apply pooling over the last hidden state
        last_hidden_state = outputs.last_hidden_state
        pooled = self.pooler(last_hidden_state, attention_mask)

        # Compute task-specific logits
        normed_output = self.norm(pooled)
        logits = torch.stack(
            [self.linear(dropout(normed_output)) for dropout in self.dropouts], dim=0
        ).mean(dim=0)

        # Compute regression loss when labels are available
        labels = input_dicts["labels"]
        loss = nn.MSELoss()(logits.view(-1), labels.view(-1).float())

        return {"loss": loss, "logits": logits}


# Custom Encoder-only model for fine-tuning on KVL task
class EncoderTaskModel(nn.Module):
    def __init__(
        self, encoder, criterion_type, delta, pooling_type, head_type, r, dropout
    ):
        super(EncoderTaskModel, self).__init__()

        self.encoder = encoder
        hidden_size = self.encoder.config.hidden_size

        # Select criterion function based on the specified type
        criterion_map = {
            "MSE": nn.MSELoss(),
            "MAE": nn.L1Loss(),
            "HUBER": nn.HuberLoss(delta=delta),
            "SMOOTH_L1": nn.SmoothL1Loss(beta=delta),
            "LOG_COSH": LogCoshLoss(),
            "QUANTILE": QuantileLoss(quantile=0.5),
            "HYBRID_MSE_MAE": HybridMSEMAE(alpha=0.7),
            "HYBRID_MSE_LOGCOSH": HybridMSELogCosh(alpha=0.7),
        }
        self.criterion = criterion_map[criterion_type.upper()]

        # Select the pooler based on the specified type
        pooling_map = {
            "CLS": CLSPooling(),
            "LAST": LastTokenPooling(),
            "MEAN": MeanPooling(),
            "ATTN": AttentionPooling(hidden_dim=hidden_size),
        }
        self.pooler = pooling_map[pooling_type]

        # Select head type based on the specified type
        head_map = {
            "LINEAR": LinearHead(hidden_dim=hidden_size),
            "MLP": MLPHead(hidden_dim=hidden_size, r=r, dropout=dropout),
        }
        self.head = head_map[head_type]

    # Forward pass
    def forward(self, **input_dicts):
        # Extract input tensors from the batch dictionary
        input_ids = input_dicts["input_ids"]
        attention_mask = input_dicts["attention_mask"]

        # Perform encoder backbone inferencing
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )

        # Apply pooling over the last hidden state
        last_hidden_state = outputs.last_hidden_state
        pooled = self.pooler(last_hidden_state, attention_mask)

        # Compute task-specific logits
        logits = self.head(pooled).squeeze(-1)
        labels = input_dicts["labels"].squeeze(-1)

        # Compute regression loss when labels are available
        loss = self.criterion(logits.float(), labels.float())

        return {"logits": logits, "loss": loss}


# Load the Encoder-only Model
def load_encoder(model_id):
    # Initialize tokenizer and set configurations
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "right"

    # Load the encoder model
    encoder = AutoModel.from_pretrained(model_id)

    # Optimize the model for memory-efficient training
    encoder.config.use_cache = False
    # encoder.gradient_checkpointing_enable()

    return tokenizer, encoder


# Load the Encoder Model with a task head
def get_encoder_model(
    encoder, criterion_type, delta, pooling_type, head_type, r, dropout
):
    # Build the task-specific model on top of the Encoder-only Model
    encoder_task_model = EncoderTaskModel(
        encoder=encoder,
        criterion_type=criterion_type,
        delta=delta,
        pooling_type=pooling_type,
        head_type=head_type,
        r=r,
        dropout=dropout,
    )

    return encoder_task_model
