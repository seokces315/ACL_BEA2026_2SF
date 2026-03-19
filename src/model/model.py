from .pooling import CLSPooling, LastTokenPooling, MeanPooling, AttentionPooling
from .head import LinearHead, MLPHead

from transformers import AutoTokenizer, AutoModel
from typing import cast

import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np


DEFAULT_BIN_CENTERS = np.array([-4.0, -2.0, 0.0, 2.0, 4.0], dtype=np.float32)


def compute_bin_centers(y_values, num_bins=5):
    y_values = np.asarray(y_values, dtype=np.float32)
    if num_bins == 5:
        bin_edges = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32)
        fallback = DEFAULT_BIN_CENTERS
    else:
        quantiles = np.linspace(0.0, 1.0, num_bins + 1)[1:-1]
        bin_edges = np.quantile(y_values, quantiles).astype(np.float32)
        fallback = np.linspace(float(y_values.min()), float(y_values.max()), num_bins).astype(
            np.float32
        )

    bin_ids = np.digitize(y_values, bins=bin_edges, right=False)
    centers = []
    for idx in range(num_bins):
        mask = bin_ids == idx
        if np.any(mask):
            centers.append(float(np.mean(y_values[mask])))
        else:
            centers.append(float(fallback[idx]))
    return np.asarray(centers, dtype=np.float32), bin_edges


def assign_bin_labels(y_values, num_bins=5, bin_edges=None):
    y_values = np.asarray(y_values, dtype=np.float32)
    if bin_edges is None:
        if num_bins == 5:
            bin_edges = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32)
        else:
            quantiles = np.linspace(0.0, 1.0, num_bins + 1)[1:-1]
            bin_edges = np.quantile(y_values, quantiles).astype(np.float32)
    return np.digitize(y_values, bins=np.asarray(bin_edges, dtype=np.float32), right=False)


def freeze_encoder_embeddings(encoder):
    embeddings = None
    if hasattr(encoder, "embeddings"):
        embeddings = encoder.embeddings
    elif hasattr(encoder, "deberta") and hasattr(encoder.deberta, "embeddings"):
        embeddings = encoder.deberta.embeddings

    if embeddings is None:
        return False

    for param in embeddings.parameters():
        param.requires_grad = False
    return True


def _reduce_weighted_loss(loss_values, sample_weight=None):
    if sample_weight is None:
        return loss_values.mean()

    weights = sample_weight.float()
    weights = weights / weights.mean().clamp(min=1e-8)
    return (loss_values * weights).mean()


def _build_pooler(pooling_type, hidden_size):
    pooling_map = {
        "CLS": CLSPooling(),
        "LAST": LastTokenPooling(),
        "MEAN": MeanPooling(),
        "ATTN": AttentionPooling(hidden_dim=hidden_size),
    }
    return pooling_map[pooling_type]


def _build_regression_loss(criterion_type, delta, logits, labels, sample_weight=None):
    if criterion_type == "MSE":
        loss_values = F.mse_loss(logits.float(), labels.float(), reduction="none")
    elif criterion_type == "HUBER":
        loss_values = F.huber_loss(
            logits.float(),
            labels.float(),
            reduction="none",
            delta=delta,
        )
    else:
        raise ValueError(f"Unsupported criterion_type: {criterion_type}")

    return _reduce_weighted_loss(loss_values, sample_weight=sample_weight)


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
        self.pooler = _build_pooler(pooling_type, hidden_size)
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
        self,
        encoder,
        criterion_type,
        delta,
        pooling_type,
        head_type,
        r,
        dropout,
        freeze_embeddings_only=False,
    ):
        super(EncoderTaskModel, self).__init__()

        self.encoder = encoder
        self.criterion_type = criterion_type
        self.delta = delta
        hidden_size = self.encoder.config.hidden_size
        if freeze_embeddings_only:
            freeze_encoder_embeddings(self.encoder)

        # Select the pooler based on the specified type
        self.pooler = _build_pooler(pooling_type, hidden_size)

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
        sample_weight = input_dicts.get("sample_weight")

        # Compute regression loss when labels are available
        loss = _build_regression_loss(
            self.criterion_type,
            self.delta,
            logits,
            labels,
            sample_weight=sample_weight,
        )

        return {"logits": logits, "loss": loss}


class OrdinalResidualEncoderTaskModel(nn.Module):
    def __init__(
        self,
        encoder,
        criterion_type,
        delta,
        pooling_type,
        head_type,
        r,
        dropout,
        bin_centers,
        bin_loss_weight=0.35,
        residual_scale=1.25,
        freeze_embeddings_only=False,
    ):
        super().__init__()

        self.encoder = encoder
        self.criterion_type = criterion_type
        self.delta = delta
        self.bin_loss_weight = bin_loss_weight
        self.residual_scale = residual_scale
        hidden_size = self.encoder.config.hidden_size

        if freeze_embeddings_only:
            freeze_encoder_embeddings(self.encoder)

        self.pooler = _build_pooler(pooling_type, hidden_size)
        self.dropout = nn.Dropout(dropout)

        shared_head_map = {
            "LINEAR": nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Dropout(dropout),
            ),
            "MLP": nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
            ),
        }
        self.shared = shared_head_map[head_type]

        residual_hidden = max(hidden_size // max(r, 1), 64)
        self.bin_classifier = nn.Linear(hidden_size, len(bin_centers))
        self.residual_head = nn.Sequential(
            nn.Linear(hidden_size, residual_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(residual_hidden, 1),
        )
        self.register_buffer(
            "bin_centers",
            torch.tensor(bin_centers, dtype=torch.float32),
        )

    def forward(self, **input_dicts):
        input_ids = input_dicts["input_ids"]
        attention_mask = input_dicts["attention_mask"]
        labels = input_dicts["labels"].view(-1)
        bin_labels = input_dicts.get("bin_labels")
        sample_weight = input_dicts.get("sample_weight")

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )

        pooled = self.pooler(outputs.last_hidden_state, attention_mask)
        shared = self.shared(self.dropout(pooled))

        bin_logits = self.bin_classifier(shared)
        bin_probs = torch.softmax(bin_logits, dim=-1)
        bin_centers = cast(torch.Tensor, getattr(self, "bin_centers"))
        ordinal_score = torch.sum(bin_probs * bin_centers.unsqueeze(0), dim=-1)
        residual = torch.tanh(self.residual_head(shared).squeeze(-1)) * self.residual_scale
        logits = ordinal_score + residual

        reg_loss = _build_regression_loss(
            self.criterion_type,
            self.delta,
            logits,
            labels,
            sample_weight=sample_weight,
        )

        if bin_labels is None:
            bin_loss = torch.tensor(0.0, device=logits.device)
        else:
            bin_loss_values = F.cross_entropy(bin_logits, bin_labels.long(), reduction="none")
            bin_loss = _reduce_weighted_loss(bin_loss_values, sample_weight=sample_weight)

        loss = reg_loss + (self.bin_loss_weight * bin_loss)
        return {
            "logits": logits,
            "loss": loss,
            "bin_logits": bin_logits,
            "ordinal_score": ordinal_score,
            "residual": residual,
        }


# Load the Encoder-only Model
def load_encoder(model_id, additional_special_tokens=None):
    # Initialize tokenizer and set configurations
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "right"

    # Load the encoder model
    encoder = AutoModel.from_pretrained(model_id)

    if additional_special_tokens:
        added_tokens = tokenizer.add_special_tokens(
            {"additional_special_tokens": list(additional_special_tokens)}
        )
        if added_tokens > 0:
            encoder.resize_token_embeddings(len(tokenizer))

    # Optimize the model for memory-efficient training
    encoder.config.use_cache = False
    # encoder.gradient_checkpointing_enable()

    return tokenizer, encoder


# Load the Encoder Model with a task head
def get_encoder_model(
    encoder,
    criterion_type,
    delta,
    pooling_type,
    head_type,
    r,
    dropout,
    prediction_head="plain",
    freeze_embeddings_only=False,
    bin_centers=None,
    bin_loss_weight=0.35,
    residual_scale=1.25,
):
    # Build the task-specific model on top of the Encoder-only Model
    if prediction_head == "ordinal_residual":
        if bin_centers is None:
            raise ValueError("bin_centers must be provided for ordinal_residual head")
        encoder_task_model = OrdinalResidualEncoderTaskModel(
            encoder=encoder,
            criterion_type=criterion_type,
            delta=delta,
            pooling_type=pooling_type,
            head_type=head_type,
            r=r,
            dropout=dropout,
            bin_centers=bin_centers,
            bin_loss_weight=bin_loss_weight,
            residual_scale=residual_scale,
            freeze_embeddings_only=freeze_embeddings_only,
        )
    else:
        encoder_task_model = EncoderTaskModel(
            encoder=encoder,
            criterion_type=criterion_type,
            delta=delta,
            pooling_type=pooling_type,
            head_type=head_type,
            r=r,
            dropout=dropout,
            freeze_embeddings_only=freeze_embeddings_only,
        )

    return encoder_task_model
