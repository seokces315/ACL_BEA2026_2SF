from .pooling import (
    CLSPooling,
    LastTokenPooling,
    MeanPooling,
    AttentionPooling,
    MaskedMeanPooling,
    MaskedAttentionPooling,
    TargetGuidedAttentionPooling,
)
from .head import (
    LinearHead,
    MLPHead,
    FusionLinearHead,
    FusionMLPHead,
)
from .fusion import GatedFieldFusion, TargetAwareFieldFusion

from transformers import AutoTokenizer, AutoModel

import torch.nn as nn
import torch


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
        criterion_map = {"MSE": nn.MSELoss(), "HUBER": nn.HuberLoss(delta=delta)}
        self.criterion = criterion_map[criterion_type]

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

        labels = input_dicts.get("labels", None)

        if labels is not None:
            labels = labels.squeeze(-1)

            # Compute regression loss when labels are available
            loss = self.criterion(logits.float(), labels.float())

            return {"logits": logits, "loss": loss}

        return {"logits": logits}


# Target-guided model with field-aware pooling and MLP fusion for regression
class TGAPTaskModel(nn.Module):
    def __init__(
        self, encoder, criterion_type, delta, target_type, proj_dim, head_type, dropout
    ):
        super(TGAPTaskModel, self).__init__()

        self.encoder = encoder
        hidden_size = self.encoder.config.hidden_size

        # Select criterion function based on the specified type
        criterion_map = {"MSE": nn.MSELoss(), "HUBER": nn.HuberLoss(delta=delta)}
        self.criterion = criterion_map[criterion_type]

        # Target-guided pooling modules
        target_map = {
            "MEAN": MaskedMeanPooling(),
            "ATTN": MaskedAttentionPooling(hidden_dim=hidden_size),
        }
        self.target_pooler = target_map[target_type]
        self.source_pooler = TargetGuidedAttentionPooling(
            hidden_dim=hidden_size, proj_dim=proj_dim, dropout=dropout
        )
        self.context_pooler = TargetGuidedAttentionPooling(
            hidden_dim=hidden_size, proj_dim=proj_dim, dropout=dropout
        )
        self.clue_pooler = TargetGuidedAttentionPooling(
            hidden_dim=hidden_size, proj_dim=proj_dim, dropout=dropout
        )

        # Select head type based on the specified type
        num_fields = 4
        head_map = {
            "LINEAR": FusionLinearHead(
                num_fields=num_fields, hidden_dim=hidden_size, dropout=dropout
            ),
            "MLP": FusionMLPHead(
                num_fields=num_fields, hidden_dim=hidden_size, dropout=dropout
            ),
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

        # Pool target token embeddings using the target mask
        last_hidden_state = outputs.last_hidden_state
        target_mask = input_dicts["target_mask"]
        target_emb = self.target_pooler(last_hidden_state, target_mask)

        # Pool source-specific token representations
        source_mask = input_dicts["source_mask"]
        source_emb = self.source_pooler(target_emb, last_hidden_state, source_mask)

        # Pool context-related token representations
        context_mask = input_dicts["context_mask"]
        context_emb = self.context_pooler(target_emb, last_hidden_state, context_mask)

        # Pool clue-relevant token representations
        clue_mask = input_dicts["clue_mask"]
        clue_emb = self.clue_pooler(target_emb, last_hidden_state, clue_mask)

        # Concatenate target and field-specific representation
        fused_emb = torch.cat([target_emb, source_emb, context_emb, clue_emb], dim=-1)

        # Compute task-specific logits
        logits = self.head(fused_emb).squeeze(-1)
        labels = input_dicts["labels"].squeeze(-1)

        # Compute regression loss when labels are available
        loss = self.criterion(logits.float(), labels.float())

        return {"logits": logits, "loss": loss}


# Field-aware model with independent pooling and gated fusion for regression
class FAGTaskModel(nn.Module):
    def __init__(
        self,
        encoder,
        criterion_type,
        delta,
        pooling_type,
        fusion_type,
        head_type,
        r,
        dropout,
    ):
        super(FAGTaskModel, self).__init__()

        self.encoder = encoder
        hidden_size = self.encoder.config.hidden_size

        # Select criterion function based on the specified type
        criterion_map = {"MSE": nn.MSELoss(), "HUBER": nn.HuberLoss(delta=delta)}
        self.criterion = criterion_map[criterion_type]

        # Field-wise pooling modules
        if pooling_type == "MEAN":
            self.source_pooler = MaskedMeanPooling()
            self.context_pooler = MaskedMeanPooling()
            self.clue_pooler = MaskedMeanPooling()
            self.target_pooler = MaskedMeanPooling()
        elif pooling_type == "ATTN":
            self.source_pooler = MaskedAttentionPooling(hidden_dim=hidden_size)
            self.context_pooler = MaskedAttentionPooling(hidden_dim=hidden_size)
            self.clue_pooler = MaskedAttentionPooling(hidden_dim=hidden_size)
            self.target_pooler = MaskedAttentionPooling(hidden_dim=hidden_size)

        # Select fusion module based on the specified type
        fusion_map = {
            "GF": GatedFieldFusion(hidden_dim=hidden_size),
            "TAF": TargetAwareFieldFusion(hidden_dim=hidden_size),
        }
        self.fusion = fusion_map[fusion_type]

        # Select head type based on the specified type
        head_map = {
            "LINEAR": LinearHead(hidden_dim=hidden_size),
            "MLP": MLPHead(hidden_dim=hidden_size, r=r, dropout=dropout),
        }
        self.head = head_map[head_type]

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

        # Extract the last hidden states from the encoder outputs
        last_hidden_state = outputs.last_hidden_state

        # Pool source-specific token representations
        source_mask = input_dicts["source_mask"]
        source_emb = self.source_pooler(last_hidden_state, source_mask)

        # Pool context-related token representations
        context_mask = input_dicts["context_mask"]
        context_emb = self.context_pooler(last_hidden_state, context_mask)

        # Pool clue-relevant token representations
        clue_mask = input_dicts["clue_mask"]
        clue_emb = self.clue_pooler(last_hidden_state, clue_mask)

        # Pool target token embeddings using the target mask
        target_mask = input_dicts["target_mask"]
        target_emb = self.target_pooler(last_hidden_state, target_mask)

        # Stack field embeddings into a field-wise tensor
        fields_emb = torch.stack([target_emb, source_emb, context_emb, clue_emb], dim=1)

        # Apply target-aware fusion to obtain a single fused representation
        fused_emb = self.fusion(fields_emb, target_emb)

        # Compute task-specific logits
        logits = self.head(fused_emb).squeeze(-1)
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
def get_base_encoder_model(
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


# Load the Encoder moel with a TGAP-based task head
def get_tgap_encoder_model(
    encoder, criterion_type, delta, target_type, proj_dim, head_type, dropout
):
    # Build the TGAP-based task-specific model on top of the Encoder-only Model
    tgap_task_model = TGAPTaskModel(
        encoder=encoder,
        criterion_type=criterion_type,
        delta=delta,
        target_type=target_type,
        proj_dim=proj_dim,
        head_type=head_type,
        dropout=dropout,
    )

    return tgap_task_model


# Load the Encoder moel with a TGAP-based task head
def get_fag_encoder_model(
    encoder, criterion_type, delta, pooling_type, fusion_type, head_type, r, dropout
):
    # Build the TGAP-based task-specific model on top of the Encoder-only Model
    fag_task_model = FAGTaskModel(
        encoder=encoder,
        criterion_type=criterion_type,
        delta=delta,
        pooling_type=pooling_type,
        fusion_type=fusion_type,
        head_type=head_type,
        r=r,
        dropout=dropout,
    )

    return fag_task_model
