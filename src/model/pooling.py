import torch
import torch.nn as nn
import torch.nn.functional as F

import math


# Extract the [CLS] token representation
class CLSPooling(nn.Module):
    # Dummy initializer
    def __init__(self):
        super(CLSPooling, self).__init__()

    def forward(self, hidden_states, attention_mask=None):
        return hidden_states[:, 0, :]


# Extract the hidden representation of the last non-padded token
class LastTokenPooling(nn.Module):
    # Dummy initailzer
    def __init__(self):
        super(LastTokenPooling, self).__init__()

    def forward(self, hidden_states, attention_mask=None):
        if attention_mask is None:
            return hidden_states[:, -1, :]

        # Select the last non-padded token per sequence
        seq_len_idx = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        last_token = hidden_states[batch_idx, seq_len_idx, :]

        return last_token


# Computes the mean-pooled embedding of hidden state with attention mask
class MeanPooling(nn.Module):
    # Dummy initializer
    def __init__(self):
        super(MeanPooling, self).__init__()

    def forward(self, hidden_states, attention_mask=None):
        if attention_mask is None:
            return hidden_states.mean(dim=1)

        # Expand mask for broadcasting
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)

        # Sum of valid token embeddings
        masked_sum = (hidden_states * mask).sum(dim=1)

        # Count of valid tokens
        valid_token_count = mask.sum(dim=1).clamp_min(1e-6)

        # Divide summed vectors by valid token count
        mean_pooled = masked_sum / valid_token_count

        return mean_pooled


# Computes the mean-pooled embedding of hidden state with specific mask
class MaskedMeanPooling(nn.Module):
    # Dummy initializer
    def __init__(self):
        super(MaskedMeanPooling, self).__init__()

    def forward(self, hidden_states, field_mask=None):
        if field_mask is None:
            return hidden_states.mean(dim=1)

        # Expand mask for broadcasting
        field_mask = field_mask.unsqueeze(-1).to(hidden_states.dtype)

        # Sum of valid token embeddings
        masked_sum = (hidden_states * field_mask).sum(dim=1)

        # Count of valid tokens
        valid_token_count = field_mask.sum(dim=1).clamp_min(1e-6)

        # Divide summed vectors by valid token count
        masked_mean_pooled = masked_sum / valid_token_count

        return masked_mean_pooled


# Apply attention-based pooling over sequence representations with attention mask
class AttentionPooling(nn.Module):
    # Initializer
    def __init__(self, hidden_dim):
        super(AttentionPooling, self).__init__()

        self.attn_score_fc = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_states, attention_mask=None):
        # Compute attention scores for each token
        attn_scores = self.attn_score_fc(hidden_states).squeeze(-1)

        # Apply attention mask to ignore padding tokens
        masked_attn_scores = attn_scores
        if attention_mask is not None:
            attention_mask = attention_mask.bool()
            masked_attn_scores = masked_attn_scores.masked_fill(
                ~attention_mask, float("-inf")
            )

        # Softmax over sequence length
        attn_weights = F.softmax(masked_attn_scores, dim=1)

        # Cast back to hidden state dtype
        attn_weights = attn_weights.to(hidden_states.dtype)

        # Compute attention-weighted sum of hidden states
        attn_pooled = torch.einsum("bl,bld->bd", attn_weights, hidden_states)

        return attn_pooled


# Apply attention-based pooling over sequence representations with specific mask
class MaskedAttentionPooling(nn.Module):
    # Initializer
    def __init__(self, hidden_dim):
        super(MaskedAttentionPooling, self).__init__()

        self.attn_score_fc = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_states, field_mask=None):
        # Compute attention scores for each token
        attn_scores = self.attn_score_fc(hidden_states).squeeze(-1)

        # Apply mask to ignore specific tokens
        masked_attn_scores = attn_scores
        if field_mask is not None:
            field_mask = field_mask.bool()
            masked_attn_scores = masked_attn_scores.masked_fill(
                ~field_mask, float("-inf")
            )

        # Softmax over sequence length
        attn_weights = F.softmax(masked_attn_scores, dim=1)

        # Cast back to hidden state dtype
        attn_weights = attn_weights.to(hidden_states.dtype)

        # Compute attention_weighted sum of hidden states
        masked_attn_pooled = torch.einsum("bl,bld->bd", attn_weights, hidden_states)

        return masked_attn_pooled


# Target-guided attention pooling using target embedding as query
class TargetGuidedAttentionPooling(nn.Module):
    # Initializer
    def __init__(self, hidden_dim, proj_dim, dropout):
        super(TargetGuidedAttentionPooling, self).__init__()

        # Dimension used for attention projections
        self.proj_dim = proj_dim

        # Linear projections for query, key, and value
        self.q_proj = nn.Linear(hidden_dim, self.proj_dim)
        self.k_proj = nn.Linear(hidden_dim, self.proj_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

        # Dropout applied to attention weights
        self.dropout = nn.Dropout(dropout)

    def forward(self, target_emb, hidden_states, field_mask=None):
        # Project target embedding into query space
        query = self.q_proj(target_emb).unsqueeze(1)

        # Project sequence representations into key/value space
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)

        # Compute scaled dot-product attention scores
        attn_scores = torch.matmul(query, key.transpose(1, 2))
        attn_scores = attn_scores / math.sqrt(self.proj_dim)

        # Apply mask to ignore specific tokens
        masked_attn_scores = attn_scores
        if field_mask is not None:
            field_mask = field_mask.unsqueeze(1).bool()
            masked_attn_scores = masked_attn_scores.masked_fill(
                ~field_mask, float("-inf")
            )

        # Softmax over sequence length
        attn_weights = F.softmax(masked_attn_scores, dim=-1)

        # Compute weighted sum of value vectors based on attention weights
        tgt_attn_pooled = torch.einsum("bql,bld->bqd", attn_weights, value).squeeze(1)

        return tgt_attn_pooled
