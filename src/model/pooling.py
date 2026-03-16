import torch
import torch.nn as nn
import torch.nn.functional as F


# Extract the [CLS] token representation
class CLSPooling(nn.Module):
    # Dummy initializer
    def __init__(self):
        super(CLSPooling, self).__init__()

    def forward(self, hidden_state, attention_mask=None):
        return hidden_state[:, 0, :]


# Extract the hidden representation of the last non-padded token
class LastTokenPooling(nn.Module):
    # Dummy initailzer
    def __init__(self):
        super(LastTokenPooling, self).__init__()

    def forward(self, hidden_state, attention_mask=None):
        if attention_mask is None:
            return hidden_state[:, -1, :]

        # Select the last non-padded token per sequence
        seq_len_idx = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(hidden_state.size(0), device=hidden_state.device)
        last_token = hidden_state[batch_idx, seq_len_idx, :]

        return last_token


# Computes the mean-pooled embedding of hidden state
class MeanPooling(nn.Module):
    # Dummy initializer
    def __init__(self):
        super(MeanPooling, self).__init__()

    def forward(self, hidden_state, attention_mask=None):
        if attention_mask is None:
            return hidden_state.mean(dim=1)

        # Expand mask for broadcasting
        mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)

        # Sum of valid token embeddings
        masked_sum = (hidden_state * mask).sum(dim=1)

        # Count of valid tokens
        valid_token_count = mask.sum(dim=1).clamp_min(1e-6)

        # Divide summed vectors by valid token count
        mean_pooled = masked_sum / valid_token_count

        return mean_pooled


# Apply attention-based pooling over sequence representations
class AttentionPooling(nn.Module):
    # Initializer
    def __init__(self, hidden_dim):
        super(AttentionPooling, self).__init__()

        self.attn_score_fc = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_state, attention_mask=None):
        # Compute attention scores for each token
        attn_logits = self.attn_score_fc(hidden_state).squeeze(-1)

        # Apply attention mask to ignore padding tokens
        masked_attn_logits = attn_logits.float()
        if attention_mask is not None:
            attention_mask = attention_mask.bool()
            masked_attn_logits = masked_attn_logits.masked_fill(
                ~attention_mask, float("-inf")
            )

        # Softmax over sequence length
        weights = F.softmax(masked_attn_logits, dim=1)

        # Cast back to hidden state dtype
        weights = weights.to(hidden_state.dtype)

        # Compute attention-weighted sum of hidden states
        attn_pooled = torch.einsum("bl,blh->bh", weights, hidden_state)

        return attn_pooled


#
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

    def forward(self):
        pass
