import torch
import torch.nn as nn
import torch.nn.functional as F


# Simple linear project head with LayerNorm
class LinearHead(nn.Module):
    # Initializer
    def __init__(self, hidden_dim):
        super(LinearHead, self).__init__()

        self.norm = nn.LayerNorm(hidden_dim)
        self.linear = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.norm(x)
        return self.linear(x)


# MLP head with LayerNorm and GELU activation
class MLPHead(nn.Module):
    # Initializer
    def __init__(self, hidden_dim, r, dropout):
        super(MLPHead, self).__init__()

        reduced_dim = hidden_dim // r
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, reduced_dim)
        self.fc2 = nn.Linear(reduced_dim, 1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        return self.fc2(x)


# Linear-based fusion head that concatenated field representations
class FusionLinearHead(nn.Module):
    # Initializer
    def __init__(self, num_fields, hidden_dim, dropout):
        super(FusionLinearHead, self).__init__()

        fusion_dim = num_fields * hidden_dim
        self.norm = nn.LayerNorm(fusion_dim)
        self.fc1 = nn.Linear(fusion_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        return self.fc2(x)


# MLP-based fusion head that concatenated field representations
class FusionMLPHead(nn.Module):
    # Initializer
    def __init__(self, num_fields, hidden_dim, dropout):
        super(FusionMLPHead, self).__init__()

        fusion_dim = num_fields * hidden_dim
        self.norm = nn.LayerNorm(fusion_dim)
        self.fc1 = nn.Linear(fusion_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.activation(x)
        x = self.dropout(x)
        return self.out(x)


# Module for weighting and fusing field embeddings
class GatedFieldFusion(nn.Module):
    # Initializer
    def __init__(self, hidden_dim):
        super(GatedFieldFusion, self).__init__()

        # Gating network to compute importance scores for each field
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    # Forward pass
    def forward(self, field_embs, target_emb=None):
        # (B, N_fields, 1), per-field importance scores
        gated_scores = self.gate(field_embs)

        # Normalize scores across fields to obtain attention weights
        weights = F.softmax(gated_scores, dim=1)

        # Compute weighted sum of field embeddings to obtain fused representation
        fused = (weights * field_embs).sum(dim=1)

        return fused


# Module for target-aware gated fusion of field embeddings conditioned on a target embedding
class TargetAwareFieldFusion(nn.Module):
    # Initializer
    def __init__(self, hidden_dim):
        super(TargetAwareFieldFusion, self).__init__()

        # Gating network to compute importance scores for each field
        bottleneck_dim = hidden_dim // 4
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, 1),
        )

    # Forward pass
    def forward(self, field_embs, target_emb=None):
        # field_embs: (B, N, D), target_emb: (B, D)
        B, N, D = field_embs.shape

        # Expand target to match number of fields
        target_expanded = target_emb.unsqueeze(1).expand(B, N, D)

        # Concatenate field and target embedding
        fused_emb = torch.cat([field_embs, target_expanded], dim=-1)

        # Compute gating scores for each field
        gated_scores = self.gate(fused_emb)

        # Normalize scores into attention weights
        weights = F.softmax(gated_scores, dim=1)

        # Weighted sum of field embeddings
        fused = (weights * field_embs).sum(dim=1)

        # Residual connection with target embedding
        fused = fused + target_emb

        return fused


# Module for fusing field embeddings via learnable global importance weights
class FieldWeightedFusion(nn.Module):
    # Initializer
    def __init__(self, num_fields):
        super(FieldWeightedFusion, self).__init__()

        # Learnable global importance weights for each field
        self.field_weights = nn.Parameter(torch.ones(num_fields))

    # Forward pass
    def forward(self, field_embs, target_emb=None):
        # Convert learnable field weights into a normalized importance distribution
        weights = F.softmax(self.field_weights, dim=0)

        # Apply field-wise importance weights to each embedding
        weighted = field_embs * weights.unsqueeze(0).unsqueeze(-1)

        # Sum the weighted field embeddings across fields
        pooled = weighted.sum(dim=1)

        return pooled


# Module for fusing field embeddings via target-conditioned attention weights
class TargetWeightedFusion(nn.Module):
    # Initializer
    def __init__(self, hidden_dim):
        super(TargetWeightedFusion, self).__init__()

        # Projection layers for attention
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)

        # Scaling factor for stabilizing dot-product attention
        self.scale = hidden_dim**0.5

    # Forward pass
    def forward(self, field_embs, target_emb=None):
        # Project target to query and fields to key space
        query = self.q_proj(target_emb).unsqueeze(1)
        key = self.k_proj(field_embs)

        # Compute scaled-dot product attention scores
        attn_scores = torch.matmul(query, key.transpose(1, 2)) / self.scale

        # Normalize scores into attention weights over fields
        weights = F.softmax(attn_scores, dim=-1)

        # Compute weighted sum of field embeddings
        pooled = torch.matmul(weights, field_embs).squeeze(1)

        return pooled
