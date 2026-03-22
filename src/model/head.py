import torch.nn as nn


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


# Linear-based fusion head that concatenated component representations
class FusionLinearHead(nn.Module):
    # Initializer
    def __init__(self, n_components, hidden_dim, dropout):
        super(FusionLinearHead, self).__init__()

        fusion_dim = n_components * hidden_dim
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


# MLP-based fusion head that concatenated component representations
class FusionMLPHead(nn.Module):
    # Initializer
    def __init__(self, n_components, hidden_dim, dropout):
        super(FusionMLPHead, self).__init__()

        fusion_dim = n_components * hidden_dim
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
