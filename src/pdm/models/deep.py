"""Deep sequence regressors for RUL.

All models map a window of shape ``(batch, window, n_features)`` to one scalar per
window: the RUL divided by the cap, so targets live in ``[0, 1]``. Every model
contains dropout, which enables Monte Carlo dropout at inference time.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LSTMRegressor(nn.Module):
    """Stacked LSTM; the last hidden state feeds a small MLP head."""

    def __init__(
        self, n_features: int, window: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2
    ) -> None:
        super().__init__()
        del window  # sequence length is not needed by a recurrent model
        self.lstm = nn.LSTM(
            n_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class AttentionLSTMRegressor(nn.Module):
    """LSTM whose hidden states are pooled by additive (Bahdanau-style) attention."""

    def __init__(
        self, n_features: int, window: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2
    ) -> None:
        super().__init__()
        del window
        self.lstm = nn.LSTM(
            n_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.score = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return torch.softmax(self.score(out).squeeze(-1), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        weights = torch.softmax(self.score(out).squeeze(-1), dim=1)
        pooled = (weights.unsqueeze(-1) * out).sum(dim=1)
        return self.head(pooled).squeeze(-1)


class CNN1DRegressor(nn.Module):
    """Temporal convolutions over the window, in the spirit of Li et al. (2018)."""

    def __init__(
        self,
        n_features: int,
        window: int,
        channels: int = 32,
        kernel: int = 5,
        dropout: float = 0.2,
        hidden: int = 64,
    ) -> None:
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel, padding=pad),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=pad),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=pad),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * window, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x.transpose(1, 2))).squeeze(-1)


class TransformerRegressor(nn.Module):
    """Small Transformer encoder with learned positional embeddings and mean pooling."""

    def __init__(
        self,
        n_features: int,
        window: int,
        d_model: int = 32,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, window, d_model) / math.sqrt(d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.proj(x) + self.pos[:, : x.shape[1]])
        return self.head(h.mean(dim=1)).squeeze(-1)


DEEP_MODELS: dict[str, type[nn.Module]] = {
    "lstm": LSTMRegressor,
    "attn_lstm": AttentionLSTMRegressor,
    "cnn": CNN1DRegressor,
    "transformer": TransformerRegressor,
}


def build_deep_model(name: str, n_features: int, window: int, **params: object) -> nn.Module:
    """Instantiate a deep model by name."""
    try:
        cls = DEEP_MODELS[name]
    except KeyError as err:
        raise ValueError(f"Unknown deep model {name!r}; expected {list(DEEP_MODELS)}") from err
    return cls(n_features=n_features, window=window, **params)
