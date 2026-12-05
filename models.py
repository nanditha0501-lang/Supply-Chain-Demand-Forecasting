"""LSTM and Temporal Fusion Transformer-style forecasting models."""

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    """Sequence-to-sequence multi-horizon LSTM baseline."""

    def __init__(self, input_size: int, hidden_size: int, horizon: int):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, horizon),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.encoder(inputs)
        return self.head(encoded[:, -1, :])


class TemporalFusionForecaster(nn.Module):
    """Compact TFT-style model with variable selection, gating, and attention.

    It uses observed historical covariates and does not require future covariates.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        horizon: int,
        attention_heads: int = 2,
    ):
        super().__init__()
        if hidden_size % attention_heads:
            raise ValueError("hidden_size must be divisible by attention_heads.")
        self.variable_weights = nn.Linear(input_size, input_size)
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.encoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.attention = nn.MultiheadAttention(
            hidden_size, attention_heads, batch_first=True
        )
        self.gate = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Sigmoid())
        self.output_norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        variable_weights = torch.softmax(self.variable_weights(inputs), dim=-1)
        selected = self.input_projection(inputs * variable_weights)
        encoded, _ = self.encoder(selected)
        context, _ = self.attention(
            encoded[:, -1:, :], encoded, encoded, need_weights=False
        )
        gated = context[:, 0, :] * self.gate(context[:, 0, :])
        return self.head(self.output_norm(gated))
