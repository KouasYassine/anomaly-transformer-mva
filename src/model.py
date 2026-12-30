import math
import torch
import torch.nn as nn

from .attention import AnomalyAttention
class EncoderBlock(nn.Module):

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()

        self.attention = AnomalyAttention(d_model, n_heads)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):

        out, S, P, sigma = self.attention(x)

        x = self.norm1(x + out)

        x = self.norm2(x + self.ffn(x))

        return x, S, P, sigma
        self.conv = nn.Conv1d(
        in_channels=38,
        out_channels=512,
        kernel_size=3,
        padding=1,
        padding_mode="circular",
        bias=False
    )