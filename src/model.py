import math
import torch
import torch.nn as nn

from .attention import AnomalyAttention


# ============================================================
# 1. Data Embedding
# ============================================================

class DataEmbedding(nn.Module):

    def __init__(self, in_channels, d_model, max_len=5000):
        super().__init__()

        # Temporal convolution
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False
        )

        # Weight initialization
        nn.init.kaiming_normal_(
            self.conv.weight,
            mode="fan_in",
            nonlinearity="leaky_relu"
        )

        # Sinusoidal positional encoding
        pe = torch.zeros(max_len, d_model)

        position = torch.arange(
            max_len,
            dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        angles = position * div_term

        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)[:, :d_model // 2]

        # Shape: (1, max_len, d_model)
        pe = pe.unsqueeze(0)

        # Fixed positional encoding
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):

        # Input shape: (B, T, C)
        B, T, C = x.shape

        if T > self.pe.size(1):
            raise ValueError("Sequence length exceeds max_len")

        # Conv1d expects (B, C, T)
        x = x.transpose(1, 2)

        # Shape: (B, d_model, T)
        x = self.conv(x)

        # Shape: (B, T, d_model)
        x = x.transpose(1, 2)

        # Add positional encoding
        x = x + self.pe[:, :T, :].to(dtype=x.dtype)

        return x


# ============================================================
# 2. Transformer Encoder Block
# ============================================================

class EncoderBlock(nn.Module):

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()

        # Anomaly Attention
        self.attention = AnomalyAttention(
            d_model=d_model,
            n_heads=n_heads
        )

        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):

        # Anomaly Attention
        out, S, P, sigma = self.attention(x)

        # Residual connection + Post-Norm
        x = self.norm1(x + out)

        # Feed-forward + Residual connection + Post-Norm
        x = self.norm2(x + self.ffn(x))

        return x, S, P, sigma


# ============================================================
# 3. Anomaly Transformer
# ============================================================

class AnomalyTransformer(nn.Module):

    def __init__(
        self,
        in_channels=38,
        d_model=512,
        n_heads=8,
        d_ff=512,
        n_layers=3,
        max_len=5000
    ):
        super().__init__()

        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads"
            )

        if n_layers < 1:
            raise ValueError(
                "At least one encoder layer is required"
            )

        # Input embedding
        self.embedding = DataEmbedding(
            in_channels=in_channels,
            d_model=d_model,
            max_len=max_len
        )

        # Stack of Transformer encoder blocks
        self.blocks = nn.ModuleList([
            EncoderBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff
            )
            for _ in range(n_layers)
        ])

        # Final Layer Normalization
        self.norm = nn.LayerNorm(d_model)

        # Reconstruction projection
        self.projection = nn.Linear(
            d_model,
            in_channels
        )

    def forward(self, x):

        # Input shape: (B, T, C)

        # Embedding
        x = self.embedding(x)

        # Shape: (B, T, d_model)

        # Store attention distributions from all layers
        series = []
        priors = []
        sigmas = []

        # Transformer encoder
        for block in self.blocks:

            x, S, P, sigma = block(x)

            series.append(S)
            priors.append(P)
            sigmas.append(sigma)

        # Final normalization
        x = self.norm(x)

        # Reconstruction
        x_hat = self.projection(x)

        # Output shape: (B, T, C)

        return x_hat, series, priors, sigmas


# ============================================================
# 4. Model Testing
# ============================================================

if __name__ == "__main__":

    torch.manual_seed(42)

    # Model configuration
    model = AnomalyTransformer(
        in_channels=38,
        d_model=512,
        n_heads=8,
        d_ff=512,
        n_layers=3
    )

    # Random input batch
    x = torch.randn(2, 100, 38)

    # Forward pass
    x_hat, series, priors, sigmas = model(x)

    # Print dimensions
    print("Input shape:", x.shape)
    print("Reconstruction shape:", x_hat.shape)

    print("Number of encoder layers:", len(series))

    print("Series Association shape:", series[0].shape)
    print("Prior Association shape:", priors[0].shape)
    print("Sigma shape:", sigmas[0].shape)

    # Count trainable parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Trainable parameters: {total_params:,}")

    # Check reconstruction
    assert x_hat.shape == x.shape
    assert torch.isfinite(x_hat).all()

    # Check number of layers
    assert len(series) == 3
    assert len(priors) == 3
    assert len(sigmas) == 3

    # Check attention distributions
    for S, P, sigma in zip(series, priors, sigmas):

        assert S.shape == (2, 8, 100, 100)
        assert P.shape == (2, 8, 100, 100)
        assert sigma.shape == (2, 8, 100, 1)

        assert (sigma > 0).all()

        # Each row must sum to 1
        assert torch.allclose(
            S.sum(dim=-1),
            torch.ones_like(S.sum(dim=-1)),
            atol=1e-5
        )

        assert torch.allclose(
            P.sum(dim=-1),
            torch.ones_like(P.sum(dim=-1)),
            atol=1e-5
        )

    # Test reconstruction gradients
    loss = (x_hat - x).square().mean()

    loss.backward()

    assert model.projection.weight.grad is not None

    # Reconstruction alone does not train sigma
    for block in model.blocks:
        assert block.attention.sigma_proj.weight.grad is None

    # Test Gaussian prior gradients
    model.zero_grad(set_to_none=True)

    _, _, priors, _ = model(x)

    probe = sum(
        P.diagonal(dim1=-2, dim2=-1).mean()
        for P in priors
    )

    probe.backward()

    for block in model.blocks:

        grad = block.attention.sigma_proj.weight.grad

        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0

    print("All tests passed successfully!")