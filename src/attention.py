import torch
import torch.nn as nn
import math


class AnomalyAttention(nn.Module):

    def __init__(self, d_model=512, n_heads=8):
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.sigma_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):

        B, T, D = x.shape

     
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        
        Q = Q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        S = torch.softmax(scores, dim=-1)

  
        positions = torch.arange(T, device=x.device)
        distances = (positions[:, None] - positions[None, :]).square()

        sigma = self.sigma_proj(x)
        sigma = sigma.transpose(1, 2).unsqueeze(-1)
        sigma = 3 ** (torch.sigmoid(5 * sigma) + 1e-5) - 1

        P = torch.softmax(
            -distances / (2 * sigma.square()),
            dim=-1
        )

        output = S @ V
        output = output.transpose(1, 2).reshape(B, T, D)
        output = self.out_proj(output)

        return output, S, P, sigma
if __name__ == "__main__":

    attention = AnomalyAttention(d_model=512, n_heads=8)

    x = torch.randn(32, 100, 512)

    output, S, P, sigma = attention(x)

    print("Output :", output.shape)
    print("Series Association :", S.shape)
    print("Prior Association :", P.shape)
    print("Sigma :", sigma.shape)