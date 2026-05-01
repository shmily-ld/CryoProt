# models/transformer.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class GQAAttention(nn.Module):
    def __init__(self, dim, num_heads, num_kv_heads):
        super().__init__()
        assert dim % num_heads == 0

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, self.head_dim * num_kv_heads)
        self.v_proj = nn.Linear(dim, self.head_dim * num_kv_heads)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        B, L, D = x.shape

        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, L, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, L, self.num_kv_heads, self.head_dim)

        repeat = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(repeat, dim=2)
        v = v.repeat_interleave(repeat, dim=2)

        attn = torch.einsum("blhd,bshd->bhls", q, k) / (self.head_dim ** 0.5)

        if mask is not None:
            attn = attn.masked_fill(mask[:, None, None, :] == 0, -1e9)

        attn = F.softmax(attn, dim=-1)
        out = torch.einsum("bhls,bshd->blhd", attn, v)
        return self.out_proj(out.reshape(B, L, D))

class MLAAttention(nn.Module):
    def __init__(self, dim, num_heads, latent_dim=128):
        super().__init__()
        assert dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # KV latent compression
        self.kv_down = nn.Linear(dim, latent_dim, bias=False)
        self.k_up = nn.Linear(latent_dim, num_heads * self.head_dim, bias=False)
        self.v_up = nn.Linear(latent_dim, num_heads * self.head_dim, bias=False)

        # Q latent compression
        self.q_down = nn.Linear(dim, latent_dim, bias=False)
        self.q_up = nn.Linear(latent_dim, num_heads * self.head_dim, bias=False)

        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, mask=None):
        """
        x: [B, L, D] 
        """
        B, L, D = x.shape

        # latent
        c_kv = self.kv_down(x)   # [B, L, dc]
        c_q  = self.q_down(x)

        # decode
        k = self.k_up(c_kv).view(B, L, self.num_heads, self.head_dim)
        v = self.v_up(c_kv).view(B, L, self.num_heads, self.head_dim)
        q = self.q_up(c_q ).view(B, L, self.num_heads, self.head_dim)

        # attention
        attn = torch.einsum("blhd,bshd->bhls", q, k)
        attn = attn / (self.head_dim ** 0.5)

        if mask is not None:
            attn = attn.masked_fill(mask[:, None, None, :] == 0, -1e9)

        attn = attn.softmax(dim=-1)
        out = torch.einsum("bhls,bshd->blhd", attn, v)

        return self.out_proj(out.reshape(B, L, D))


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, num_kv_heads, ffn_dim, dropout):
        super().__init__()
        # self.attn = GQAAttention(dim, num_heads, num_kv_heads)
        self.attn = MLAAttention(dim, num_heads, latent_dim=128)
        self.norm1 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.dropout(self.attn(self.norm1(x), mask))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, dim, num_layers, num_heads, num_kv_heads, ffn_dim, dropout):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(dim, num_heads, num_kv_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)
