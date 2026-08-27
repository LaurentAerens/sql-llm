"""
Model Architecture & AutoModel loader for SQL VS Code Extension.
"""

import math
from typing import Optional, Tuple, List, Union, Dict, Any
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import SQL_SLMConfig_v1, SQL_SLMConfig_v2, SQLModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(2 * (4 * dim) / 3)
            hidden_dim = ((hidden_dim + 7) // 8) * 8
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    d = q.shape[-1]
    q1, q2 = q[..., : d // 2], q[..., d // 2 :]
    k1, k2 = k[..., : d // 2], k[..., d // 2 :]
    rotated_q = torch.cat((-q2, q1), dim=-1)
    rotated_k = torch.cat((-k2, k1), dim=-1)
    return (q * cos) + (rotated_q * sin), (k * cos) + (rotated_k * sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len + offset > self.cos_cached.size(0):
            self._build_cache(seq_len + offset + 256)
        cos = self.cos_cached[offset : offset + seq_len, :].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[offset : offset + seq_len, :].unsqueeze(0).unsqueeze(0)
        return cos, sin


class CausalSelfAttention(nn.Module):
    def __init__(self, config: SQLModelConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.config = config
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=config.max_seq_len)

    def forward(self, x: torch.Tensor, kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, use_cache: bool = False):
        B, T, C = x.size()
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q, k = self.q_norm(q), self.k_norm(k)
        past_len = kv_cache[0].size(2) if kv_cache is not None else 0
        cos, sin = self.rope(v, seq_len=T, offset=past_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k = torch.cat((kv_cache[0], k), dim=2)
            v = torch.cat((kv_cache[1], v), dim=2)

        next_cache = (k, v) if use_cache else None
        is_causal = (kv_cache is None) and (T > 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(y), next_cache


class TransformerBlock(nn.Module):
    def __init__(self, config: SQLModelConfig):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = SwiGLU(config.n_embd)

    def forward(self, x: torch.Tensor, kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, use_cache: bool = False):
        attn_out, next_cache = self.attn(self.ln_1(x), kv_cache=kv_cache, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, next_cache


class SQL_SLM_v1(nn.Module):
    def __init__(self, config: SQL_SLMConfig_v1):
        super().__init__()
        self.config = config
        self.version = 1
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.depth_emb = nn.Embedding(config.max_depth, config.n_embd)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.norm_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.depth_head = nn.Linear(config.n_embd, config.max_depth, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, token_ids: torch.Tensor, depth_ids: Optional[torch.Tensor] = None, segment_ids: Optional[torch.Tensor] = None, kv_caches=None, use_cache=False):
        B, T = token_ids.size()
        x = self.tok_emb(token_ids)
        if depth_ids is not None:
            x = x + self.depth_emb(torch.clamp(depth_ids, 0, self.config.max_depth - 1))

        new_caches = [] if use_cache else None
        for idx, block in enumerate(self.blocks):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            x, next_cache = block(x, kv_cache=layer_cache, use_cache=use_cache)
            if use_cache:
                new_caches.append(next_cache)

        x = self.norm_f(x)
        return self.lm_head(x), self.depth_head(x), new_caches


class SQL_SLM_v2(nn.Module):
    def __init__(self, config: SQL_SLMConfig_v2):
        super().__init__()
        self.config = config
        self.version = 2
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.depth_emb = nn.Embedding(config.max_depth, config.n_embd)
        self.segment_emb = nn.Embedding(config.n_segments, config.n_embd)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.norm_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.depth_head = nn.Linear(config.n_embd, config.max_depth, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, token_ids: torch.Tensor, depth_ids: Optional[torch.Tensor] = None, segment_ids: Optional[torch.Tensor] = None, kv_caches=None, use_cache=False):
        B, T = token_ids.size()
        x = self.tok_emb(token_ids)
        if depth_ids is not None:
            x = x + self.depth_emb(torch.clamp(depth_ids, 0, self.config.max_depth - 1))
        if segment_ids is not None:
            x = x + self.segment_emb(torch.clamp(segment_ids, 0, self.config.n_segments - 1))

        new_caches = [] if use_cache else None
        for idx, block in enumerate(self.blocks):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            x, next_cache = block(x, kv_cache=layer_cache, use_cache=use_cache)
            if use_cache:
                new_caches.append(next_cache)

        x = self.norm_f(x)
        return self.lm_head(x), self.depth_head(x), new_caches


class AutoModel:
    @staticmethod
    def from_checkpoint(checkpoint_path: Union[str, Path], device: Optional[torch.device] = None) -> Tuple[nn.Module, Any, int]:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        path = Path(checkpoint_path)
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        config_raw = checkpoint.get("config")
        saved_args = checkpoint.get("args", {})

        version = 2 if (checkpoint.get("model_version") == 2 or any("segment_emb" in k for k in state_dict.keys())) else 1
        vocab_size = checkpoint.get("vocab_size", getattr(config_raw, "vocab_size", 320))
        seq_len = getattr(config_raw, "max_seq_len", saved_args.get("seq_len", 512))
        n_layer = getattr(config_raw, "n_layer", saved_args.get("n_layer", 4))
        n_head = getattr(config_raw, "n_head", saved_args.get("n_head", 4))
        n_embd = getattr(config_raw, "n_embd", saved_args.get("n_embd", 64))

        if version == 2:
            config = SQL_SLMConfig_v2(vocab_size=vocab_size, max_seq_len=seq_len, n_layer=n_layer, n_head=n_head, n_embd=n_embd, version=2)
            model = SQL_SLM_v2(config).to(device)
        else:
            config = SQL_SLMConfig_v1(vocab_size=vocab_size, max_seq_len=seq_len, n_layer=n_layer, n_head=n_head, n_embd=n_embd, version=1)
            model = SQL_SLM_v1(config).to(device)

        model.load_state_dict(state_dict, strict=False)
        model.eval()
        return model, config, version

