"""
Architecture Version 2: Schema-Conditioned Transformer for SQL.
Dual-stream sequence modeling with segment embeddings (schema vs query stream), RMSNorm, SwiGLU, RoPE, and QK-Norm.
"""

import math
import sys
from pathlib import Path
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message=".*flash attention.*")
warnings.filterwarnings("ignore", message=".*scaled_dot_product_attention.*")

src_dir = str(Path(__file__).resolve().parent.parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from config import SQL_SLMConfig_v2, SQLModelConfig
from v1.model_v1 import RMSNorm, SwiGLU, RotaryEmbedding, apply_rotary_pos_emb

# Backward compatibility alias
SQL_SLMConfig = SQL_SLMConfig_v2


class CausalSelfAttention_v2(nn.Module):
    def __init__(self, config: SQL_SLMConfig_v2):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.config = config
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.n_embd = config.n_embd

        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        self.q_norm = RMSNorm(self.head_dim) if config.use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if config.use_qk_norm else nn.Identity()

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=config.max_seq_len)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, C = x.size()

        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        past_len = kv_cache[0].size(2) if kv_cache is not None else 0
        cos, sin = self.rope(v, seq_len=T, offset=past_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k = torch.cat((kv_cache[0], k), dim=2)
            v = torch.cat((kv_cache[1], v), dim=2)

        next_cache = (k, v) if use_cache else None

        is_causal = (kv_cache is None) and (T > 1)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.config.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(y), next_cache


class TransformerBlock_v2(nn.Module):
    def __init__(self, config: SQL_SLMConfig_v2):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention_v2(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = SwiGLU(config.n_embd)
        self.drop = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, next_cache = self.attn(self.ln_1(x), kv_cache=kv_cache, use_cache=use_cache)
        x = x + self.drop(attn_out)
        x = x + self.drop(self.mlp(self.ln_2(x)))
        return x, next_cache


class SQL_SLM_v2(nn.Module):
    """
    Architecture Version 2: Schema-Conditioned Transformer for SQL SLM.
    Dual-stream architecture conditioned on database schema segment embeddings (0: schema, 1: query).
    """

    def __init__(self, config: SQL_SLMConfig_v2):
        super().__init__()
        self.config = config
        self.version = 2

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.depth_emb = nn.Embedding(config.max_depth, config.n_embd) if config.use_depth_node else None
        self.segment_emb = nn.Embedding(config.n_segments, config.n_embd) if config.use_segment_emb else None

        self.blocks = nn.ModuleList([
            TransformerBlock_v2(config) for _ in range(config.n_layer)
        ])

        self.norm_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.depth_head = nn.Linear(config.n_embd, config.max_depth, bias=False)

        # Weight tying
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        token_ids: torch.Tensor,
        depth_ids: Optional[torch.Tensor] = None,
        segment_ids: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        B, T = token_ids.size()
        x = self.tok_emb(token_ids)

        if self.config.use_depth_node and depth_ids is not None and self.depth_emb is not None:
            depth_clamped = torch.clamp(depth_ids, 0, self.config.max_depth - 1)
            x = x + self.depth_emb(depth_clamped)

        if self.config.use_segment_emb and segment_ids is not None and self.segment_emb is not None:
            seg_clamped = torch.clamp(segment_ids, 0, self.config.n_segments - 1)
            x = x + self.segment_emb(seg_clamped)

        new_caches = [] if use_cache else None
        for idx, block in enumerate(self.blocks):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            x, next_cache = block(x, kv_cache=layer_cache, use_cache=use_cache)
            if use_cache:
                new_caches.append(next_cache)

        x = self.norm_f(x)
        logits = self.lm_head(x)
        depth_logits = self.depth_head(x)

        return logits, depth_logits, new_caches
