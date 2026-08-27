import math
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message=".*flash attention.*")
warnings.filterwarnings("ignore", message=".*scaled_dot_product_attention.*")

from v1.model_v1 import RMSNorm, SwiGLU, RotaryEmbedding, apply_rotary_pos_emb

@dataclass
class SQL_SLMConfig_v2:
    vocab_size: int = 320
    max_seq_len: int = 1024
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    max_depth: int = 32
    dropout: float = 0.0
    version: int = 2
    use_depth_node: bool = True
    use_rope: bool = True
    use_swiglu: bool = True
    use_qk_norm: bool = True
    use_segment_emb: bool = True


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

        past_len = kv_cache[0].shape[2] if kv_cache is not None else 0
        cos, sin = self.rope(T, offset=past_len)
        cos, sin = cos.to(q.device), sin.to(q.device)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        new_kv_cache = (k, v) if use_cache else None

        att = F.scaled_dot_product_attention(
            q, k, v, is_causal=(T > 1 and kv_cache is None)
        )
        att = att.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(att), new_kv_cache


class TransformerBlock_v2(nn.Module):
    def __init__(self, config: SQL_SLMConfig_v2):
        super().__init__()
        self.norm1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention_v2(config)
        self.norm2 = RMSNorm(config.n_embd)
        self.ffn = SwiGLU(config.n_embd)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        norm_x = self.norm1(x)
        attn_out, new_cache = self.attn(norm_x, kv_cache=kv_cache, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class SQL_SLM_v2(nn.Module):
    """
    Architecture Version 2: Schema-Conditioned Transformer for SQL Autocompletion.
    Conditioned on active database schema (tables, columns, foreign keys) and structural depths.
    """

    def __init__(self, config: SQL_SLMConfig_v2):
        super().__init__()
        self.config = config
        self.version = 2

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.depth_emb = nn.Embedding(config.max_depth, config.n_embd) if config.use_depth_node else None
        # Segment 0: Schema Context Prefix | Segment 1: SQL Query Stream
        self.segment_emb = nn.Embedding(2, config.n_embd) if config.use_segment_emb else None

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
            seg_clamped = torch.clamp(segment_ids, 0, 1)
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

