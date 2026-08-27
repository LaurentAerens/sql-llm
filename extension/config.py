"""
Model configuration definitions for SQL extension.
"""

from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, Tuple, List, Union
import json
from pathlib import Path


@dataclass
class SQLModelConfig:
    vocab_size: int = 320
    max_seq_len: int = 512
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    max_depth: int = 32
    dropout: float = 0.0
    use_depth_node: bool = True
    use_rope: bool = True
    use_swiglu: bool = True
    use_qk_norm: bool = True
    version: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]):
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class SQL_SLMConfig_v1(SQLModelConfig):
    version: int = 1


@dataclass
class SQL_SLMConfig_v2(SQLModelConfig):
    n_segments: int = 2
    use_segment_emb: bool = True
    version: int = 2


MODEL_PRESETS = {
    "tiny": {"n_layer": 2, "n_head": 2, "n_embd": 32},
    "small": {"n_layer": 4, "n_head": 4, "n_embd": 64},
    "medium": {"n_layer": 6, "n_head": 8, "n_embd": 256},
    "large": {"n_layer": 8, "n_head": 12, "n_embd": 384},
    "deep": {"n_layer": 12, "n_head": 8, "n_embd": 256},
    "wide": {"n_layer": 6, "n_head": 16, "n_embd": 512},
}

