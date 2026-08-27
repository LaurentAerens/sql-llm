"""
AutoModel factory and unified model dispatcher for SQL SLM architectures.
Provides automatic checkpoint inspection, architecture version detection (v1 or v2), and weight loading.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple, List, Union, Dict, Any

import torch
import torch.nn as nn

# Ensure root src is in sys.path
src_dir = str(Path(__file__).resolve().parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from config import (
    SQLModelConfig,
    SQL_SLMConfig_v1,
    SQL_SLMConfig_v2,
    MODEL_PRESETS,
    resolve_preset_dimensions,
    create_config_for_version,
)
from v1.model_v1 import SQL_SLM_v1, RMSNorm, SwiGLU, RotaryEmbedding
from v2.model_v2 import SQL_SLM_v2

# Default alias points to v2 (or v1 as baseline)
SQL_SLM = SQL_SLM_v2
SQL_SLMConfig = SQL_SLMConfig_v2


class AutoModel:
    """
    Factory loader that inspects checkpoint metadata and architecture weights,
    automatically instantiating the correct model class (v1 or v2).
    """

    @staticmethod
    def detect_version(checkpoint: Dict[str, Any], state_dict: Dict[str, torch.Tensor]) -> int:
        """Determines model architecture version from metadata or weight signatures."""
        if "model_version" in checkpoint:
            return int(checkpoint["model_version"])

        cfg = checkpoint.get("config")
        if cfg is not None:
            if hasattr(cfg, "version"):
                return int(cfg.version)
            if isinstance(cfg, dict) and "version" in cfg:
                return int(cfg["version"])

        has_segment_emb = any("segment_emb.weight" in k for k in state_dict.keys())
        if has_segment_emb:
            return 2
        return 1

    @staticmethod
    def from_checkpoint(
        checkpoint_path: Union[str, Path],
        device: Optional[torch.device] = None,
        strict: bool = False,
    ) -> Tuple[nn.Module, SQLModelConfig, int]:
        """
        Loads and initializes the appropriate version of SQL_SLM from a saved checkpoint.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {path}")

        checkpoint = torch.load(path, map_location=device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        config_raw = checkpoint.get("config")
        saved_args = checkpoint.get("args", {})

        version = AutoModel.detect_version(checkpoint, state_dict)

        vocab_size = checkpoint.get("vocab_size", getattr(config_raw, "vocab_size", saved_args.get("vocab_size", 320)))
        seq_len = getattr(config_raw, "max_seq_len", saved_args.get("seq_len", 512))
        n_layer = getattr(config_raw, "n_layer", saved_args.get("n_layer", 4))
        n_head = getattr(config_raw, "n_head", saved_args.get("n_head", 4))
        n_embd = getattr(config_raw, "n_embd", saved_args.get("n_embd", 64))
        max_depth = getattr(config_raw, "max_depth", saved_args.get("max_depth", 32))
        dropout = getattr(config_raw, "dropout", saved_args.get("dropout", 0.0))

        if version == 2:
            if isinstance(config_raw, SQL_SLMConfig_v2):
                config = config_raw
            else:
                config = SQL_SLMConfig_v2(
                    vocab_size=vocab_size,
                    max_seq_len=seq_len,
                    n_layer=n_layer,
                    n_head=n_head,
                    n_embd=n_embd,
                    max_depth=max_depth,
                    dropout=dropout,
                    version=2,
                )
            model = SQL_SLM_v2(config).to(device)
        else:
            if isinstance(config_raw, SQL_SLMConfig_v1):
                config = config_raw
            else:
                config = SQL_SLMConfig_v1(
                    vocab_size=vocab_size,
                    max_seq_len=seq_len,
                    n_layer=n_layer,
                    n_head=n_head,
                    n_embd=n_embd,
                    max_depth=max_depth,
                    dropout=dropout,
                    version=1,
                )
            model = SQL_SLM_v1(config).to(device)

        model.load_state_dict(state_dict, strict=strict)
        model.eval()
        return model, config, version


__all__ = [
    "AutoModel",
    "SQL_SLM",
    "SQL_SLMConfig",
    "SQLModelConfig",
    "SQL_SLM_v1",
    "SQL_SLMConfig_v1",
    "SQL_SLM_v2",
    "SQL_SLMConfig_v2",
    "RMSNorm",
    "SwiGLU",
    "RotaryEmbedding",
]
