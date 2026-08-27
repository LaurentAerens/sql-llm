import sys
from pathlib import Path
from typing import Optional, Tuple, List, Union, Dict, Any

import torch
import torch.nn as nn

src_dir = str(Path(__file__).resolve().parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from v1.model_v1 import SQL_SLM_v1, SQL_SLMConfig_v1, RMSNorm, SwiGLU, RotaryEmbedding
from v2.model_v2 import SQL_SLM_v2, SQL_SLMConfig_v2

# Default alias points to v2 (or v1 as baseline)
SQL_SLM = SQL_SLM_v2
SQL_SLMConfig = SQL_SLMConfig_v2


class AutoModel:
    """
    Factory loader that inspects checkpoint metadata and architecture weights,
    automatically instantiating the correct model class (v1 or v2).
    """

    @staticmethod
    def from_checkpoint(
        checkpoint_path: Union[str, Path],
        device: torch.device = None,
    ) -> Tuple[nn.Module, Any, int]:
        """
        Loads and initializes the appropriate version of SQL_SLM from a saved checkpoint.

        Returns:
            model (nn.Module): Initialized model on target device with loaded weights in eval mode
            config: Model configuration (v1 or v2)
            version (int): Architecture version (1 or 2)
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {path}")

        checkpoint = torch.load(path, map_location=device, weights_only=False)
        config = checkpoint.get("config")
        state_dict = checkpoint.get("model_state_dict", {})

        explicit_version = checkpoint.get("model_version")
        has_segment_emb = any("segment_emb.weight" in k for k in state_dict.keys())

        if explicit_version is not None:
            version = explicit_version
        elif has_segment_emb:
            version = 2
        else:
            version = 1

        saved_args = checkpoint.get("args", {})

        if version == 2:
            if not isinstance(config, SQL_SLMConfig_v2):
                config = SQL_SLMConfig_v2(
                    vocab_size=checkpoint.get("vocab_size", getattr(config, "vocab_size", 320)),
                    max_seq_len=saved_args.get("seq_len", getattr(config, "max_seq_len", 1024)),
                    n_layer=saved_args.get("n_layer", getattr(config, "n_layer", 4)),
                    n_head=saved_args.get("n_head", getattr(config, "n_head", 4)),
                    n_embd=saved_args.get("n_embd", getattr(config, "n_embd", 64)),
                    max_depth=getattr(config, "max_depth", 32),
                    dropout=0.0,
                    version=2,
                )
            model = SQL_SLM_v2(config).to(device)
        else:
            if not isinstance(config, SQL_SLMConfig_v1):
                config = SQL_SLMConfig_v1(
                    vocab_size=checkpoint.get("vocab_size", getattr(config, "vocab_size", 320)),
                    max_seq_len=saved_args.get("seq_len", getattr(config, "max_seq_len", 1024)),
                    n_layer=saved_args.get("n_layer", getattr(config, "n_layer", 4)),
                    n_head=saved_args.get("n_head", getattr(config, "n_head", 4)),
                    n_embd=saved_args.get("n_embd", getattr(config, "n_embd", 64)),
                    max_depth=getattr(config, "max_depth", 32),
                    dropout=0.0,
                    version=1,
                )
            model = SQL_SLM_v1(config).to(device)

        model.load_state_dict(state_dict, strict=False)
        model.eval()
        return model, config, version


__all__ = [
    "AutoModel",
    "SQL_SLM",
    "SQL_SLMConfig",
    "SQL_SLM_v1",
    "SQL_SLMConfig_v1",
    "SQL_SLM_v2",
    "SQL_SLMConfig_v2",
    "RMSNorm",
    "SwiGLU",
    "RotaryEmbedding",
]

