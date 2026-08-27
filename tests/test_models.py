"""
Unit tests for SQL SLM Neural Network Architectures (v1 and v2) and AutoModel factory loader.
"""

import unittest
import tempfile
import sys
from pathlib import Path
import torch

src_dir = str(Path(__file__).resolve().parent.parent / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from config import (

    SQL_SLMConfig_v1,
    SQL_SLMConfig_v2,
    resolve_preset_dimensions,
    MODEL_PRESETS,
)
from v1.model_v1 import SQL_SLM_v1
from v2.model_v2 import SQL_SLM_v2
from model import AutoModel


class TestSQLModels(unittest.TestCase):

    def test_preset_dimensions(self):
        n_layer, n_head, n_embd = resolve_preset_dimensions("tiny")
        self.assertEqual((n_layer, n_head, n_embd), (2, 2, 32))

        n_layer, n_head, n_embd = resolve_preset_dimensions("small")
        self.assertEqual((n_layer, n_head, n_embd), (4, 4, 64))

        # Explicit overrides
        n_layer, n_head, n_embd = resolve_preset_dimensions("small", n_layer=8, n_head=8, n_embd=128)
        self.assertEqual((n_layer, n_head, n_embd), (8, 8, 128))

    def test_v1_model_forward(self):
        config = SQL_SLMConfig_v1(vocab_size=100, max_seq_len=64, n_layer=2, n_head=2, n_embd=32, max_depth=16)
        model = SQL_SLM_v1(config)
        self.assertEqual(model.version, 1)

        token_ids = torch.randint(0, 100, (2, 16))
        depth_ids = torch.randint(0, 16, (2, 16))

        logits, depth_logits, _ = model(token_ids, depth_ids=depth_ids)
        self.assertEqual(logits.shape, (2, 16, 100))
        self.assertEqual(depth_logits.shape, (2, 16, 16))

    def test_v2_model_forward(self):
        config = SQL_SLMConfig_v2(vocab_size=100, max_seq_len=64, n_layer=2, n_head=2, n_embd=32, max_depth=16)
        model = SQL_SLM_v2(config)
        self.assertEqual(model.version, 2)

        token_ids = torch.randint(0, 100, (2, 16))
        depth_ids = torch.randint(0, 16, (2, 16))
        segment_ids = torch.randint(0, 2, (2, 16))

        logits, depth_logits, _ = model(token_ids, depth_ids=depth_ids, segment_ids=segment_ids)
        self.assertEqual(logits.shape, (2, 16, 100))
        self.assertEqual(depth_logits.shape, (2, 16, 16))

    def test_kv_caching_step(self):
        config = SQL_SLMConfig_v2(vocab_size=50, max_seq_len=64, n_layer=2, n_head=2, n_embd=32)
        model = SQL_SLM_v2(config)

        prompt_tokens = torch.randint(0, 50, (1, 8))
        logits_0, _, kv_caches = model(prompt_tokens, use_cache=True)
        self.assertIsNotNone(kv_caches)
        self.assertEqual(len(kv_caches), 2)

        next_token = torch.randint(0, 50, (1, 1))
        logits_1, _, next_caches = model(next_token, kv_caches=kv_caches, use_cache=True)
        self.assertEqual(logits_1.shape, (1, 1, 50))
        self.assertEqual(next_caches[0][0].size(2), 9)

    def test_automodel_loader(self):
        config = SQL_SLMConfig_v2(vocab_size=50, max_seq_len=64, n_layer=2, n_head=2, n_embd=32)
        model = SQL_SLM_v2(config)

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "sql_slm_best.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "model_version": 2,
                },
                ckpt_path,
            )

            loaded_model, loaded_cfg, ver = AutoModel.from_checkpoint(ckpt_path, device=torch.device("cpu"))
            self.assertEqual(ver, 2)
            self.assertEqual(loaded_cfg.n_layer, 2)
            self.assertIsInstance(loaded_model, SQL_SLM_v2)


if __name__ == "__main__":
    unittest.main()
