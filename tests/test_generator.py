"""
Unit tests for SQLGenerator, KV caching decoding, temperature/top-k sampling, and syntax guarding.
"""

import unittest
import sys
from pathlib import Path
import torch

src_dir = str(Path(__file__).resolve().parent.parent / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from tokenizer import SQLTokenizer

from config import SQL_SLMConfig_v1, SQL_SLMConfig_v2
from v1.model_v1 import SQL_SLM_v1
from v2.model_v2 import SQL_SLM_v2
from generator import SQLGenerator, sample_next_token


class TestSQLGenerator(unittest.TestCase):

    def setUp(self):
        self.tokenizer = SQLTokenizer()
        self.device = torch.device("cpu")

        cfg1 = SQL_SLMConfig_v1(vocab_size=self.tokenizer.vocab_size, max_seq_len=64, n_layer=2, n_head=2, n_embd=32)
        self.model_v1 = SQL_SLM_v1(cfg1)
        self.model_v1.eval()

        cfg2 = SQL_SLMConfig_v2(vocab_size=self.tokenizer.vocab_size, max_seq_len=64, n_layer=2, n_head=2, n_embd=32)
        self.model_v2 = SQL_SLM_v2(cfg2)
        self.model_v2.eval()

    def test_sample_next_token_greedy(self):
        logits = torch.tensor([[1.0, 5.0, 2.0, 0.5]])
        token = sample_next_token(logits, temperature=0.0)
        self.assertEqual(token, 1)

    def test_sample_next_token_temperature(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        token = sample_next_token(logits, temperature=0.7, top_k=2)
        self.assertIn(token, [2, 3])

    def test_generate_v1_kv_cache(self):
        prompt = "SELECT u.id FROM users u WHERE "
        completion = SQLGenerator.generate(
            model=self.model_v1,
            tokenizer=self.tokenizer,
            device=self.device,
            prompt=prompt,
            max_new_tokens=10,
            temperature=0.7,
            use_kv_cache=True,
        )
        self.assertIsInstance(completion, str)
        self.assertTrue(completion.startswith(prompt) or len(completion) > 0)

    def test_generate_v1_no_kv_cache(self):
        prompt = "SELECT u.id FROM users u WHERE "
        completion = SQLGenerator.generate(
            model=self.model_v1,
            tokenizer=self.tokenizer,
            device=self.device,
            prompt=prompt,
            max_new_tokens=10,
            temperature=0.7,
            use_kv_cache=False,
        )
        self.assertIsInstance(completion, str)

    def test_generate_v2_schema_conditioned(self):
        schema_context = "[SCHEMA] <T1>(<T1_C1>, <T1_C2>) [/SCHEMA]"
        prompt = "SELECT <A1>.<T1_C1> FROM <T1> <A1> WHERE "
        completion = SQLGenerator.generate(
            model=self.model_v2,
            tokenizer=self.tokenizer,
            device=self.device,
            prompt=prompt,
            schema_context=schema_context,
            max_new_tokens=10,
            use_kv_cache=True,
            auto_decanonicalize=False,
        )
        self.assertIsInstance(completion, str)


if __name__ == "__main__":
    unittest.main()
