"""
Unit tests for SQLTokenizer, SymbolTable, bidirectional canonicalizer, and structural depth tracking.
"""

import unittest
import tempfile
import sys
from pathlib import Path

src_dir = str(Path(__file__).resolve().parent.parent / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from tokenizer import SQLTokenizer, SymbolTable



class TestSQLTokenizer(unittest.TestCase):

    def setUp(self):
        self.tokenizer = SQLTokenizer()

    def test_vocab_initialization(self):
        self.assertGreater(self.tokenizer.vocab_size, 100)
        self.assertIn("SELECT", self.tokenizer.vocab)
        self.assertIn("FROM", self.tokenizer.vocab)
        self.assertIn("JOIN", self.tokenizer.vocab)
        self.assertIn("<T1>", self.tokenizer.vocab)
        self.assertIn("<A1>", self.tokenizer.vocab)
        self.assertIn("<T1_C1>", self.tokenizer.vocab)
        self.assertIn("[SCHEMA]", self.tokenizer.vocab)
        self.assertIn("[/SCHEMA]", self.tokenizer.vocab)

    def test_canonicalize_and_decanonicalize(self):
        sql = "SELECT u.id, u.email FROM users u WHERE u.status = 'active' AND u.id > 10;"
        canonical, sym_tab = self.tokenizer.canonicalize(sql)

        self.assertIn("<T1>", canonical)
        self.assertIn("<A1>", canonical)
        self.assertIn("<VAL_STR>", canonical)
        self.assertIn("<VAL_INT>", canonical)

        restored = self.tokenizer.decanonicalize(canonical, sym_tab)
        self.assertIn("users", restored)
        self.assertIn("u", restored)
        self.assertIn("id", restored)
        self.assertIn("email", restored)

    def test_encode_and_decode(self):
        text = "SELECT <A1>.<T1_C1> FROM <T1> <A1> WHERE <A1>.<T1_C2> = <VAL_INT>;"
        tokens = self.tokenizer.encode(text)
        self.assertIsInstance(tokens, list)
        self.assertGreater(len(tokens), 0)

        decoded = self.tokenizer.decode(tokens)
        self.assertEqual(decoded, text)

    def test_compute_depth_sequences(self):
        text = "SELECT (CASE WHEN (1 = 1) THEN 1 ELSE 0 END);"
        tokens = self.tokenizer.encode(text)
        depths = self.tokenizer.compute_depth_sequences(tokens)

        self.assertEqual(len(tokens), len(depths))
        self.assertEqual(depths[0], 0)
        self.assertGreater(max(depths), 0)

    def test_is_balanced(self):
        # Valid balanced cases
        self.assertTrue(self.tokenizer.is_balanced("SELECT * FROM users;"))
        self.assertTrue(self.tokenizer.is_balanced("SELECT (a + (b * c)) FROM t;"))
        self.assertTrue(self.tokenizer.is_balanced("SELECT CASE WHEN a > 1 THEN 10 ELSE 20 END FROM t;"))
        self.assertTrue(self.tokenizer.is_balanced("SELECT (CASE WHEN (a > 1) THEN 10 ELSE 20 END) FROM t;"))

        # Invalid unbalanced cases
        self.assertFalse(self.tokenizer.is_balanced("SELECT (a + b FROM t;"))
        self.assertFalse(self.tokenizer.is_balanced("SELECT a + b) FROM t;"))
        self.assertFalse(self.tokenizer.is_balanced("SELECT CASE WHEN a > 1 THEN 10;"))
        self.assertFalse(self.tokenizer.is_balanced("SELECT END FROM t;"))
        self.assertFalse(self.tokenizer.is_balanced(")(SELECT 1;"))

    def test_get_unclosed_delimiters(self):
        unclosed = self.tokenizer.get_unclosed_delimiters("SELECT (a + (b * c) FROM t WHERE CASE WHEN 1=1 THEN 2")
        self.assertEqual(unclosed, ["(", "CASE"])

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "tokenizer.json"
            self.tokenizer.save(file_path)
            self.assertTrue(file_path.exists())

            loaded = SQLTokenizer.load(file_path)
            self.assertEqual(self.tokenizer.vocab, loaded.vocab)
            self.assertEqual(self.tokenizer.vocab_size, loaded.vocab_size)


if __name__ == "__main__":
    unittest.main()
