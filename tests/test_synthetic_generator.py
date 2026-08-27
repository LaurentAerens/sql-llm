"""
Unit tests for SQLSyntheticGenerator.
"""

import unittest
import sys
from pathlib import Path

src_dir = str(Path(__file__).resolve().parent.parent / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from synthetic_generator import SQLSyntheticGenerator



class TestSQLSyntheticGenerator(unittest.TestCase):

    def test_get_all_schemas(self):
        schemas = SQLSyntheticGenerator.get_all_schemas()
        self.assertGreaterEqual(len(schemas), 4)

    def test_deterministic_generation(self):
        corpus_1 = SQLSyntheticGenerator.generate_corpus(count=10, seed=42, as_string=True)
        corpus_2 = SQLSyntheticGenerator.generate_corpus(count=10, seed=42, as_string=True)
        self.assertEqual(corpus_1, corpus_2)

    def test_schema_prefix_mode(self):
        corpus_v2 = SQLSyntheticGenerator.generate_corpus(count=5, seed=123, include_schema_prefix=True, as_string=False)
        for sample in corpus_v2:
            self.assertTrue(sample.startswith("[SCHEMA]"))
            self.assertIn("[/SCHEMA]", sample)


if __name__ == "__main__":
    unittest.main()
