"""
Unit tests for SQLDataset and DataLoader builder across v1 and v2 representations.
"""

import unittest
import sys
from pathlib import Path

src_dir = str(Path(__file__).resolve().parent.parent / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from tokenizer import SQLTokenizer
from dataset import SQLDataset, create_dataloaders



class TestSQLDataset(unittest.TestCase):

    def setUp(self):
        self.tokenizer = SQLTokenizer()

    def test_continuous_dataset(self):
        text = "SELECT * FROM users;\n\n" * 50
        dataset = SQLDataset(text, tokenizer=self.tokenizer, seq_len=32, version=1)
        self.assertGreater(len(dataset), 0)

        inputs, targets, depth_in, depth_tgt, seg_in = dataset[0]
        self.assertEqual(inputs.shape, (32,))
        self.assertEqual(targets.shape, (32,))
        self.assertEqual(depth_in.shape, (32,))
        self.assertEqual(depth_tgt.shape, (32,))

    def test_samples_mode_dataset(self):
        samples = [
            "[SCHEMA] <T1>(<T1_C1>) [/SCHEMA]\nSELECT <A1>.<T1_C1> FROM <T1> <A1>;",
            "[SCHEMA] <T1>(<T1_C1>, <T1_C2>) [/SCHEMA]\nSELECT <A1>.<T1_C1> FROM <T1> <A1> WHERE <A1>.<T1_C2> > 10;",
        ]
        dataset = SQLDataset(samples, tokenizer=self.tokenizer, seq_len=32, version=2)
        self.assertGreater(len(dataset), 0)

        inputs, targets, depth_in, depth_tgt, seg_in = dataset[0]
        self.assertEqual(inputs.shape, (32,))
        self.assertEqual(seg_in.shape, (32,))
        # First tokens should have segment 0 (inside schema)
        self.assertEqual(seg_in[0].item(), 0)

    def test_create_dataloaders(self):
        text = "SELECT 1;\n\n" * 100
        dataset = SQLDataset(text, tokenizer=self.tokenizer, seq_len=16, version=1)
        train_loader, val_loader = create_dataloaders(dataset, batch_size=4, val_split=0.2)

        self.assertGreater(len(train_loader), 0)
        self.assertGreater(len(val_loader), 0)

        batch = next(iter(train_loader))
        self.assertEqual(len(batch), 5)
        self.assertEqual(batch[0].shape[0], 4)


if __name__ == "__main__":
    unittest.main()
