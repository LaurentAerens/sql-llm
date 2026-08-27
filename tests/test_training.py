"""
Integration smoke tests for SQLTrainer (v1 and v2 training pipelines).
"""

import unittest
import tempfile
import argparse
import sys
from pathlib import Path
import torch

src_dir = str(Path(__file__).resolve().parent.parent / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from trainer import SQLTrainer
from synthetic_generator import SQLSyntheticGenerator
from model import AutoModel



class TestSQLTraining(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)

        # Generate small temporary corpus files
        self.v1_corpus = self.tmp_path / "v1_corpus.txt"
        self.v2_corpus = self.tmp_path / "v2_corpus.txt"

        with open(self.v1_corpus, "w", encoding="utf-8") as f:
            f.write(SQLSyntheticGenerator.generate_corpus(count=30, seed=1, include_schema_prefix=False, as_string=True))

        with open(self.v2_corpus, "w", encoding="utf-8") as f:
            f.write(SQLSyntheticGenerator.generate_corpus(count=30, seed=2, include_schema_prefix=True, as_string=True))

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_train_v1_smoke(self):
        args = argparse.Namespace(
            version=1,
            exp_name="Test-SQL-v1",
            model_preset="tiny",
            epochs=1,
            batch_size=4,
            seq_len=32,
            lr=1e-3,
            weight_decay=1e-2,
            warmup_epochs=0,
            grad_accum_steps=1,
            early_stopping_patience=2,
            precision="auto",
            depth_loss_weight=0.2,
            data_path=str(self.v1_corpus),
            finetune_from=None,
            resume=False,
            demo=False,
            no_cuda=True,
            device="cpu",
        )

        trainer = SQLTrainer(args)
        model, best_val_loss = trainer.train()

        self.assertIsNotNone(model)
        self.assertLess(best_val_loss, 20.0)

        ckpt_path = Path("checkpoints/Test-SQL-v1/sql_slm_best.pt")
        self.assertTrue(ckpt_path.exists())

        loaded_model, cfg, ver = AutoModel.from_checkpoint(ckpt_path, device=torch.device("cpu"))
        self.assertEqual(ver, 1)

    def test_train_v2_smoke(self):
        args = argparse.Namespace(
            version=2,
            exp_name="Test-SQL-v2",
            model_preset="tiny",
            epochs=1,
            batch_size=4,
            seq_len=32,
            lr=1e-3,
            weight_decay=1e-2,
            warmup_epochs=0,
            grad_accum_steps=1,
            early_stopping_patience=2,
            precision="auto",
            depth_loss_weight=0.2,
            data_path=str(self.v2_corpus),
            finetune_from=None,
            resume=False,
            demo=False,
            no_cuda=True,
            device="cpu",
        )

        trainer = SQLTrainer(args)
        model, best_val_loss = trainer.train()

        self.assertIsNotNone(model)
        self.assertLess(best_val_loss, 20.0)

        ckpt_path = Path("checkpoints/Test-SQL-v2/sql_slm_best.pt")
        self.assertTrue(ckpt_path.exists())

        loaded_model, cfg, ver = AutoModel.from_checkpoint(ckpt_path, device=torch.device("cpu"))
        self.assertEqual(ver, 2)


if __name__ == "__main__":
    unittest.main()
