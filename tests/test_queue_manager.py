"""
Unit tests for TrainingQueueManager and TrainingJob atomic operations.
"""

import unittest
import tempfile
import sys
from pathlib import Path

src_dir = str(Path(__file__).resolve().parent.parent / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from queue_manager import TrainingQueueManager, TrainingJob



class TestTrainingQueueManager(unittest.TestCase):

    def test_queue_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            queue_file = Path(tmp_dir) / "test_queue.json"
            mgr = TrainingQueueManager(str(queue_file))

            job1 = TrainingJob(exp_name="Exp-1", version=1, epochs=5)
            job2 = TrainingJob(exp_name="Exp-2", version=2, epochs=10)

            mgr.add_job(job1)
            mgr.add_job(job2)
            self.assertEqual(len(mgr.jobs), 2)
            self.assertTrue(queue_file.exists())

            # Re-read from disk
            mgr_new = TrainingQueueManager(str(queue_file))
            self.assertEqual(len(mgr_new.jobs), 2)
            self.assertEqual(mgr_new.jobs[0].exp_name, "Exp-1")

            # Move job
            mgr.move_job(job2.job_id, direction=-1)
            self.assertEqual(mgr.jobs[0].exp_name, "Exp-2")

            # Update job
            mgr.update_job(job2.job_id, status="completed", best_val_loss=1.23)
            self.assertEqual(mgr.get_job(job2.job_id).status, "completed")

            # Clear completed
            cleared = mgr.clear_completed()
            self.assertEqual(cleared, 1)
            self.assertEqual(len(mgr.jobs), 1)


if __name__ == "__main__":
    unittest.main()
