"""
Training Queue Manager for SQL SLM.
Manages persistent training jobs in `training_queue.json`.
"""

import os
import json
import time
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional

DEFAULT_QUEUE_PATH = "training_queue.json"


class TrainingJob:
    """Represents a scheduled training experiment in the queue."""

    def __init__(
        self,
        exp_name: str,
        version: int = 2,
        model_preset: Optional[str] = "small",
        epochs: int = 20,
        batch_size: int = 16,
        lr: float = 1e-3,
        dataset_path: Optional[str] = None,
        job_id: Optional[str] = None,
        status: str = "pending",
        created_at: Optional[float] = None,
        started_at: Optional[float] = None,
        finished_at: Optional[float] = None,
        best_val_loss: Optional[float] = None,
        error_message: Optional[str] = None,
    ):
        self.job_id = job_id or str(uuid.uuid4())[:8]
        self.exp_name = exp_name
        self.version = int(version)
        self.model_preset = model_preset or "small"
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.dataset_path = dataset_path or ("data/sql_schema_corpus.txt" if version == 2 else "data/sql_corpus.txt")
        self.status = status
        self.created_at = created_at or time.time()
        self.started_at = started_at
        self.finished_at = finished_at
        self.best_val_loss = best_val_loss
        self.error_message = error_message

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "exp_name": self.exp_name,
            "version": self.version,
            "model_preset": self.model_preset,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "dataset_path": self.dataset_path,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "best_val_loss": self.best_val_loss,
            "error_message": self.error_message,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingJob":
        return cls(**data)


class QueueManager:
    """Manages reading, writing, and modifying the persistent training queue."""

    def __init__(self, queue_path: str = DEFAULT_QUEUE_PATH):
        self.queue_path = Path(queue_path)
        self._ensure_file()

    def _ensure_file(self):
        if not self.queue_path.exists():
            self.save_jobs([])

    def load_jobs(self) -> List[TrainingJob]:
        try:
            if not self.queue_path.exists():
                return []
            with open(self.queue_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [TrainingJob.from_dict(item) for item in data]
        except Exception as e:
            print(f"[!] Error loading queue: {e}")
            return []

    def save_jobs(self, jobs: List[TrainingJob]):
        try:
            self.queue_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.queue_path, "w", encoding="utf-8") as f:
                json.dump([j.to_dict() for j in jobs], f, indent=2)
        except Exception as e:
            print(f"[!] Error saving queue: {e}")

    def add_job(self, job: TrainingJob):
        jobs = self.load_jobs()
        jobs.append(job)
        self.save_jobs(jobs)

    def remove_job(self, job_id: str):
        jobs = self.load_jobs()
        jobs = [j for j in jobs if j.job_id != job_id]
        self.save_jobs(jobs)

    def get_next_pending_job(self) -> Optional[TrainingJob]:
        jobs = self.load_jobs()
        for j in jobs:
            if j.status == "pending":
                return j
        return None

    def update_job_status(self, job_id: str, status: str, **kwargs):
        jobs = self.load_jobs()
        for j in jobs:
            if j.job_id == job_id:
                j.status = status
                for k, v in kwargs.items():
                    setattr(j, k, v)
        self.save_jobs(jobs)

