import sys
import json
import time
from pathlib import Path
from typing import Optional
import torch

src_dir = str(Path(__file__).resolve().parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from model import AutoModel
from tokenizer import SQLTokenizer
from schema_engine import DBSchema
from v1.autocomplete_v1 import complete_v1
from v2.autocomplete_v2 import complete_v2


class SQLAutocompleteServer:
    def __init__(self, checkpoint_path: Optional[str] = None, db_path: Optional[str] = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self.version = 2
        self.schema = None
        self.db_path = db_path

        if checkpoint_path and Path(checkpoint_path).exists():
            self.load_model(checkpoint_path)
        else:
            default_pt = self._find_default_checkpoint()
            if default_pt:
                self.load_model(str(default_pt))

        if self.db_path and Path(self.db_path).exists():
            self.schema = DBSchema.from_sqlite(self.db_path)

    def _find_default_checkpoint(self) -> Optional[Path]:
        checkpoints_dir = Path("checkpoints")
        if not checkpoints_dir.exists():
            return None
        for pt in checkpoints_dir.glob("**/sql_slm_best.pt"):
            return pt
        return None

    def load_model(self, checkpoint_path: str):
        self.model, self.config, self.version = AutoModel.from_checkpoint(checkpoint_path, device=self.device)
        tok_path = Path(checkpoint_path).parent / "tokenizer.json"
        if tok_path.exists():
            self.tokenizer = SQLTokenizer.load(tok_path)
        else:
            self.tokenizer = SQLTokenizer()

    def set_db_path(self, db_path: str):
        self.db_path = db_path
        if Path(db_path).exists():
            self.schema = DBSchema.from_sqlite(db_path)

    def complete(self, prompt: str, max_tokens: int = 40, temperature: float = 0.5, top_k: int = 5) -> dict:
        if self.model is None or self.tokenizer is None:
            return {"error": "Model not loaded", "completion": ""}

        t0 = time.time()
        if self.version == 2:
            completion = complete_v2(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt=prompt,
                schema=self.schema,
                db_path=self.db_path,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                device=self.device,
            )
        else:
            completion = complete_v1(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                device=self.device,
            )
        latency_ms = (time.time() - t0) * 1000.0
        return {
            "completion": completion,
            "latency_ms": round(latency_ms, 2),
            "version": self.version,
        }

    def run_stdio_loop(self):
        while True:
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                req = json.loads(line)
                action = req.get("action", "complete")

                if action == "complete":
                    prompt = req.get("prompt", "")
                    max_tokens = req.get("max_tokens", 40)
                    temp = req.get("temperature", 0.5)
                    top_k = req.get("top_k", 5)
                    db = req.get("db", None)
                    if db and db != self.db_path:
                        self.set_db_path(db)
                    res = self.complete(prompt, max_tokens=max_tokens, temperature=temp, top_k=top_k)
                    res["id"] = req.get("id")
                    sys.stdout.write(json.dumps(res) + "\n")
                    sys.stdout.flush()

                elif action == "load_checkpoint":
                    ckpt = req.get("checkpoint")
                    self.load_model(ckpt)
                    sys.stdout.write(json.dumps({"status": "ok", "id": req.get("id")}) + "\n")
                    sys.stdout.flush()

                elif action == "set_db":
                    db = req.get("db")
                    self.set_db_path(db)
                    sys.stdout.write(json.dumps({"status": "ok", "id": req.get("id"), "tables": list(self.schema.tables.keys()) if self.schema else []}) + "\n")
                    sys.stdout.flush()

            except Exception as e:
                sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    server = SQLAutocompleteServer()
    server.run_stdio_loop()

