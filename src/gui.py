import os
import sys
import time
import json
import queue
import threading
import subprocess
import re
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Any

# Ensure the 'src/' directory is in the import path
src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

# Import core modules
from tokenizer import SQLTokenizer, SymbolTable
from schema_engine import DBSchema
from synthetic_generator import SQLSyntheticGenerator
from dataset_collector import collect_synthetic
from queue_manager import QueueManager, TrainingJob

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None

try:
    from model import AutoModel
    from v1.autocomplete_v1 import complete_v1
    from v2.autocomplete_v2 import complete_v2
except ImportError:
    AutoModel = None
    complete_v1 = None
    complete_v2 = None


class SQL_SLM_GUI:
    # Recommended hyperparameter presets tailored to SQL SLM architectures
    MODEL_PRESETS = {
        "tiny": {
            "base_name": "Tiny",
            "exp_name": "Tiny-v2",
            "epochs": "20",
            "batch_size": "16",
            "lr": "1.5e-3",
            "info": "⚡ Tiny (2 Layers / 2 Heads / 32 Dim • ~60k params)\nUltra-lightweight micro model for embedded and instant CPU testing",
        },
        "small": {
            "base_name": "Small",
            "exp_name": "Small-v2",
            "epochs": "25",
            "batch_size": "16",
            "lr": "1.0e-3",
            "info": "🍏 Small (4 Layers / 4 Heads / 64 Dim • ~225k params)\nRecommended default: Fast training, low CPU memory, high join accuracy",
        },
        "medium": {
            "base_name": "Medium",
            "exp_name": "Medium-v2",
            "epochs": "25",
            "batch_size": "16",
            "lr": "5e-4",
            "info": "⚖️ Medium (6 Layers / 8 Heads / 128 Dim • ~1.1M params)\nBalanced capacity for large schemas, window functions, and complex CTEs",
        },
        "deep": {
            "base_name": "Deep",
            "exp_name": "Deep-v2",
            "epochs": "30",
            "batch_size": "16",
            "lr": "4e-4",
            "info": "🌊 Deep (8 Layers / 4 Heads / 64 Dim • ~450k params)\nDeep hierarchical transformer for multi-level subqueries and nested joins",
        },
        "wide": {
            "base_name": "Wide",
            "exp_name": "Wide-v2",
            "epochs": "25",
            "batch_size": "16",
            "lr": "5e-4",
            "info": "📐 Wide (4 Layers / 8 Heads / 128 Dim • ~1.0M params)\nBroad multi-head representation capacity across many table schemas",
        },
        "(none)": {
            "base_name": "Custom",
            "exp_name": "Custom-v2",
            "epochs": "20",
            "batch_size": "16",
            "lr": "1e-3",
            "info": "🔧 Custom / Manual: Enter custom model architecture and hyperparameter settings",
        },
    }

    @staticmethod
    def get_next_experiment_name(
        base_name: str,
        checkpoints_dir: Path = Path("checkpoints"),
        queued_jobs: list = None,
    ) -> str:
        clean_base = re.sub(r"\.\d+$", "", base_name.strip())
        pattern = re.compile(rf"^{re.escape(clean_base)}(\.(\d+))?$", re.IGNORECASE)
        found_indices = []
        if checkpoints_dir.exists():
            for item in checkpoints_dir.iterdir():
                name = item.stem if item.is_file() else item.name
                m = pattern.match(name)
                if m:
                    if m.group(2) is not None:
                        try:
                            found_indices.append(int(m.group(2)))
                        except ValueError:
                            pass
                    else:
                        found_indices.append(0)

        if queued_jobs:
            for job in queued_jobs:
                job_exp = getattr(job, "exp_name", "") if not isinstance(job, dict) else job.get("exp_name", "")
                m = pattern.match(job_exp.strip())
                if m:
                    if m.group(2) is not None:
                        try:
                            found_indices.append(int(m.group(2)))
                        except ValueError:
                            pass
                    else:
                        found_indices.append(0)

        if not found_indices:
            return f"{clean_base}.0"
        next_index = max(found_indices) + 1
        return f"{clean_base}.{next_index}"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("🗄️ SQL SLM Control Center")
        self.root.geometry("1120x780")
        self.root.minsize(950, 660)

        # Threading and Subprocess state
        self.log_queue = queue.Queue()
        self.running_process = None
        self.running_thread = None
        self.process_active = False

        # Training Queue & Batch Scheduler
        self.queue_manager = QueueManager()
        self.batch_running = False
        self.batch_stop_requested = False

        # Cached autocomplete model
        self.cached_model = None
        self.cached_tokenizer = SQLTokenizer()
        self.cached_version = 2
        self.cached_checkpoint_path = None
        self.active_schema: Optional[DBSchema] = None
        self.active_db_path: Optional[str] = None

        # SQL Crimson / Red Theme Color Palette
        self.colors = {
            "bg_dark": "#150d0f",       # Dark Charcoal Obsidian with crimson undertone
            "bg_side": "#201215",       # Deep Burgundy / Slate
            "bg_card": "#2e1a1f",       # Warm Ruby Card
            "accent": "#ef4444",        # Vibrant SQL Crimson / Red (Red-500)
            "accent_hover": "#f87171",  # Vibrant Coral / Rose (Red-400)
            "text": "#fdf2f4",          # Crisp White
            "text_muted": "#a89095",    # Muted Gray with rose tint
            "terminal_bg": "#0c0708",   # Pitch Black-Red
            "terminal_fg": "#f87171",   # Light Crimson Terminal Text
            "terminal_green": "#4ade80",# Success Emerald
            "danger": "#e11d48",        # Rose 600
            "warning": "#f59e0b"        # Amber 500
        }

        # Apply root background color
        self.root.configure(bg=self.colors["bg_dark"])

        # Configure standard styling for Comboboxes/Checkbuttons
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground=self.colors["bg_card"], background=self.colors["bg_card"], foreground=self.colors["text"])
        style.configure("TCheckbutton", background=self.colors["bg_dark"], foreground=self.colors["text"])

        # Create Layout
        self.create_layout()

        # Load list of checkpoints
        self.refresh_checkpoints()

        # Start log queue polling
        self.poll_log_queue()

    # ----------------------------------------------------
    # MAIN SHELL & SIDEBAR NAVIGATION
    # ----------------------------------------------------
    def create_layout(self):
        # 1. Left Sidebar Navigation
        self.sidebar = tk.Frame(self.root, bg=self.colors["bg_side"], width=230)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)

        # Sidebar Title
        title_frame = tk.Frame(self.sidebar, bg=self.colors["bg_side"])
        title_frame.pack(fill=tk.X, pady=(20, 15), padx=15)

        title_lbl = tk.Label(
            title_frame,
            text="🗄️ SQL-SLM Studio",
            font=("Segoe UI", 15, "bold"),
            bg=self.colors["bg_side"],
            fg=self.colors["accent"]
        )
        title_lbl.pack(anchor="w")

        sub_lbl = tk.Label(
            title_frame,
            text="Schema-Conditioned SLMs",
            font=("Segoe UI", 8),
            bg=self.colors["bg_side"],
            fg=self.colors["text_muted"]
        )
        sub_lbl.pack(anchor="w")

        # Nav Buttons container
        self.nav_frame = tk.Frame(self.sidebar, bg=self.colors["bg_side"])
        self.nav_frame.pack(fill=tk.BOTH, expand=True)

        self.tabs = {}
        self.active_tab = None

        # Build Sidebar Navigation Buttons
        nav_items = [
            ("🗄️ Dataset", self.create_dataset_tab),
            ("🔍 Tokenizer", self.create_tokenizer_tab),
            ("📊 Database", self.create_database_tab),
            ("⚡ Training", self.create_training_tab),
            ("📅 Queue", self.create_queue_tab),
            ("📈 Plots", self.create_plots_tab),
            ("✨ Autocomplete", self.create_autocomplete_tab),
            ("🏆 Benchmarks", self.create_benchmarks_tab)
        ]

        self.nav_buttons = {}
        for name, creator in nav_items:
            tab_frame = tk.Frame(self.root, bg=self.colors["bg_dark"])
            self.tabs[name] = (tab_frame, creator)

            btn = tk.Button(
                self.nav_frame,
                text=f"  {name}",
                font=("Segoe UI", 10, "bold"),
                bg=self.colors["bg_side"],
                fg=self.colors["text"],
                activebackground=self.colors["bg_card"],
                activeforeground=self.colors["accent_hover"],
                bd=0,
                height=2,
                anchor="w",
                padx=15,
                cursor="hand2",
                command=lambda n=name: self.switch_tab(n)
            )
            btn.pack(fill=tk.X, pady=1)
            self.nav_buttons[name] = btn

        # Footer Status Panel in Sidebar
        self.status_panel = tk.Frame(self.sidebar, bg=self.colors["bg_side"], bd=0)
        self.status_panel.pack(side=tk.BOTTOM, fill=tk.X, pady=15, padx=15)

        self.status_title = tk.Label(
            self.status_panel,
            text="SYSTEM STATUS",
            font=("Segoe UI", 8, "bold"),
            bg=self.colors["bg_side"],
            fg=self.colors["text_muted"]
        )
        self.status_title.pack(anchor="w")

        self.status_desc = tk.Label(
            self.status_panel,
            text="● Idle",
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["bg_side"],
            fg=self.colors["terminal_green"]
        )
        self.status_desc.pack(anchor="w")

        # 2. Main Content View Area (right side)
        self.content_area = tk.Frame(self.root, bg=self.colors["bg_dark"])
        self.content_area.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Default to Dataset Tab
        self.switch_tab("🗄️ Dataset")

    def switch_tab(self, tab_name):
        if self.active_tab == tab_name:
            return

        if self.active_tab:
            active_frame, _ = self.tabs[self.active_tab]
            active_frame.pack_forget()
            self.nav_buttons[self.active_tab].configure(bg=self.colors["bg_side"], fg=self.colors["text"])

        self.active_tab = tab_name
        target_frame, creator = self.tabs[tab_name]

        if not target_frame.winfo_children():
            creator(target_frame)

        target_frame.pack(fill=tk.BOTH, expand=True, padx=25, pady=20)
        self.nav_buttons[tab_name].configure(bg=self.colors["bg_card"], fg=self.colors["accent"])

        self.refresh_checkpoints()
        if "Plots" in tab_name:
            self.load_and_display_plot()

    # ----------------------------------------------------
    # TAB 1: DATASET GENERATOR
    # ----------------------------------------------------
    def create_dataset_tab(self, frame):
        header = tk.Label(frame, text="Collect & Build SQL Dataset", font=("Segoe UI", 18, "bold"), bg=self.colors["bg_dark"], fg=self.colors["text"])
        header.pack(anchor="w", pady=(0, 10))

        desc = tk.Label(
            frame,
            text="Collects open-source SQL queries and schemas from GitHub and GitLab repositories under verified permissive licenses, and augments with synthetic relational schemas (e-commerce, SaaS, healthcare, finance) with canonical slot substitution (<T1>, <A1>, <T1_C1>) and schema conditioning prefix.",
            font=("Segoe UI", 10),
            bg=self.colors["bg_dark"],
            fg=self.colors["text_muted"],
            wraplength=800,
            justify=tk.LEFT
        )
        desc.pack(anchor="w", pady=(0, 15))

        card = tk.Frame(frame, bg=self.colors["bg_side"], padx=15, pady=15)
        card.pack(fill=tk.X, pady=(0, 15))

        # Row 0: Data Sources
        tk.Label(card, text="Data Sources:", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["accent"]).grid(row=0, column=0, sticky="w", pady=3)
        sources_frame = tk.Frame(card, bg=self.colors["bg_side"])
        sources_frame.grid(row=0, column=1, columnspan=2, sticky="w", pady=3)

        self.src_github_var = tk.BooleanVar(value=True)
        self.src_gitlab_var = tk.BooleanVar(value=True)
        self.src_synthetic_var = tk.BooleanVar(value=True)

        ttk.Checkbutton(sources_frame, text="GitHub", variable=self.src_github_var).pack(side=tk.LEFT, padx=(0, 15))
        ttk.Checkbutton(sources_frame, text="GitLab", variable=self.src_gitlab_var).pack(side=tk.LEFT, padx=(0, 15))
        ttk.Checkbutton(sources_frame, text="Synthetic Generator", variable=self.src_synthetic_var).pack(side=tk.LEFT)

        # Row 1: Mode & Limit
        tk.Label(card, text="Collection Mode:", font=("Segoe UI", 9), bg=self.colors["bg_side"], fg=self.colors["text"]).grid(row=1, column=0, sticky="w", pady=6)
        self.ds_mode = ttk.Combobox(card, values=["curated", "search", "all", "synthetic"], width=15, state="readonly")
        self.ds_mode.current(0)
        self.ds_mode.grid(row=1, column=1, sticky="w", padx=(0, 15), pady=6)

        tk.Label(card, text="Limit / Sample Count:", font=("Segoe UI", 9), bg=self.colors["bg_side"], fg=self.colors["text"]).grid(row=1, column=2, sticky="w", pady=6)
        self.ds_count_entry = tk.Entry(card, bg=self.colors["bg_card"], fg=self.colors["text"], insertbackground=self.colors["text"], bd=0, width=12)
        self.ds_count_entry.insert(0, "5000")
        self.ds_count_entry.grid(row=1, column=3, sticky="w", pady=6)

        # Row 2: Output Path & Schema Prefix
        tk.Label(card, text="Output File Path:", font=("Segoe UI", 9), bg=self.colors["bg_side"], fg=self.colors["text"]).grid(row=2, column=0, sticky="w", pady=6)
        self.ds_out_entry = tk.Entry(card, bg=self.colors["bg_card"], fg=self.colors["text"], insertbackground=self.colors["text"], bd=0, width=28)
        self.ds_out_entry.insert(0, "data/sql_schema_corpus.txt")
        self.ds_out_entry.grid(row=2, column=1, sticky="w", padx=(0, 15), pady=6)

        self.ds_schema_prefix_val = tk.BooleanVar(value=True)
        chk = ttk.Checkbutton(card, text="Include [SCHEMA] Prefix (v2)", variable=self.ds_schema_prefix_val, style="TCheckbutton")
        chk.grid(row=2, column=2, columnspan=2, sticky="w", pady=6)

        # Row 3: Optional GitHub Token
        tk.Label(card, text="GitHub Token (Optional):", font=("Segoe UI", 9), bg=self.colors["bg_side"], fg=self.colors["text_muted"]).grid(row=3, column=0, sticky="w", pady=6)
        self.ds_token_entry = tk.Entry(card, bg=self.colors["bg_card"], fg=self.colors["text"], insertbackground=self.colors["text"], bd=0, width=28, show="*")
        self.ds_token_entry.grid(row=3, column=1, sticky="w", padx=(0, 15), pady=6)

        btn_row = tk.Frame(frame, bg=self.colors["bg_dark"])
        btn_row.pack(fill=tk.X, pady=(0, 10))

        self.btn_run_ds = tk.Button(
            btn_row,
            text="⚡ Build SQL Dataset (GitHub + GitLab + Synth)",
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["accent"],
            fg="#ffffff",
            activebackground=self.colors["accent_hover"],
            bd=0,
            padx=15,
            pady=6,
            cursor="hand2",
            command=self.run_dataset_generation
        )
        self.btn_run_ds.pack(side=tk.LEFT, padx=(0, 10))

        self.create_terminal_log(frame)

    def run_dataset_generation(self):
        mode = self.ds_mode.get().strip() or "curated"
        count = self.ds_count_entry.get().strip() or "5000"
        output_path = self.ds_out_entry.get().strip() or "data/sql_schema_corpus.txt"
        include_schema = self.ds_schema_prefix_val.get()
        token = self.ds_token_entry.get().strip() if hasattr(self, "ds_token_entry") else ""

        selected_sources = []
        if hasattr(self, "src_github_var") and self.src_github_var.get():
            selected_sources.append("github")
        if hasattr(self, "src_gitlab_var") and self.src_gitlab_var.get():
            selected_sources.append("gitlab")
        if hasattr(self, "src_synthetic_var") and self.src_synthetic_var.get():
            selected_sources.append("synthetic")

        cmd = [
            sys.executable,
            str(Path(src_dir) / "dataset_collector.py"),
            "--mode", mode,
            "--limit", count,
            "--output", output_path
        ]
        if include_schema:
            cmd.append("--schema_prefix")
        if token:
            cmd.extend(["--token", token])
        if selected_sources:
            cmd.append("--sources")
            cmd.extend(selected_sources)

        self.execute_command(cmd, "Building SQL Dataset")

    # ----------------------------------------------------
    # TAB 2: TOKENIZER & CANONICALIZER PLAYGROUND
    # ----------------------------------------------------
    def create_tokenizer_tab(self, frame):
        header = tk.Label(frame, text="SQL Tokenizer & Canonicalizer Playground", font=("Segoe UI", 18, "bold"), bg=self.colors["bg_dark"], fg=self.colors["text"])
        header.pack(anchor="w", pady=(0, 10))

        desc = tk.Label(
            frame,
            text="Test deterministic bidirectional slot substitution (<T1>, <A1>, <T1_C1>, <VAL_STR>), structural depth tracking, and reverse translation.",
            font=("Segoe UI", 10),
            bg=self.colors["bg_dark"],
            fg=self.colors["text_muted"]
        )
        desc.pack(anchor="w", pady=(0, 10))

        # Top Card: Raw SQL input
        top_card = tk.Frame(frame, bg=self.colors["bg_side"], padx=12, pady=12)
        top_card.pack(fill=tk.X, pady=(0, 10))

        tk.Label(top_card, text="Raw SQL Query Input:", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["accent"]).pack(anchor="w", pady=(0, 5))
        self.tok_input_text = tk.Text(top_card, height=4, bg=self.colors["bg_card"], fg=self.colors["text"], insertbackground="white", font=("Consolas", 11), bd=0)
        self.tok_input_text.pack(fill=tk.X, pady=(0, 8))
        self.tok_input_text.insert("1.0", "SELECT u.id, u.email, COUNT(o.order_id)\nFROM users u\nJOIN orders o ON u.id = o.user_id\nWHERE u.status = 'active'\nGROUP BY u.id, u.email;")

        tk.Button(
            top_card,
            text="🔄 Canonicalize & Translate",
            font=("Segoe UI", 9, "bold"),
            bg=self.colors["accent"],
            fg="#ffffff",
            activebackground=self.colors["accent_hover"],
            bd=0,
            padx=12,
            pady=4,
            cursor="hand2",
            command=self.run_tokenizer_test
        ).pack(anchor="w")

        # Bottom split view
        split_f = tk.Frame(frame, bg=self.colors["bg_dark"])
        split_f.pack(fill=tk.BOTH, expand=True)

        left_c = tk.Frame(split_f, bg=self.colors["bg_side"], padx=10, pady=10)
        left_c.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        tk.Label(left_c, text="🏷️ Canonical Slot Output:", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["accent"]).pack(anchor="w")
        self.tok_canon_text = tk.Text(left_c, bg=self.colors["terminal_bg"], fg="#f87171", insertbackground="white", font=("Consolas", 10), bd=0)
        self.tok_canon_text.pack(fill=tk.BOTH, expand=True, pady=5)

        right_c = tk.Frame(split_f, bg=self.colors["bg_side"], padx=10, pady=10)
        right_c.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        tk.Label(right_c, text="📖 Symbol Table & Restored Query:", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["accent"]).pack(anchor="w")
        self.tok_sym_text = tk.Text(right_c, bg=self.colors["terminal_bg"], fg="#fbbf24", insertbackground="white", font=("Consolas", 10), bd=0)
        self.tok_sym_text.pack(fill=tk.BOTH, expand=True, pady=5)

    def run_tokenizer_test(self):
        raw_sql = self.tok_input_text.get("1.0", "end").strip()
        if not raw_sql:
            return

        canon_sql, sym_tab = self.cached_tokenizer.canonicalize(raw_sql, known_schema=self.active_schema)
        tokens = self.cached_tokenizer.encode(canon_sql)
        depths = self.cached_tokenizer.compute_depth_sequences(tokens)

        self.tok_canon_text.delete("1.0", "end")
        self.tok_canon_text.insert("end", f"{canon_sql}\n\n")
        self.tok_canon_text.insert("end", f"Token Count: {len(tokens)}\nTokens: {tokens[:25]}...\nStructural Depths: {depths[:25]}...")

        restored = self.cached_tokenizer.decanonicalize(canon_sql, sym_tab, known_schema=self.active_schema)

        sym_info = f"--- TABLES ---\n"
        for k, v in sym_tab.table_to_slot.items():
            sym_info += f"{k} -> {v}\n"
        sym_info += f"\n--- ALIASES ---\n"
        for k, v in sym_tab.alias_to_slot.items():
            sym_info += f"{k} -> {v}\n"
        sym_info += f"\n--- COLUMNS ---\n"
        for k, v in sym_tab.col_to_slot.items():
            sym_info += f"{k[1]} ({k[0]}) -> {v}\n"
        sym_info += f"\n--- RESTORED ORIGINAL SQL ---\n{restored}"

        self.tok_sym_text.delete("1.0", "end")
        self.tok_sym_text.insert("end", sym_info)

    # ----------------------------------------------------
    # TAB 3: DATABASE SCHEMA INSPECTOR
    # ----------------------------------------------------
    def create_database_tab(self, frame):
        header = tk.Label(frame, text="Database Schema Introspector (v2)", font=("Segoe UI", 18, "bold"), bg=self.colors["bg_dark"], fg=self.colors["text"])
        header.pack(anchor="w", pady=(0, 10))

        desc = tk.Label(
            frame,
            text="Connect to a live SQLite database file (.db/.sqlite) or parse DDL scripts to supply active database schema context for schema-conditioned v2 model autocompletion.",
            font=("Segoe UI", 10),
            bg=self.colors["bg_dark"],
            fg=self.colors["text_muted"]
        )
        desc.pack(anchor="w", pady=(0, 10))

        card = tk.Frame(frame, bg=self.colors["bg_side"], padx=12, pady=12)
        card.pack(fill=tk.X, pady=(0, 10))

        btn_row = tk.Frame(card, bg=self.colors["bg_side"])
        btn_row.pack(fill=tk.X)

        tk.Button(btn_row, text="📁 Open SQLite Database", font=("Segoe UI", 9, "bold"), bg=self.colors["accent"], fg="#ffffff", bd=0, padx=12, pady=5, cursor="hand2", command=self.load_sqlite_db_dialog).pack(side=tk.LEFT, padx=(0, 10))
        tk.Button(btn_row, text="📄 Parse DDL SQL Text", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_card"], fg=self.colors["text"], bd=0, padx=12, pady=5, cursor="hand2", command=self.parse_ddl_dialog).pack(side=tk.LEFT, padx=(0, 10))
        tk.Button(btn_row, text="🌐 Load Predefined E-Commerce Schema", font=("Segoe UI", 9), bg=self.colors["bg_card"], fg=self.colors["text"], bd=0, padx=12, pady=5, cursor="hand2", command=self.load_default_ecommerce_schema).pack(side=tk.LEFT)

        self.lbl_active_db = tk.Label(card, text="Active Database: (None)", font=("Segoe UI", 9, "italic"), bg=self.colors["bg_side"], fg=self.colors["text_muted"])
        self.lbl_active_db.pack(anchor="w", pady=(8, 0))

        split_f = tk.Frame(frame, bg=self.colors["bg_dark"])
        split_f.pack(fill=tk.BOTH, expand=True)

        left_c = tk.Frame(split_f, bg=self.colors["bg_side"], padx=10, pady=10)
        left_c.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        tk.Label(left_c, text="🏛️ Tables & Columns Schema:", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["accent"]).pack(anchor="w")
        self.db_tables_text = tk.Text(left_c, bg=self.colors["terminal_bg"], fg=self.colors["text"], font=("Consolas", 10), bd=0)
        self.db_tables_text.pack(fill=tk.BOTH, expand=True, pady=5)

        right_c = tk.Frame(split_f, bg=self.colors["bg_side"], padx=10, pady=10)
        right_c.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        tk.Label(right_c, text="🔗 Canonical Schema Representation (v2 Prefix):", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["accent"]).pack(anchor="w")
        self.db_canon_text = tk.Text(right_c, bg=self.colors["terminal_bg"], fg="#f87171", font=("Consolas", 10), wrap="word", bd=0)
        self.db_canon_text.pack(fill=tk.BOTH, expand=True, pady=5)

    def load_sqlite_db_dialog(self):
        file_path = filedialog.askopenfilename(filetypes=[("SQLite DB", "*.db *.sqlite *.sqlite3"), ("All Files", "*.*")])
        if file_path:
            try:
                self.active_schema = DBSchema.from_sqlite(file_path)
                self.active_db_path = file_path
                self.lbl_active_db.config(text=f"Active Database: {Path(file_path).name} ({len(self.active_schema.tables)} tables)")
                self.update_schema_display()
                messagebox.showinfo("Schema Loaded", f"Successfully loaded schema from {Path(file_path).name}")
            except Exception as e:
                messagebox.showerror("Error", str(e))

    def parse_ddl_dialog(self):
        ddl = self.db_tables_text.get("1.0", "end").strip()
        if not ddl:
            messagebox.showwarning("Notice", "Paste CREATE TABLE DDL statements into the left text box first.")
            return
        try:
            self.active_schema = DBSchema.from_ddl(ddl)
            self.lbl_active_db.config(text=f"Active Schema: DDL ({len(self.active_schema.tables)} tables)")
            self.update_schema_display()
        except Exception as e:
            messagebox.showerror("DDL Parse Error", str(e))

    def load_default_ecommerce_schema(self):
        schemas = SQLSyntheticGenerator.get_all_schemas()
        self.active_schema = schemas[0]
        self.lbl_active_db.config(text=f"Active Schema: E-Commerce Demo ({len(self.active_schema.tables)} tables)")
        self.update_schema_display()

    def update_schema_display(self):
        if not self.active_schema:
            return

        text = f"SCHEMA: {self.active_schema.name.upper()}\n\n"
        for tbl_name, tbl in self.active_schema.tables.items():
            text += f"TABLE {tbl.name} (\n"
            for col in tbl.columns:
                pk_str = " PRIMARY KEY" if col.is_pk else ""
                text += f"    {col.name} {col.data_type}{pk_str},\n"
            text += ");\n\n"

        if self.active_schema.foreign_keys:
            text += "FOREIGN KEYS:\n"
            for fk in self.active_schema.foreign_keys:
                text += f"- {fk.from_table}.{fk.from_column} -> {fk.to_table}.{fk.to_column}\n"

        self.db_tables_text.delete("1.0", "end")
        self.db_tables_text.insert("end", text)

        canon_repr, _ = self.active_schema.to_canonical_tokens()
        self.db_canon_text.delete("1.0", "end")
        self.db_canon_text.insert("end", canon_repr)

    # ----------------------------------------------------
    # TAB 4: TRAINING CONTROL
    # ----------------------------------------------------
    def create_training_tab(self, frame):
        header = tk.Label(frame, text="Train SQL SLM Autocomplete", font=("Segoe UI", 18, "bold"), bg=self.colors["bg_dark"], fg=self.colors["text"])
        header.pack(anchor="w", pady=(0, 10))

        card = tk.Frame(frame, bg=self.colors["bg_side"], bd=0, padx=15, pady=15)
        card.pack(fill=tk.X, pady=(0, 12))

        # Row 0 & 1: Preset, Version, Epochs, Batch Size
        tk.Label(card, text="Model Preset (Auto-config):", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["accent"]).grid(row=0, column=0, sticky="w", pady=3)
        self.trn_preset = ttk.Combobox(card, values=["tiny", "small", "medium", "deep", "wide", "(none)"], width=13, state="readonly")
        self.trn_preset.current(1)
        self.trn_preset.grid(row=1, column=0, sticky="w", padx=(0, 15), pady=(0, 10))
        self.trn_preset.bind("<<ComboboxSelected>>", self.on_model_preset_changed)

        tk.Label(card, text="Architecture Generation:", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["accent"]).grid(row=0, column=1, sticky="w", pady=3)
        self.trn_version = ttk.Combobox(card, values=["v2 (Schema-Conditioned Transformer)", "v1 (Pure Causal Baseline)"], width=35, state="readonly")
        self.trn_version.current(0)
        self.trn_version.grid(row=1, column=1, sticky="w", padx=(0, 15), pady=(0, 10))
        self.trn_version.bind("<<ComboboxSelected>>", self.on_model_preset_changed)

        tk.Label(card, text="Total Epochs:", font=("Segoe UI", 9), bg=self.colors["bg_side"], fg=self.colors["text_muted"]).grid(row=0, column=2, sticky="w", pady=3)
        self.trn_epochs = tk.Entry(card, bg=self.colors["bg_card"], fg=self.colors["text"], insertbackground="white", bd=0, width=10)
        self.trn_epochs.insert(0, "25")
        self.trn_epochs.grid(row=1, column=2, sticky="w", padx=(0, 15), pady=(0, 10))

        tk.Label(card, text="Batch Size:", font=("Segoe UI", 9), bg=self.colors["bg_side"], fg=self.colors["text_muted"]).grid(row=0, column=3, sticky="w", pady=3)
        self.trn_batch = tk.Entry(card, bg=self.colors["bg_card"], fg=self.colors["text"], insertbackground="white", bd=0, width=10)
        self.trn_batch.insert(0, "16")
        self.trn_batch.grid(row=1, column=3, sticky="w", padx=(0, 15), pady=(0, 10))

        # Row 2 & 3: Learning Rate, Experiment Name, Corpus Path
        tk.Label(card, text="Learning Rate:", font=("Segoe UI", 9), bg=self.colors["bg_side"], fg=self.colors["text_muted"]).grid(row=2, column=0, sticky="w", pady=3)
        self.trn_lr = tk.Entry(card, bg=self.colors["bg_card"], fg=self.colors["text"], insertbackground="white", bd=0, width=13)
        self.trn_lr.insert(0, "1.0e-3")
        self.trn_lr.grid(row=3, column=0, sticky="w", padx=(0, 15), pady=(0, 10))

        tk.Label(card, text="Experiment Name:", font=("Segoe UI", 9), bg=self.colors["bg_side"], fg=self.colors["text_muted"]).grid(row=2, column=1, sticky="w", pady=3)
        self.trn_exp = tk.Entry(card, bg=self.colors["bg_card"], fg=self.colors["text"], insertbackground="white", bd=0, width=30)
        self.trn_exp.insert(0, "Small-v2.0")
        self.trn_exp.grid(row=3, column=1, sticky="w", padx=(0, 15), pady=(0, 10))

        # Row 4: Recommendation Banner
        self.lbl_preset_info = tk.Label(
            card,
            text=self.MODEL_PRESETS["small"]["info"],
            font=("Segoe UI", 9),
            bg=self.colors["bg_card"],
            fg=self.colors["accent_hover"],
            justify=tk.LEFT,
            padx=12,
            pady=8,
            anchor="w"
        )
        self.lbl_preset_info.grid(row=4, column=0, columnspan=4, sticky="ew", pady=(5, 0))

        self.on_model_preset_changed()

        # Run Controls
        btn_frame = tk.Frame(frame, bg=self.colors["bg_dark"])
        btn_frame.pack(fill=tk.X, pady=(0, 10))

        self.btn_run_train = tk.Button(
            btn_frame,
            text="▶️ Start Model Training",
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["accent"],
            fg="#ffffff",
            activebackground=self.colors["accent_hover"],
            bd=0,
            padx=15,
            pady=5,
            cursor="hand2",
            command=self.run_model_training
        )
        self.btn_run_train.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_queue_train = tk.Button(
            btn_frame,
            text="➕ Add to Queue",
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["bg_card"],
            fg=self.colors["text"],
            activebackground=self.colors["bg_side"],
            bd=0,
            padx=15,
            pady=5,
            cursor="hand2",
            command=self.add_training_to_queue
        )
        self.btn_queue_train.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_kill_train = tk.Button(
            btn_frame,
            text="⏹️ Kill Process",
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["danger"],
            fg="#ffffff",
            bd=0,
            padx=15,
            pady=5,
            cursor="hand2",
            state=tk.DISABLED,
            command=self.kill_active_process
        )
        self.btn_kill_train.pack(side=tk.LEFT)

        # Terminal Log
        self.create_terminal_log(frame)

    def on_model_preset_changed(self, event=None):
        preset_key = self.trn_preset.get()
        if preset_key in self.MODEL_PRESETS and preset_key != "(none)":
            cfg = self.MODEL_PRESETS[preset_key]
            self.trn_epochs.delete(0, tk.END)
            self.trn_epochs.insert(0, cfg["epochs"])
            self.trn_batch.delete(0, tk.END)
            self.trn_batch.insert(0, cfg["batch_size"])
            self.trn_lr.delete(0, tk.END)
            self.trn_lr.insert(0, cfg["lr"])

            v_str = self.trn_version.get()
            v_num = "2" if "v2" in v_str else "1"
            base_exp = f"{cfg['base_name']}-v{v_num}"
            next_exp = self.get_next_experiment_name(base_exp, queued_jobs=self.queue_manager.load_jobs())
            self.trn_exp.delete(0, tk.END)
            self.trn_exp.insert(0, next_exp)

            self.lbl_preset_info.config(text=cfg["info"])

    def run_model_training(self):
        v_str = self.trn_version.get()
        version = "2" if "v2" in v_str else "1"
        preset = self.trn_preset.get()
        epochs = self.trn_epochs.get().strip() or "25"
        bs = self.trn_batch.get().strip() or "16"
        lr = self.trn_lr.get().strip() or "1e-3"
        exp = self.trn_exp.get().strip() or f"SQL-v{version}.0"

        cmd = [
            sys.executable,
            str(Path(src_dir) / "train.py"),
            "--version", version,
            "--model_preset", preset if preset != "(none)" else "small",
            "--epochs", epochs,
            "--batch_size", bs,
            "--lr", lr,
            "--exp_name", exp,
        ]

        self.execute_command(cmd, f"Training SQL SLM v{version} ({exp})")

    def add_training_to_queue(self):
        v_str = self.trn_version.get()
        version = 2 if "v2" in v_str else 1
        preset = self.trn_preset.get()
        epochs = int(self.trn_epochs.get().strip() or "25")
        bs = int(self.trn_batch.get().strip() or "16")
        lr = float(self.trn_lr.get().strip() or "1e-3")
        exp = self.trn_exp.get().strip() or f"SQL-v{version}.0"

        job = TrainingJob(
            exp_name=exp,
            version=version,
            model_preset=preset,
            epochs=epochs,
            batch_size=bs,
            lr=lr,
        )
        self.queue_manager.add_job(job)
        messagebox.showinfo("Job Queued", f"Added '{exp}' to the scheduled training queue.")
        self.on_model_preset_changed()

    # ----------------------------------------------------
    # TAB 5: QUEUE & SCHEDULER
    # ----------------------------------------------------
    def create_queue_tab(self, frame):
        header = tk.Label(frame, text="Scheduled Training Queue", font=("Segoe UI", 18, "bold"), bg=self.colors["bg_dark"], fg=self.colors["text"])
        header.pack(anchor="w", pady=(0, 10))

        btn_row = tk.Frame(frame, bg=self.colors["bg_dark"])
        btn_row.pack(fill=tk.X, pady=(0, 10))

        self.btn_start_queue = tk.Button(
            btn_row,
            text="▶️ Run Queue Batch",
            font=("Segoe UI", 9, "bold"),
            bg=self.colors["accent"],
            fg="#ffffff",
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
            command=self.run_queue_batch
        )
        self.btn_start_queue.pack(side=tk.LEFT, padx=(0, 10))

        tk.Button(
            btn_row,
            text="🔄 Refresh",
            font=("Segoe UI", 9),
            bg=self.colors["bg_card"],
            fg=self.colors["text"],
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
            command=self.refresh_queue_table
        ).pack(side=tk.LEFT, padx=(0, 10))

        tk.Button(
            btn_row,
            text="🗑️ Remove Selected",
            font=("Segoe UI", 9),
            bg=self.colors["danger"],
            fg="#ffffff",
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
            command=self.remove_selected_queue_job
        ).pack(side=tk.LEFT)

        # Queue Treeview
        tree_card = tk.Frame(frame, bg=self.colors["bg_side"], padx=5, pady=5)
        tree_card.pack(fill=tk.BOTH, expand=True)

        cols = ("id", "exp", "version", "preset", "epochs", "bs", "lr", "status")
        self.queue_tree = ttk.Treeview(tree_card, columns=cols, show="headings", height=10)
        self.queue_tree.heading("id", text="Job ID")
        self.queue_tree.heading("exp", text="Experiment")
        self.queue_tree.heading("version", text="Version")
        self.queue_tree.heading("preset", text="Preset")
        self.queue_tree.heading("epochs", text="Epochs")
        self.queue_tree.heading("bs", text="Batch Size")
        self.queue_tree.heading("lr", text="LR")
        self.queue_tree.heading("status", text="Status")

        self.queue_tree.column("id", width=70)
        self.queue_tree.column("exp", width=150)
        self.queue_tree.column("version", width=70)
        self.queue_tree.column("preset", width=80)
        self.queue_tree.column("epochs", width=60)
        self.queue_tree.column("bs", width=80)
        self.queue_tree.column("lr", width=80)
        self.queue_tree.column("status", width=100)

        self.queue_tree.pack(fill=tk.BOTH, expand=True)
        self.refresh_queue_table()

    def refresh_queue_table(self):
        for row in self.queue_tree.get_children():
            self.queue_tree.delete(row)
        jobs = self.queue_manager.load_jobs()
        for j in jobs:
            self.queue_tree.insert("", "end", values=(j.job_id, j.exp_name, f"v{j.version}", j.model_preset, j.epochs, j.batch_size, j.lr, j.status))

    def remove_selected_queue_job(self):
        sel = self.queue_tree.selection()
        if not sel:
            return
        item = self.queue_tree.item(sel[0])
        job_id = item["values"][0]
        self.queue_manager.remove_job(str(job_id))
        self.refresh_queue_table()

    def run_queue_batch(self):
        job = self.queue_manager.get_next_pending_job()
        if not job:
            messagebox.showinfo("Queue", "No pending jobs in the queue.")
            return

        cmd = [
            sys.executable,
            str(Path(src_dir) / "train.py"),
            "--version", str(job.version),
            "--model_preset", job.model_preset if job.model_preset != "(none)" else "small",
            "--epochs", str(job.epochs),
            "--batch_size", str(job.batch_size),
            "--lr", str(job.lr),
            "--exp_name", job.exp_name,
        ]
        self.queue_manager.update_job_status(job.job_id, "running")
        self.refresh_queue_table()
        self.execute_command(cmd, f"Queue Job: {job.exp_name}")

    # ----------------------------------------------------
    # TAB 6: PLOTS
    # ----------------------------------------------------
    def create_plots_tab(self, frame):
        header = tk.Label(frame, text="Training & Perplexity Curves", font=("Segoe UI", 18, "bold"), bg=self.colors["bg_dark"], fg=self.colors["text"])
        header.pack(anchor="w", pady=(0, 10))

        btn_row = tk.Frame(frame, bg=self.colors["bg_dark"])
        btn_row.pack(fill=tk.X, pady=(0, 10))

        tk.Button(
            btn_row,
            text="📉 Regenerate Loss Comparison Plots",
            font=("Segoe UI", 9, "bold"),
            bg=self.colors["accent"],
            fg="#ffffff",
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
            command=self.regenerate_plots
        ).pack(side=tk.LEFT)

        self.plot_img_label = tk.Label(frame, bg=self.colors["bg_side"])
        self.plot_img_label.pack(fill=tk.BOTH, expand=True)

        self.load_and_display_plot()

    def regenerate_plots(self):
        try:
            cmd = [sys.executable, str(Path(src_dir) / "plot_experiments.py")]
            subprocess.run(cmd, check=True, cwd=str(Path(src_dir).parent))
            self.load_and_display_plot()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def load_and_display_plot(self):
        plot_path = Path("data") / "experiment_loss_comparison.png"
        if not plot_path.exists():
            plot_path = Path(src_dir).parent / "data" / "experiment_loss_comparison.png"

        if plot_path.exists() and Image and ImageTk:
            try:
                img = Image.open(plot_path)
                img.thumbnail((850, 480))
                self.plot_photo = ImageTk.PhotoImage(img)
                self.plot_img_label.config(image=self.plot_photo, text="")
            except Exception as e:
                self.plot_img_label.config(text=f"Failed to load image: {e}")
        else:
            self.plot_img_label.config(text="No plot found. Click 'Regenerate Loss Comparison Plots' to generate.", fg=self.colors["text_muted"])

    # ----------------------------------------------------
    # TAB 7: AUTOCOMPLETE PLAYGROUND
    # ----------------------------------------------------
    def create_autocomplete_tab(self, frame):
        header = tk.Label(frame, text="SQL Autocomplete & IntelliSense", font=("Segoe UI", 18, "bold"), bg=self.colors["bg_dark"], fg=self.colors["text"])
        header.pack(anchor="w", pady=(0, 10))

        # Controls Card
        card = tk.Frame(frame, bg=self.colors["bg_side"], padx=12, pady=10)
        card.pack(fill=tk.X, pady=(0, 10))

        tk.Label(card, text="Checkpoint:", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["accent"]).pack(side=tk.LEFT, padx=(0, 5))
        self.ac_ckpt_combo = ttk.Combobox(card, width=28, state="readonly")
        self.ac_ckpt_combo.pack(side=tk.LEFT, padx=(0, 15))

        tk.Button(card, text="🔄 Load", font=("Segoe UI", 9, "bold"), bg=self.colors["accent"], fg="#ffffff", bd=0, padx=10, pady=3, cursor="hand2", command=self.load_selected_checkpoint).pack(side=tk.LEFT, padx=(0, 20))

        tk.Label(card, text="Temperature:", font=("Segoe UI", 9), bg=self.colors["bg_side"], fg=self.colors["text_muted"]).pack(side=tk.LEFT, padx=(0, 5))
        self.ac_temp_var = tk.DoubleVar(value=0.5)
        tk.Scale(card, from_=0.0, to=1.0, resolution=0.05, orient=tk.HORIZONTAL, variable=self.ac_temp_var, length=80, bg=self.colors["bg_side"], fg=self.colors["text"], highlightthickness=0).pack(side=tk.LEFT, padx=(0, 15))

        self.ac_model_status = tk.Label(card, text="Model: (Not loaded)", font=("Segoe UI", 9, "italic"), bg=self.colors["bg_side"], fg=self.colors["text_muted"])
        self.ac_model_status.pack(side=tk.LEFT)

        # Editor Frame
        edit_card = tk.Frame(frame, bg=self.colors["bg_side"], padx=12, pady=12)
        edit_card.pack(fill=tk.BOTH, expand=True)

        tk.Label(edit_card, text="Type SQL below (press Tab or click Autocomplete for inline suggestion):", font=("Segoe UI", 9), bg=self.colors["bg_side"], fg=self.colors["text_muted"]).pack(anchor="w", pady=(0, 5))
        self.ac_editor = tk.Text(edit_card, height=12, bg=self.colors["terminal_bg"], fg=self.colors["text"], insertbackground="white", font=("Consolas", 12), bd=0)
        self.ac_editor.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self.ac_editor.insert("1.0", "SELECT u.id, u.email, COUNT(o.order_id)\nFROM users u\nJOIN orders o ON ")

        self.ac_editor.bind("<Tab>", lambda e: self.on_autocomplete_pressed(e))

        btn_row = tk.Frame(edit_card, bg=self.colors["bg_side"])
        btn_row.pack(fill=tk.X)

        tk.Button(
            btn_row,
            text="✨ Generate Autocomplete Suggestion",
            font=("Segoe UI", 9, "bold"),
            bg=self.colors["accent"],
            fg="#ffffff",
            bd=0,
            padx=12,
            pady=4,
            cursor="hand2",
            command=lambda: self.on_autocomplete_pressed(None)
        ).pack(side=tk.LEFT, padx=(0, 15))

        self.lbl_ac_latency = tk.Label(btn_row, text="", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["terminal_green"])
        self.lbl_ac_latency.pack(side=tk.LEFT)

        self.refresh_checkpoints()

    def refresh_checkpoints(self):
        checkpoints_dir = Path("checkpoints")
        if not checkpoints_dir.exists():
            checkpoints_dir = Path(src_dir).parent / "checkpoints"

        ckpts = []
        if checkpoints_dir.exists():
            for p in checkpoints_dir.glob("**/sql_slm_best.pt"):
                ckpts.append(str(p))

        if hasattr(self, "ac_ckpt_combo"):
            self.ac_ckpt_combo["values"] = ckpts
            if ckpts and not self.ac_ckpt_combo.get():
                self.ac_ckpt_combo.current(0)
                self.load_selected_checkpoint()

    def load_selected_checkpoint(self):
        if not hasattr(self, "ac_ckpt_combo"):
            return
        path = self.ac_ckpt_combo.get()
        if not path or not Path(path).exists():
            return
        try:
            self.cached_model, config, self.cached_version = AutoModel.from_checkpoint(path)
            tok_path = Path(path).parent / "tokenizer.json"
            if tok_path.exists():
                self.cached_tokenizer = SQLTokenizer.load(tok_path)
            param_count = sum(p.numel() for p in self.cached_model.parameters())
            self.ac_model_status.config(
                text=f"Loaded v{self.cached_version} ({param_count:,} params) [{Path(path).parent.name}]",
                fg=self.colors["terminal_green"]
            )
        except Exception as e:
            self.ac_model_status.config(text=f"Load error: {e}", fg=self.colors["danger"])

    def on_autocomplete_pressed(self, event):
        if self.cached_model is None:
            self.load_selected_checkpoint()
            if self.cached_model is None:
                messagebox.showwarning("Notice", "Please train or select a model checkpoint first.")
                return "break" if event else None

        prompt = self.ac_editor.get("1.0", "end-1c")
        temp = self.ac_temp_var.get()

        t0 = time.time()
        if self.cached_version == 2:
            comp = complete_v2(
                self.cached_model,
                self.cached_tokenizer,
                prompt,
                schema=self.active_schema,
                db_path=self.active_db_path,
                temperature=temp,
                max_tokens=30
            )
        else:
            comp = complete_v1(
                self.cached_model,
                self.cached_tokenizer,
                prompt,
                temperature=temp,
                max_tokens=30
            )
        latency_ms = (time.time() - t0) * 1000.0

        self.ac_editor.insert("end", comp)
        self.lbl_ac_latency.config(text=f"⚡ Latency: {latency_ms:.2f} ms")
        return "break" if event else None

    # ----------------------------------------------------
    # TAB 8: BENCHMARKS
    # ----------------------------------------------------
    def create_benchmarks_tab(self, frame):
        header = tk.Label(frame, text="SQL SLM Benchmark Evaluation Suite", font=("Segoe UI", 18, "bold"), bg=self.colors["bg_dark"], fg=self.colors["text"])
        header.pack(anchor="w", pady=(0, 10))

        btn_row = tk.Frame(frame, bg=self.colors["bg_dark"])
        btn_row.pack(fill=tk.X, pady=(0, 10))

        tk.Button(
            btn_row,
            text="🏆 Benchmark All Checkpoints",
            font=("Segoe UI", 9, "bold"),
            bg=self.colors["accent"],
            fg="#ffffff",
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
            command=self.run_benchmarks_suite
        ).pack(side=tk.LEFT)

        self.create_terminal_log(frame)

    def run_benchmarks_suite(self):
        cmd = [sys.executable, str(Path(src_dir) / "benchmark_autocomplete.py"), "--checkpoint", "all"]
        self.execute_command(cmd, "Running Benchmark Evaluation Suite")

    # ----------------------------------------------------
    # REUSABLE TERMINAL LOG & SUBPROCESS CONTROLLER
    # ----------------------------------------------------
    def create_terminal_log(self, frame):
        log_frame = tk.Frame(frame, bg=self.colors["bg_side"], padx=10, pady=10)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))

        tk.Label(log_frame, text="Console Output:", font=("Segoe UI", 9, "bold"), bg=self.colors["bg_side"], fg=self.colors["text_muted"]).pack(anchor="w", pady=(0, 5))

        self.terminal_text = tk.Text(
            log_frame,
            bg=self.colors["terminal_bg"],
            fg=self.colors["terminal_fg"],
            insertbackground="white",
            font=("Consolas", 10),
            bd=0
        )
        self.terminal_text.pack(fill=tk.BOTH, expand=True)

    def execute_command(self, cmd: List[str], description: str):
        if self.process_active:
            messagebox.showwarning("Process Active", "A task is already executing. Please wait or stop it first.")
            return

        self.process_active = True
        self.status_desc.config(text=f"● Running ({description})", fg=self.colors["accent"])
        if hasattr(self, "btn_kill_train"):
            self.btn_kill_train.config(state=tk.NORMAL)

        if hasattr(self, "terminal_text"):
            self.terminal_text.insert("end", f"\n[+] Executing: {' '.join(cmd)}\n\n")
            self.terminal_text.see("end")

        def target():
            try:
                self.running_process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    cwd=str(Path(src_dir).parent)
                )
                for line in self.running_process.stdout:
                    self.log_queue.put(line)
                self.running_process.wait()
                self.log_queue.put(f"\n[OK] {description} finished.\n")
            except Exception as e:
                self.log_queue.put(f"[!] Error: {e}\n")
            finally:
                self.root.after(0, self.on_process_complete)

        self.running_thread = threading.Thread(target=target, daemon=True)
        self.running_thread.start()

    def kill_active_process(self):
        if self.running_process and self.running_process.poll() is None:
            self.running_process.terminate()
            if hasattr(self, "terminal_text"):
                self.terminal_text.insert("end", "\n[!] Process terminated by user.\n")
            self.on_process_complete()

    def on_process_complete(self):
        self.process_active = False
        self.status_desc.config(text="● Idle", fg=self.colors["terminal_green"])
        if hasattr(self, "btn_kill_train"):
            self.btn_kill_train.config(state=tk.DISABLED)
        self.refresh_checkpoints()

    def poll_log_queue(self):
        while not self.log_queue.empty():
            line = self.log_queue.get_nowait()
            if hasattr(self, "terminal_text"):
                self.terminal_text.insert("end", line)
                self.terminal_text.see("end")
        self.root.after(100, self.poll_log_queue)


def main():
    root = tk.Tk()
    app = SQL_SLM_GUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
