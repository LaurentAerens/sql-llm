# 🗄️ SQL SLM: Hyper-Focused Small Language Model & IntelliSense

An ultra-lightweight, high-performance Causal Transformer Small Language Model (~380,000 parameters) specialized in **SQL autocompletion and schema-aware IntelliSense** using **Identifier Canonicalization** and **Schema Conditioning**.

Built with single-token **KV Caching**, Pre-**RMSNorm**, **SwiGLU**, **Rotary Position Embeddings (RoPE)**, and structural parenthesis/CASE depth tracking.

---

## 🏛️ Architecture Evolution & Versioning

For complete architectural details, formulas, and comparison matrices, see [ARCHITECTURE_VERSIONS.md](ARCHITECTURE_VERSIONS.md).

* **`v1` (Pure Causal Baseline)**: Standalone autoregressive Causal Transformer operating on canonicalized slot tokens (`<T1>`, `<A1>`, `<T1_C1>`) with zero database connection requirement.
* **`v2` (Schema-Conditioned)**: Dual-stream Transformer conditioned on active database schema (tables, columns, foreign keys) via live SQLite connection or DDL schema.

---

## 🚀 Key Features

* **Interactive GUI Control Center (`src/gui.py`):** Full-featured dark-theme desktop studio with multi-source dataset scraper (GitHub, GitLab, Synthetic), token diagnostics, schema inspector, training dashboard, autocomplete playground, and benchmark viewer.
* **Identifier Canonicalization:** Transforms schema-specific names into universal slot tokens (`<T1>`, `<A1>`, `<T1_C1>`), enabling a ~380k parameter model to generalize to any schema.
* **Schema Conditioning (v2):** Connects to live SQLite databases or parses DDL to supply schema context, guaranteeing accurate foreign key joins and column predictions.
* **Single-Token KV Caching:** Sub-millisecond CPU autocompletions for inline ghost-text in code editors.
* **VS Code Integration:** Includes companion `extension/` package (**sql-intellisense-slm**).

---

## 🛠️ Installation

Requirements: Python 3.10+ and PyTorch.

```bash
cd sql-llm
py -3 -m pip install -r requirements.txt
```

---

## 💻 Usage

### 0. Launch GUI Control Center
```bash
py -3 src/gui.py
```

### 1. Collect Dataset & Generate Synthetic Corpus
```bash
# Scrape GitHub + GitLab curated repos and generate synthetic corpus for v1
py -3 src/dataset_collector.py --mode curated --limit 5000 --sources github gitlab synthetic --output data/sql_corpus.txt

# Generate schema-conditioned corpus for v2
py -3 src/dataset_collector.py --mode curated --limit 5000 --schema_prefix --sources github gitlab synthetic --output data/sql_schema_corpus.txt
```

### 2. Train the Model
```bash
# Train v1 (Pure Causal)
py -3 src/train.py --version 1 --model_preset small --epochs 20 --exp_name SQL-v1.0

# Train v2 (Schema-Conditioned)
py -3 src/train.py --version 2 --model_preset small --epochs 20 --exp_name SQL-v2.0
```

### 3. Run Autocomplete CLI
```bash
# Interactive Autocomplete CLI
py -3 src/autocomplete.py --checkpoint checkpoints/SQL-v2.0/sql_slm_best.pt --prompt "SELECT u.id, u.email FROM users u JOIN "

# With SQLite Database Connection
py -3 src/autocomplete.py --checkpoint checkpoints/SQL-v2.0/sql_slm_best.pt --db path/to/database.db --prompt "SELECT u.id FROM users u JOIN "
```

### 4. Run Benchmark Suite
```bash
py -3 src/benchmark_autocomplete.py --checkpoint all
```

---

## 📁 Repository Structure

```text
sql-llm/
├── ARCHITECTURE_VERSIONS.md    # Multi-generation architecture guide & specs
├── README.md
├── requirements.txt
├── settings.local.example
├── data/
│   ├── sql_corpus.txt          # v1 training corpus
│   ├── sql_schema_corpus.txt   # v2 schema-conditioned training corpus
│   └── experiment_loss_comparison.png
├── checkpoints/                # Model checkpoints & histories
├── src/
│   ├── gui.py                  # Tkinter Desktop GUI Control Center
│   ├── model.py                # AutoModel factory & root model aliases
│   ├── tokenizer.py            # SQL Tokenizer with bidirectional canonicalizer
│   ├── schema_engine.py        # SQLite / DDL schema engine & canonical serializer
│   ├── synthetic_generator.py  # Realistic multi-domain SQL generator
│   ├── dataset_collector.py    # Corpus generator CLI
│   ├── train.py                # Unified multi-version training CLI
│   ├── autocomplete.py         # Multi-version autocompletion engine
│   ├── benchmark_autocomplete.py # Benchmark evaluation suite
│   ├── plot_experiments.py     # Multi-experiment loss & perplexity plotter
│   ├── queue_manager.py        # Training queue manager
│   ├── autocomplete_server.py  # Fast JSON stdio daemon for editor extensions
│   ├── v1/                     # Version 1 (Pure Causal SLM)
│   │   ├── model_v1.py
│   │   ├── train_v1.py
│   │   └── autocomplete_v1.py
│   └── v2/                     # Version 2 (Schema-Conditioned SLM)
│       ├── model_v2.py
│       ├── train_v2.py
│       └── autocomplete_v2.py
└── extension/
    ├── package.json            # sql-intellisense-slm manifest
    ├── extension.js            # Inline completion provider
    └── README.md
```

---

## 📜 License

This project is licensed under the GNU General Public License v3.0.

