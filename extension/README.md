# 🗄️ SQL IntelliSense SLM (VS Code Extension)

Ultra-lightweight local Small Language Model (SLM) inline ghost-text code completion and IntelliSense for SQL, powered by PyTorch and KV caching.

## Features
- **Instant Ghost-Text Suggestions:** Single-token KV caching generates inline SQL completions in sub-millisecond speeds.
- **Identifier Canonicalization:** Works across any database schema using universal slot substitution.
- **Schema-Conditioned:** Connects to your local SQLite database or DDL file to suggest valid foreign-key joins and table columns.
- **100% Offline & Private:** Zero cloud dependencies or telemetry.

## Configuration
- `sql-slm.pythonPath`: Path to Python executable (default: `python`).
- `sql-slm.modelPath`: Path to `.pt` checkpoint file (default: `checkpoints/SQL-v2.0/sql_slm_best.pt`).
- `sql-slm.dbPath`: Path to active SQLite database file for schema conditioning.
- `sql-slm.maxTokens`: Maximum tokens to complete (default: `40`).

