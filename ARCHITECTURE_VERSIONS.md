# 📐 SQL SLM Architecture Evolution & Version Guide

This document provides a comprehensive technical reference for the two architectural generations of **SQL SLM** (`v1` and `v2`), detailing their motivation, representations, neural components, training objectives, and capabilities.

---

## 📊 High-Level Comparison Matrix

| Feature | **v1 (Pure Causal SLM)** | **v2 (Schema-Conditioned SLM)** |
| :--- | :--- | :--- |
| **Paradigm** | Causal Autoregressive Sequence Modeling | Dual-Input Schema-Conditioned Modeling |
| **Database Connection** | None (Operates standalone on SQL code) | Live SQLite DB / DDL Schema Introspector |
| **Tokenizer** | SQL Keywords + Canonical Slots (~299 tokens) | SQL Keywords + Canonical Slots + Schema Tokens (~299 tokens) |
| **Input Representation** | $\mathbf{x}_t = \mathbf{e}_{\text{tok}}(w_t) + \mathbf{e}_{\text{depth}}(d_t)$ | $\mathbf{x}_t = \mathbf{e}_{\text{tok}}(w_t) + \mathbf{e}_{\text{depth}}(d_t) + \mathbf{e}_{\text{seg}}(s_t)$ |
| **Positional Encoding** | Rotary Position Embeddings (**RoPE**) | Rotary Position Embeddings (**RoPE**) |
| **Layer Normalization** | Pre-normalization **RMSNorm** | Pre-normalization **RMSNorm** |
| **FFN Activation** | **SwiGLU** (Gated Linear Unit) | **SwiGLU** (Gated Linear Unit) |
| **Attention Stability** | **QK-Norm** + Scaled Dot-Product | **QK-Norm** + Scaled Dot-Product |
| **KV Caching** | Single-token $\mathcal{O}(1)$ step KV cache | Prefix Schema KV Cache + Autoregressive Step Cache |
| **Auxiliary Heads** | Depth Prediction Head ($P(d_{t+1})$) | Depth Prediction Head ($P(d_{t+1})$) |
| **Primary Capability** | Fast causal syntax & SQL grammar baseline | Schema-aware multi-table JOINs, foreign keys, & columns |

---

## 🏛️ Version Deep Dives

### ⚡ Version 1: Pure Causal Canonical SLM
* **Directory**: `src/v1/` (`model_v1.py`, `train_v1.py`, `autocomplete_v1.py`)
* **Concept**: Autoregressive causal language model trained on slot-anonymized SQL tokens.

```mermaid
flowchart LR
    Token["Token IDs (wt)"] --> Emb["Embedding (wte + depth_emb)"]
    Emb --> Transformer["Transformer Blocks (RMSNorm + SwiGLU + RoPE + QK-Norm)"]
    Transformer --> Head["LM Head -> P(w_next)"]
```

#### Key Characteristics:
- Requires zero database connection or schema inputs.
- The bidirectional canonicalizer deterministically maps user variables to universal slots (`users` $\to$ `<T1>`, `u` $\to$ `<A1>`, `u.id` $\to$ `<A1>.<T1_C1>`).
- Sub-millisecond inference time on CPU with single-token KV caching.

---

### 🔄 Version 2: Schema-Conditioned Transformer
* **Directory**: `src/v2/` (`model_v2.py`, `train_v2.py`, `autocomplete_v2.py`)
* **Concept**: Ingests active database schema metadata (tables, columns, foreign keys) alongside code stream tokens.

$$\mathbf{x}_t = \mathbf{e}_{\text{token}}(w_t) + \mathbf{e}_{\text{depth}}(d_t) + \mathbf{e}_{\text{segment}}(s_t)$$

```mermaid
flowchart TD
    subgraph "Inputs"
        Schema["Schema Context: [SCHEMA] <T1>(<T1_C1>...) [FK] <T2_C2>-><T1_C1> [/SCHEMA]"]
        Query["SQL Stream: SELECT <A1>.<T1_C1> FROM <T1> <A1> JOIN "]
    end

    Schema --> Seg0["Segment 0 Embeddings"]
    Query --> Seg1["Segment 1 Embeddings"]

    Seg0 --> Model["v2 Transformer Block"]
    Seg1 --> Model

    Model --> Output["Next Token Prediction (e.g. <T2> <A2> ON <A1>.<T1_C1> = <A2>.<T2_C2>)"]
```

#### Key Improvements:
- **Foreign Key Join Accuracy**: Accurately pairs matching columns across foreign keys when autocompleting `JOIN ... ON ...`.
- **Live Database Support**: Connects to active SQLite database or parses `.sql` DDL scripts.
- **Prefix KV-Caching**: Encodes schema context once into KV-cache and reuses it for instant interactive ghost-text typing.

