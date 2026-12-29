# Target Architecture (v2.0)

```mermaid
flowchart LR
    subgraph Data["1. Data & Validation Layer"]
        SRC["Amazon Reviews 2023<br/>(All_Beauty.jsonl.gz)"] --> ING["pipelines/ingest.py<br/>SHA-256 + Dedup + Sampling"]
        ING --> DDB["DuckDB + Parquet<br/>(data/processed/)"]
        DDB --> VAL["src/validation/<br/>Quality Profiler + Hard Gates"]
    end

    subgraph ML["2. Leakage-Safe ML Pipeline"]
        VAL --> SPL["src/ranking/splitter.py<br/>GroupShuffleSplit (product_id)"]
        SPL --> PREP["src/preprocessing/<br/>Calibrated Markov + VADER + Readability"]
        PREP --> FE["src/features/engineering.py<br/>Fit on Train · Sparse CSR TF-IDF"]
        FE --> MOD["src/models/rankers.py<br/>Ridge · Logistic · RF · LGB Reg · LambdaMART"]
        MOD --> EVAL["src/evaluation/<br/>NDCG@5/10 · MAP · MRR · PairAcc · Bootstrap CIs"]
        MOD --> ART["artifacts/<br/>manifest.json + SHA-256"]
        EVAL --> EXP["experiments/runs/<br/>Versioned JSON Registry"]
    end

    subgraph Serving["3. Serving & Analytical UX"]
        ART --> SVC["src/inference/service.py<br/>O(N) · Product Isolation · TreeSHAP"]
        SVC --> API["app/api/main.py<br/>FastAPI · /health/live · /health/ready · /v1/rank"]
        SVC --> UI["app/dashboard/streamlit_app.py<br/>6-Tab Analytical Workbench"]
        DDB --> UI
        EXP --> UI
    end
```

## Architectural Decisions & Trade-offs

| Decision | Choice | Rationale |
|---|---|---|
| Analytical storage | **DuckDB + Parquet** | Single-process vectorized SQL analytics, zero JVM/cluster overhead, ideal for 25k–10M review workloads. Rejected Spark/Kafka/Airflow as unjustified bloat. |
| Primary LTR model | Selected by validation NDCG@5 (`lightgbm_lambdamart` / `lightgbm_regressor` / baselines compared fairly) | Genuine IR NDCG optimization + native exact TreeSHAP explanations (`pred_contrib=True`) + deterministic O(N) inference. |
| Serving complexity | **O(N)** pointwise/listwise/linear-pairwise (or bounded **O(N·K)** anchor RF) | Eliminates O(N²) pure-Python pair generation bottleneck from v1.0. |
| Preprocessing | **Zero NLTK / zero import-time downloads** | Pure-Python readability, bundled VADER lexicon, sklearn English stopwords, deterministic `langdetect` seed. |
| Gibberish serialization | **JSON** (`gibberish_detector.json`) | Removes unnecessary `pickle.load` surface for Markov bigram table. |
| Artifact integrity | **SHA-256 `manifest.json`** | Tampered or partial bundles fail closed at startup and return HTTP 503 on `/health/ready`. |
| Experiment tracking | **Versioned JSON files** (`experiments/runs/`) | Zero-server reproducible registry capturing git SHA, config hash, dataset SHA-256, seeds, env versions, metrics, CIs, ablations, and bias reports. |
