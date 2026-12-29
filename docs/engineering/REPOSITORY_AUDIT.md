# Repository Forensics & Baseline Audit

**Repository:** `Soham-Barate/ecommerce_review_ranker`  
**Audit Branch:** `engineering/complete-rehabilitation` (branched from `master` at `d306a4e`)  
**Audit Date:** 2026-12-29  
**Audited Codebase Size:** 1,299 lines across 17 Python files, 3 Jupyter notebooks, 1 CSV dataset (2,000 synthetic rows), 3 binary model artifacts (4.6 MB total), 12 committed `.pyc` files.

## 1. Environment & Skill Availability

### Available Capabilities
- **Toolchain:** Python 3.12.16, `pip` 26.3, `pytest`, `ruff`, `mypy`, Docker 29.10.0, Node.js 22 / `npm`, `git`, `gh` CLI.
- **Installed Python Packages (global):** `fastapi`, `pydantic`, `uvicorn`, `playwright`, `selenium` (ML packages like `pandas`, `scikit-learn`, `lightgbm`, `duckdb`, `streamlit` are **not** installed globally; an isolated `.venv` will be created for project dependencies).
- **Network Access:** PyPI and HuggingFace (`McAuley-Lab/Amazon-Reviews-2023`) reachable (HTTP 200 / 307).
- **Installed Session Skills:** `a11y-debugging`, `android-cli`, `chrome-devtools`, `cookie-debugging`, `debug-optimize-lcp`, `gdrive`, `github`, `gmail`, `google-antigravity-sdk`, `inspect-in-devtools`, `memory-leak-debugging`, `troubleshooting`, `agy-customizations`, `antigravity-guide`, `env-setup`, `generative_ui`, `migrate-workflows`, `web-app-development`.

### Unavailable Requested Skills (Alternatives Used)
- REA, Gravitas, Superpowers, Everything Claude Code, Matt Pocock Skills, Trail of Bits skills, DuckDB skill, Playwright skill, UI/UX Pro Max, Impeccable, Design Taste Frontend, Web Design Guidelines are **not installed** in this session.
- **Mitigation:** Applied direct static/dynamic code inspection, `ruff` (including `S`/bandit rules where applicable), `mypy`, `pytest`, Playwright Python (already installed in environment), DuckDB SQL analytics, `web-app-development` guidance, and `chrome-devtools` / `a11y-debugging` where applicable. No global Antigravity configuration was modified.

## 2. Git History & Repository Hygiene

| Commit | Date | Author | Summary |
|---|---|---|---|
| `b070034` | 2026-02-18 | Soham Barate | Initial commit (39 files, including 12 `.pyc` files, 4.6 MB binary models, synthetic `reviews.csv`) |
| `d306a4e` | 2026-02-18 | Soham Barate | Add Streamlit Frontend (`app/streamlit_app.py`, updated `demo.py`, `README.md`, `requirements.txt`) |

**Hygiene Defects:**
- No `.gitignore` file exists; 12 Python 3.13 bytecode files (`app/__pycache__/*.pyc`, `src/__pycache__/*.pyc`) are committed to Git.
- No `LICENSE` file exists (though `README.md` claims MIT).
- No `pyproject.toml`, test suite (`tests/`), CI workflow (`.github/workflows/`), `docker-compose.yml`, `MODEL_CARD.md`, `CONTRIBUTING.md`, or `CHANGELOG.md`.
- Binary model artifacts (`models/*.pkl`, `models/*.joblib`) lack metadata, version tags, feature schemas, hashes, or training dataset provenance.
- `README.md` contains placeholder clone URL (`yourusername/ecommerce_review_ranker.git`).

## 3. Baseline Static & Execution Verification

### Static Lint (`ruff check src app demo.py verify_pipeline.py`)
- **Result:** 65 errors (47 auto-fixable, including unused imports, bare `except:`, blind `Exception` catches, duplicate `import nltk`, deprecated `typing.List`/`Dict`, implicit `Optional`).

### Execution Baseline
- Existing test command: none (`pytest` has 0 collected tests). `verify_pipeline.py` only prints `"Pipeline Test Passed."` with no assertions and catches all exceptions without exiting non-zero.
- Global Python lacks `pandas`, `numpy`, `scikit-learn`, `streamlit`, `textstat`, `nltk`, `vaderSentiment`, `textblob`, `langdetect`, `better-profanity`.

## 4. Critical Defects Discovered (Full Forensics)

### A. Data, Target & Scientific Validity
1. **Direct Target Leakage (`src/feature_engineering.py:68-69`, `src/train.py:64`, `src/pipeline.py:134`):**  
   `relevance_score = 0.7 * helpful_ratio + 0.3 * (log_votes / (log_votes.max() + 1))`. `log_votes` is literally a component of the target AND an input feature to the ranker model. Worse, `log_votes.max()` is computed over whatever batch is passed at both train and inference time (batch-dependent target scaling).
2. **Synthetic Data Presented as Benchmark (`src/data_loader.py:14-96`, `data/raw/reviews.csv`):**  
   `data/raw/reviews.csv` contains 2,000 Faker-generated reviews (random English words like `"During open model how."`) where `helpful_votes` is synthetically generated using `is_detailed and len(text.split()) > 30`. Training on this teaches the generator's heuristic, not real user helpfulness.
3. **Train/Test Leakage via Pairwise Split (`src/train.py:68-78`):**  
   Pairs are generated *across the entire dataset* before `train_test_split(X, y, test_size=0.2)`. The same review (and same product) appears in both training and test sets, massively inflating pairwise accuracy.
4. **Preprocessor / Feature Fit Leakage (`src/train.py:38,53`):**  
   Both `MarkovGibberishDetector` and `TfidfVectorizer` are fitted on the full dataset before splitting.
5. **Inadequate Evaluation (`src/train.py:85-92`, `src/evaluation.py:18,32-66`):**  
   Training script only reports pairwise binary classification metrics—no NDCG@5/10, MAP, MRR, Precision@K, Recall@K, or baseline comparisons. Additionally, `src/evaluation.py:18` uses `np.asfarray`, which was **removed in NumPy 2.0**. `precision_score`/`recall_score`/`f1_score` lack `zero_division` handling.
6. **Hardcoded Placeholder Gibberish Threshold (`src/config.py:25`, `src/gibberish_detector.py:15`):**  
   `MarkovGibberishDetector.threshold` defaults to `-100.0` and is never calibrated during training! Since the minimum possible per-bigram log-prob penalty is `-10.0`, **`is_gibberish()` can never return `True`**.
7. **Index Misalignment Bug (`src/feature_engineering.py:39`, `src/pipeline.py:51`):**  
   `pd.concat([df, sentiment_df], axis=1)` concatenates a possibly filtered `df` (non-contiguous index) with a freshly indexed `0..N-1` DataFrame, producing misaligned rows and `NaN` values silently!

### B. Preprocessing, Feature Engineering & Performance
8. **Dense Matrix Materialization (`src/feature_engineering.py:51-52`):**  
   Calls `tfidf_matrix.toarray()` twice to compute row mean and max, converting sparse matrices (5,000 cols) to dense arrays and causing O(N × V) memory blowup.
9. **Inconsistent Preprocessing Schema (`src/preprocessing.py:69,79,97-102`):**  
   Returns key `"text"` on empty/non-English inputs and `"cleaned_text"` on valid English inputs—a latent `KeyError` bug.
10. **Side-Effect NLTK Downloads at Import Time (`src/preprocessing.py:11-17`):**  
    Downloads `stopwords`, `wordnet`, `omw-1.4`, `punkt` synchronously during module import. Fails in offline/restricted environments and slows startup. Also `import nltk` is duplicated on lines 2–3.
11. **Quadratic Inference Pair Generation (`src/pipeline.py:60-94,142-162`):**  
    Generates all `N*(N-1)` directed pairs in pure Python loops with `df.loc[i, ...]` inside the loop (both slow and O(N²)). For 500 reviews that is 249,500 DataFrame-backed predictions!
12. **Product ID Ignored During Inference (`src/pipeline.py:96-177`):**  
    `rank_reviews()` accepts a `product_id` argument that is never used and never enforces that reviews in a batch belong to the same product. Mixed-product reviews are silently compared against each other.
13. **Zero-Length / Non-Positive Edge Cases (`src/pipeline.py:112-113,138-140`):**  
    When all reviews are invalid (gibberish/non-English), returns records *without* `ranking_score`. When `len(valid_df) == 1`, assigns `ranking_score = 1.0` without assigning `ranking_score` to invalid rows.
14. **Duplicate/Unused Logic & Dead Dependencies (`requirements.txt`):**  
    `spacy`, `fasttext-wheel`, `symspellpy`, `shap`, `mlflow`, `matplotlib`, `seaborn`, `jupyter` are listed as runtime dependencies despite never being used in `src/` or `app/`. `fasttext-wheel` frequently fails to build on Python 3.12+/ARM/slim Linux images.

### C. API, Dashboard, Security & Deployment
15. **Hardcoded Windows Path (`demo.py:16`):**  
    `cwd=r"d:\Soham_1\ecommerce_review_ranker"` breaks on Linux/macOS and any other checkout location.
16. **Readiness / Startup Failure Masking (`app/inference_api.py:33-45`):**  
    Startup catches all exceptions and continues running; `/health` always returns HTTP 200 `{"status": "healthy", "model_loaded": false}` even when model artifacts are missing or corrupted. Uses deprecated `@app.on_event("startup")` instead of FastAPI `lifespan`.
17. **Internal Exception Disclosure (`app/inference_api.py:64-65`, `app/streamlit_app.py:146-147`):**  
    Returns raw `str(e)` to API clients (leaking internal paths, schema details, library versions).
18. **Missing Request Validation & Resource Controls (`app/inference_api.py:20-28,48`):**  
    Unbounded `List[ReviewInput]`, unbounded `review_text` length, negative `helpful_votes`/`total_votes` allowed, `helpful_votes > total_votes` allowed, rating not bounded to `[1, 5]`, no request correlation ID, no latency telemetry, deprecated Pydantic `.dict()`.
19. **Unsafe Deserialization Surface (`src/gibberish_detector.py:82-84`, `src/pipeline.py:27-32`):**  
    Uses raw `pickle.load` / `joblib.load` on unverified artifact files with no SHA-256 integrity manifest or schema verification.
20. **Insecure & Fragile Container (`Dockerfile:1-25`):**  
    Runs as `root`, uses unpinned `requirements.txt`, targets EOL-approaching `python:3.9-slim`, copies the entire context (no `.dockerignore`), lacks `HEALTHCHECK`, and downloads NLTK data unconditionally as root.
21. **External Icon Dependency & Fragile UI (`app/streamlit_app.py:51,123-144`):**  
    Loads an external Amazon icon URL (trademarked + breaks offline/air-gapped). Converts `ranking_score` to formatted string *before* passing to `ProgressColumn` and `st.bar_chart` (breaking numeric charting!). Missing `product_id` in demo reviews and input form.
22. **Broken `sys.path` Manipulation (`verify_pipeline.py:3`):**  
    `Path(__file__).resolve().parent.parent` points *above* the repo root, so `from src.pipeline import pipeline` fails when executed directly from repo root unless `PYTHONPATH=.` is set.
