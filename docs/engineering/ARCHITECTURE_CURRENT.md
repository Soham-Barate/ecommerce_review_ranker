# Current Architecture (Pre-Rehabilitation Baseline)

Snapshot of `Soham-Barate/ecommerce_review_ranker` at commit `d306a4e` (`master`).

```mermaid
flowchart TD
    A["src/data_loader.py<br/>Faker Synthetic Data (2,000 rows)"] --> B["data/raw/reviews.csv"]
    B --> C["src/train.py"]
    C --> D["MarkovGibberishDetector<br/>(uncalibrated threshold -100)"]
    C --> E["FeatureEngineer<br/>(dense TF-IDF + leaked log_votes)"]
    E --> F["PairwiseGenerator<br/>(all pairs BEFORE split)"]
    F --> G["train_test_split<br/>(leaks reviews & products)"]
    G --> H["RandomForestClassifier<br/>(models/ranker_model.pkl)"]
    C --> I["models/feature_engineer.joblib<br/>models/gibberish_detector.pkl"]

    I --> J["src/pipeline.py<br/>(O(N^2) pairs, ignores product_id)"]
    H --> J
    J --> K["app/inference_api.py<br/>(FastAPI, broken /health, leaks exceptions)"]
    J --> L["app/streamlit_app.py<br/>(Single-page UI, stringified scores)"]
```

## Module Map (Baseline)

| Path | Responsibility | Key Issues |
|---|---|---|
| `src/config.py` | Path constants & magic hyperparameters | Uncalibrated `GIBBERISH_THRESHOLD = -5.0`, unused `os`, side-effect `mkdir` on import |
| `src/data_loader.py` | Faker synthetic review generator | Generates fake heuristic target; no real data ingestion |
| `src/preprocessing.py` | Language detect, gibberish, profanity, lemmatize | NLTK download on import; inconsistent keys (`text` vs `cleaned_text`) |
| `src/gibberish_detector.py` | Character bigram Markov model | Threshold `-100.0` unreachable; raw `pickle` |
| `src/sentiment_analysis.py` | TextBlob + VADER wrapper | Functional, slow per-row `.apply()` |
| `src/feature_engineering.py` | Structural, readability, sentiment, TF-IDF, target | Target leakage (`log_votes`), dense `.toarray()`, index misalignment, batch-max scaling |
| `src/pairwise_generator.py` | All-pairs difference vectors within product | Pure Python loops, run before splitting |
| `src/model.py` | `RandomForestClassifier` wrapper | Only 1 model family; no LTR / linear / GBDT baselines |
| `src/evaluation.py` | Classification + NDCG + Spearman | `np.asfarray` broken on NumPy 2.0; missing MAP/MRR/P@K/R@K/CIs |
| `src/train.py` | Training script | Leaks target, fits preprocessors before split, no ranking eval |
| `src/pipeline.py` | Singleton inference pipeline | O(N²) pairs, ignores `product_id`, index misalignment, unverified loads |
| `app/inference_api.py` | FastAPI serving layer | Masking startup failure, raw exception leaks, unbounded requests |
| `app/streamlit_app.py` | Streamlit UI | External icon, broken chart types, missing `product_id`, no analytics tabs |
| `demo.py` | Local demo client | Hardcoded Windows `cwd` |
| `verify_pipeline.py` | Smoke script | Broken `sys.path`, no assertions |
| `notebooks/*.ipynb` | 3 unexecuted EDA/FE/Modeling notebooks | No outputs, rely on synthetic data |
