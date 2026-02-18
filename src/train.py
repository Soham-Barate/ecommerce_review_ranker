import pandas as pd
import joblib
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR
from src.data_loader import generate_synthetic_data
from src.preprocessing import TextPreprocessor
from src.gibberish_detector import MarkovGibberishDetector
from src.feature_engineering import FeatureEngineer
from src.pairwise_generator import PairwiseGenerator
from src.model import ReviewRanker
from src.evaluation import Evaluator
from sklearn.model_selection import train_test_split

def run_training_pipeline():
    print("Starting Training Pipeline...")
    
    # 1. Load/Generate Data
    data_path = RAW_DATA_DIR / "reviews.csv"
    if not data_path.exists():
        print("Generating data...")
        df = generate_synthetic_data(n_samples=2000, output_path=data_path)
    else:
        print("Loading data...")
        df = pd.read_csv(data_path)
        
    # 2. Text Preprocessing
    print("Preprocessing text...")
    gibberish_detector = MarkovGibberishDetector()
    # Ideally train gibberish detector on clean corpus, here using simple heuristic or skipping training for demo
    # For robustness, let's train it on specific clean subset if available, or just verify basics.
    # We will assume pre-trained or train on current valid texts (naive).
    valid_texts = [t for t in df['review_text'] if isinstance(t, str) and len(t) > 20]
    gibberish_detector.train(valid_texts[:500]) # train on first 500
    
    preprocessor = TextPreprocessor(gibberish_model=gibberish_detector)
    
    # Apply preprocessing (can be slow, using apply)
    # We only really need 'cleaned_text' for feature engineering if using simple stats
    # But current feature engineer uses raw 'review_text' mainly.
    # Let's filter out gibberish first.
    
    df['is_gibberish'] = df['review_text'].apply(lambda x: gibberish_detector.is_gibberish(str(x)))
    print(f"Gibberish reviews found: {df['is_gibberish'].sum()}")
    df = df[~df['is_gibberish']].copy()
    
    # 3. Feature Engineering
    fe = FeatureEngineer()
    df_features = fe.extract_features(df)
    
    # Save feature engineer state (TF-IDF)
    # joblib.dump(fe, MODELS_DIR / "feature_engineer.pkl") 
    # Current FE wrapper creates tfidf inside. We should save it.
    
    # 4. Pairwise Data Generation
    feature_cols = [
        'word_count', 'char_count', 'sentence_count', 'avg_word_length',
        'caps_ratio', 'exclamation_count', 'question_count', 'readability_score',
        'sentiment_polarity', 'sentiment_subjectivity', 'sentiment_compound',
        'tfidf_mean', 'tfidf_max', 'unique_word_ratio', 'log_votes'
    ]
    
    gen = PairwiseGenerator(feature_cols=feature_cols)
    pairwise_df = gen.create_pairs(df_features)
    
    if pairwise_df.empty:
        print("Not enough data to generate pairs!")
        return

    # 5. Train/Test Split
    X = pairwise_df[[c + "_diff" for c in feature_cols]]
    y = pairwise_df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 6. Model Training
    ranker = ReviewRanker()
    ranker.train(X_train, y_train)
    
    # 7. Evaluation
    y_pred = ranker.predict(X_test)
    metrics = Evaluator.classification_metrics(y_test, y_pred)
    print("Classification Metrics:", metrics)
    
    # Ranking Evaluation (NDCG) needs regrouping by product
    # We need to simulate ranking prediction on test set products
    # This is complex with pairwise split. 
    # Simplified: We just report classification accuracy here.
    
    # 8. Save Artifacts
    ranker.save(MODELS_DIR / "ranker_model.pkl")
    joblib.dump(fe, MODELS_DIR / "feature_engineer.joblib")
    joblib.dump(gibberish_detector, MODELS_DIR / "gibberish_detector.pkl")
    
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    run_training_pipeline()
