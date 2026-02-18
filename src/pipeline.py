import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from itertools import combinations
from typing import List, Dict

from src.config import MODELS_DIR
from src.preprocessing import TextPreprocessor
from src.feature_engineering import FeatureEngineer
from src.evaluation import Evaluator

class InferencePipeline:
    def __init__(self):
        self.ranker = None
        self.feature_engineer = None
        self.gibberish_detector = None
        self.preprocessor = None
        self.is_loaded = False

    def load_artifacts(self):
        """
        Loads all saved models and preprocessors.
        """
        print("Loading models for inference...")
        try:
            self.ranker = joblib.load(MODELS_DIR / "ranker_model.pkl") 
            # Note: Model wrapper might need to be imported if pickle requires class definition
            # joblib stores object, so importing src.model.ReviewRanker is needed in scope
            
            self.feature_engineer = joblib.load(MODELS_DIR / "feature_engineer.joblib")
            self.gibberish_detector = joblib.load(MODELS_DIR / "gibberish_detector.pkl")
            
            self.preprocessor = TextPreprocessor(gibberish_model=self.gibberish_detector)
            self.is_loaded = True
            print("Models loaded successfully.")
        except FileNotFoundError as e:
            print(f"Error loading models: {e}")
            raise e

    def preprocess(self, reviews: List[Dict]) -> pd.DataFrame:
        """
        Converts raw dicts to DataFrame and runs preprocessing.
        """
        df = pd.DataFrame(reviews)
        
        # Apply text cleaning
        processed_data = df['review_text'].apply(lambda x: self.preprocessor.preprocess_review(x))
        processed_df = pd.DataFrame(processed_data.tolist())
        
        df = pd.concat([df, processed_df], axis=1)
        
        # Filter gibberish/non-english (or flag them to rank last)
        # Strategy: Keep them but mark heavily down later? 
        # For now, let's keep them in DF but maybe give them -infinity score or filter.
        # We will filter out completely for ranking, or return them at the bottom.
        
        return df

    def _generate_inference_pairs(self, df: pd.DataFrame, feature_cols: List[str]):
        """
        Generates pairs for all items against all items (or a subset) to determine ranking.
        For N items, we make N*(N-1) comparisons or N*(N-1)/2 unique pairs.
        We want to score each item.
        Method: Score(A) = sum(P(A > B)) for all B != A.
        """
        indices = df.index.tolist()
        pairs = list(combinations(indices, 2))
        
        paiwise_rows = []
        pair_mapping = [] # to map back which index corresponds to which row
        
        for i, j in pairs:
            # (i, j)
            row_a = df.loc[i, feature_cols].values.astype(float)
            row_b = df.loc[j, feature_cols].values.astype(float)
            
            diff_feat = row_a - row_b
            
            # Predict P(A > B)
            # We add to list
            paiwise_rows.append(diff_feat)
            pair_mapping.append((i, j))
            
            # We also implicitly have (j, i) which is -diff_feat
            # But the model makes specific prediction, usually monotonic but check.
            # Let's just predict for (A, B) and imply (B, A) = 1 - P(A > B) if calibrated, 
            # or just run both for robustness/symmetry.
            # Running both is safer for RF.
            
            paiwise_rows.append(row_b - row_a)
            pair_mapping.append((j, i))
            
        return np.array(paiwise_rows), pair_mapping

    def rank_reviews(self, reviews: List[Dict], product_id: str = "unknown") -> List[Dict]:
        """
        End-to-end ranking for a list of reviews.
        """
        if not reviews:
            return []
            
        if not self.is_loaded:
            self.load_artifacts()
            
        df = self.preprocess(reviews)
        
        # Split valid vs invalid (gibberish)
        valid_df = df[(df['is_english']) & (~df['is_gibberish'])].copy()
        invalid_df = df[~((df['is_english']) & (~df['is_gibberish']))].copy()
        
        if valid_df.empty:
            return invalid_df.to_dict(orient='records')
            
        # Feature Engineering
        # We need to make sure we don't refit TF-IDF, just transform
        valid_df = self.feature_engineer.extract_features(valid_df)
        
        feature_cols = [
            'word_count', 'char_count', 'sentence_count', 'avg_word_length',
            'caps_ratio', 'exclamation_count', 'question_count', 'readability_score',
            'sentiment_polarity', 'sentiment_subjectivity', 'sentiment_compound',
            'tfidf_mean', 'tfidf_max', 'unique_word_ratio'
            # Note: 'log_votes' needs 'total_votes' which might be 0 for new reviews.
            # We should probably handle it. If input has votes, use them. If not, 0.
        ]
        
        # Ensure columns exist, fill with 0 if missing (e.g. votes)
        if 'total_votes' not in valid_df.columns:
             valid_df['total_votes'] = 0
             valid_df['helpful_votes'] = 0
        
        valid_df['log_votes'] = np.log1p(valid_df['total_votes'].astype(float))
        feature_cols.append('log_votes')

        # Generate Pairs
        # If only 1 review, return basic
        if len(valid_df) == 1:
            valid_df['ranking_score'] = 1.0
            return valid_df.to_dict(orient='records') + invalid_df.to_dict(orient='records')

        X_diff, pair_mapping = self._generate_inference_pairs(valid_df, feature_cols)
        
        # Predict
        # We assume the model was trained with features named 'X_diff' or similar?
        # RF doesn't care about column names if passed as array, but if passed as DF it might.
        # The training code passed DataFrame with feature names.
        # If we pass numpy array, we lose feature names.
        # Let's verify model input. src/model.py wraps sklearn.
        # It's safer to pass DataFrame with expected column names.
        
        feature_names = [f"{c}_diff" for c in feature_cols]
        X_diff_df = pd.DataFrame(X_diff, columns=feature_names)
        
        # Returns probability of class 1 (A > B)
        probs = self.ranker.predict_proba(X_diff_df)[:, 1]
        
        # Aggregate scores
        scores = {idx: 0.0 for idx in valid_df.index}
        
        for (i, j), prob in zip(pair_mapping, probs):
            scores[i] += prob
            
        # Normalize scores
        max_score = len(valid_df) - 1
        if max_score > 0:
             valid_df['ranking_score'] = valid_df.index.map(scores) / max_score
        else:
             valid_df['ranking_score'] = 0
             
        # Sort
        valid_df = valid_df.sort_values(by='ranking_score', ascending=False)
        
        # Combine valid and invalid (append invalid at bottom)
        result = valid_df.to_dict(orient='records') + invalid_df.to_dict(orient='records')
        
        return result

# Singleton instance
pipeline = InferencePipeline()
