import pandas as pd
import numpy as np
import textstat
from sklearn.feature_extraction.text import TfidfVectorizer
from src.sentiment_analysis import SentimentAnalyzer
from datetime import datetime

class FeatureEngineer:
    def __init__(self):
        self.sentiment_analyzer = SentimentAnalyzer()
        self.tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
        self.is_fitted = False

    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extracts all relevance and sentiment features.
        Expects 'review_text' and 'cleaned_text' (optional) columns.
        """
        print("Extracting features...")
        df = df.copy()
        
        # 1. Structural/Relevance Features
        df['word_count'] = df['review_text'].apply(lambda x: len(str(x).split()))
        df['char_count'] = df['review_text'].apply(lambda x: len(str(x)))
        df['sentence_count'] = df['review_text'].apply(lambda x: textstat.sentence_count(str(x)))
        df['avg_word_length'] = df['char_count'] / (df['word_count'] + 1)
        
        df['caps_ratio'] = df['review_text'].apply(lambda x: sum(1 for c in str(x) if c.isupper()) / (len(str(x)) + 1))
        df['exclamation_count'] = df['review_text'].apply(lambda x: str(x).count('!'))
        df['question_count'] = df['review_text'].apply(lambda x: str(x).count('?'))
        
        # Readability
        df['readability_score'] = df['review_text'].apply(lambda x: textstat.flesch_reading_ease(str(x)))

        # 2. Sentiment Features
        print("Running sentiment analysis...")
        sentiments = df['review_text'].apply(lambda x: self.sentiment_analyzer.analyze(x))
        sentiment_df = pd.DataFrame(sentiments.tolist())
        df = pd.concat([df, sentiment_df], axis=1)

        # 3. TF-IDF Richness
        print("Calculating TF-IDF richness...")
        if not self.is_fitted:
            tfidf_matrix = self.tfidf.fit_transform(df['review_text'].fillna(""))
            self.is_fitted = True
        else:
            tfidf_matrix = self.tfidf.transform(df['review_text'].fillna(""))
            
        # Calculate mean/max TF-IDF score per document
        # This is a proxy for "information density" or "uniqueness"
        df['tfidf_mean'] = np.mean(tfidf_matrix.toarray(), axis=1) # Note: expensive for large data, ok for <10k
        df['tfidf_max'] = np.max(tfidf_matrix.toarray(), axis=1)
        
        # Unique word ratio
        df['unique_word_ratio'] = df['review_text'].apply(lambda x: len(set(str(x).split())) / (len(str(x).split()) + 1))

        # 4. Target Label Engineering
        # Relevance Score (Pseudo-Ground Truth)
        # Combine Helpful Ratio, Rating alignment, and Length (heuristic)
        # Normalizing votes by age is tricky without precise crawling time, 
        # so we'll just use raw ratio + smoothing.
        
        df['helpful_ratio'] = df['helpful_votes'] / (df['total_votes'] + 1)
        
        # Weighted metric: 
        # 0.7 * Helpful Ratio + 0.3 * (Log(Total Votes) normalized)
        # This rewards high helpfulness ratio, but gives a boost to reviews with MANY votes
        df['log_votes'] = np.log1p(df['total_votes'])
        df['relevance_score'] = (0.7 * df['helpful_ratio']) + (0.3 * (df['log_votes'] / (df['log_votes'].max() + 1)))
        
        return df

if __name__ == "__main__":
    # Test
    from src.data_loader import generate_synthetic_data
    df = generate_synthetic_data(n_samples=100)
    fe = FeatureEngineer()
    df_features = fe.extract_features(df)
    print(df_features[['word_count', 'readability_score', 'sentiment_compound', 'relevance_score']].head())
