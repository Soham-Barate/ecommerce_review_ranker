import pandas as pd
import numpy as np
from itertools import combinations
from tqdm import tqdm

class PairwiseGenerator:
    def __init__(self, feature_cols: list):
        self.feature_cols = feature_cols

    def create_pairs(self, df: pd.DataFrame, target_col: str = 'relevance_score', product_col: str = 'product_id'):
        """
        Generates pairwise data from the feature dataframe.
        Returns X_diff (features) and y_label (1 if A > B, 0 otherwise).
        """
        print("Generating pairwise training data...")
        
        pairwise_data = []
        
        # Group by product to only compare relevant reviews against each other
        grouped = df.groupby(product_col)
        
        for product_id, group in tqdm(grouped, desc="Processing products"):
            if len(group) < 2:
                continue
                
            # Generate all pairs of indices
            indices = group.index.tolist()
            pairs = list(combinations(indices, 2))
            
            for i, j in pairs:
                row_a = group.loc[i]
                row_b = group.loc[j]
                
                # Determine label
                # 1 if A is more relevant than B
                # 0 if B is more relevant than A
                # Skip ties or handle them (here we skip if exactly equal, or handle randomly?)
                if row_a[target_col] == row_b[target_col]:
                    continue
                    
                label = 1 if row_a[target_col] > row_b[target_col] else 0
                
                # Feature difference: A - B
                # If label is 0 (B > A), we strictly want to learn the relationship
                # The model sees (A-B) features. If A>B, label 1. If A<B, label 0.
                
                features_a = row_a[self.feature_cols].values.astype(float)
                features_b = row_b[self.feature_cols].values.astype(float)
                
                features_diff = features_a - features_b
                
                item = {f"{col}_diff": val for col, val in zip(self.feature_cols, features_diff)}
                item['label'] = label
                item['product_id'] = product_id
                item['id_a'] = row_a['review_id']
                item['id_b'] = row_b['review_id']
                
                pairwise_data.append(item)
                
        return pd.DataFrame(pairwise_data)

if __name__ == "__main__":
    # Test
    data = {
        'product_id': ['p1', 'p1', 'p1'],
        'review_id': ['r1', 'r2', 'r3'],
        'relevance_score': [0.8, 0.5, 0.9],
        'f1': [10, 5, 12],
        'f2': [0.5, 0.1, 0.6]
    }
    df = pd.DataFrame(data)
    gen = PairwiseGenerator(feature_cols=['f1', 'f2'])
    pairs = gen.create_pairs(df)
    print(pairs.head())
