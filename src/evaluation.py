import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy.stats import spearmanr

class Evaluator:
    @staticmethod
    def classification_metrics(y_true, y_pred):
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred)
        }

    @staticmethod
    def dcg_at_k(r, k):
        """Discounted Cumulative Gain"""
        r = np.asfarray(r)[:k]
        if r.size:
            return np.sum(r / np.log2(np.arange(2, r.size + 2)))
        return 0.

    @staticmethod
    def ndcg_at_k(r, k):
        """Normalized Discounted Cumulative Gain"""
        dcg_max = Evaluator.dcg_at_k(sorted(r, reverse=True), k)
        if not dcg_max:
            return 0.
        return Evaluator.dcg_at_k(r, k) / dcg_max

    @staticmethod
    def evaluate_ranking(df_results, k=5):
        """
        Evaluates ranking performance per product.
        df_results must contain: 'product_id', 'relevance_score' (true), 'predicted_score'
        """
        ndcg_scores = []
        spearman_scores = []
        
        for product_id, group in df_results.groupby('product_id'):
            if len(group) < 2:
                continue
            
            # True relevance scores
            true_relevance = group['relevance_score'].values
            
            # Predicted scores (from model proba or rank)
            predicted_scores = group['predicted_score'].values
            
            # Sort by predicted score descending
            sort_indices = np.argsort(predicted_scores)[::-1]
            sorted_true_relevance = true_relevance[sort_indices]
            
            # Calculate NDCG
            ndcg = Evaluator.ndcg_at_k(sorted_true_relevance, k)
            ndcg_scores.append(ndcg)
            
            # Calculate Spearman Correlation
            corr, _ = spearmanr(true_relevance, predicted_scores)
            if not np.isnan(corr):
                spearman_scores.append(corr)
                
        return {
            f"mean_ndcg@{k}": np.mean(ndcg_scores),
            "mean_spearman_correlation": np.mean(spearman_scores)
        }
