from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import pandas as pd
import joblib
from pathlib import Path

class ReviewRanker:
    def __init__(self, n_estimators=100, max_depth=10, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        self.best_params = None

    def train(self, X: pd.DataFrame, y: pd.Series, tune_hyperparams: bool = False):
        """
        Trains the pairwise ranker.
        """
        print("Training Random Forest Ranker...")
        if tune_hyperparams:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 20, None],
                'min_samples_split': [2, 5]
            }
            cv = StratifiedKFold(n_splits=3)
            grid_search = GridSearchCV(self.model, param_grid, cv=cv, scoring='accuracy', n_jobs=-1, verbose=1)
            grid_search.fit(X, y)
            self.model = grid_search.best_estimator_
            self.best_params = grid_search.best_params_
            print(f"Best Params: {self.best_params}")
        else:
            self.model.fit(X, y)
        
        print("Training complete.")

    def predict(self, X: pd.DataFrame):
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame):
        return self.model.predict_proba(X)[:, 1]

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")

    def load(self, path: Path):
        self.model = joblib.load(path)
        print(f"Model loaded from {path}")

    def get_feature_importance(self, feature_names: list):
        if not hasattr(self.model, 'feature_importances_'):
            return {}
        return dict(zip(feature_names, self.model.feature_importances_))
