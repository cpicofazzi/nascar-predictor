"""
LightGBM Ranker implementation for NASCAR prediction.
Optimizes NDCG natively using uniquely fast leaf-wise tree growth.
"""
import lightgbm as lgb
import numpy as np

class LGBMNASCARRanker:
    def __init__(self):
        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            learning_rate=0.05,
            n_estimators=100,
            num_leaves=31,
            random_state=42
        )
        
    def train(self, X_train, y_train, group):
        """
        Trains the LightGBM Ranker.
        group: list/array of number of rows sequentially per race (identical to XGBoost structure)
        """
        self.model.fit(
            X_train, 
            y_train, 
            group=group
        )
        
    def predict(self, X_pred):
        return self.model.predict(X_pred)
