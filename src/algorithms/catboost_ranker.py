"""
CatBoost Ranker implementation for NASCAR prediction.
Excels at handling high-cardinality categorical features natively without One-Hot Encoding bloat.
"""
from catboost import CatBoostRanker, Pool
import numpy as np

class CatBoostNASCARRanker:
    def __init__(self):
        self.model = CatBoostRanker(
            loss_function='YetiRank',
            iterations=200,
            learning_rate=0.05,
            random_seed=42,
            verbose=False
        )
        
    def train(self, X_train, y_train, group_id, cat_features=None):
        """
        CatBoost requires `group_id` array which maps each row sequentially to a specific race ID.
        It accepts cat_features indices natively to avoid distinct one-hot encoding.
        """
        train_pool = Pool(
            data=X_train,
            label=y_train,
            group_id=group_id,
            cat_features=cat_features
        )
        self.model.fit(train_pool)
        
    def predict(self, X_pred, cat_features=None):
        test_pool = Pool(data=X_pred, cat_features=cat_features)
        return self.model.predict(test_pool)
