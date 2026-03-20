"""
Ensemble Stacking Meta-Learner.
Combines XGBoost, LightGBM, and CatBoost outputs to construct a superior unified consensus rank utilizing fundamental 
weight projection linear regressions.
"""
from sklearn.linear_model import LinearRegression
import numpy as np

class EnsembleNASCARRanker:
    def __init__(self):
        # We will use simple Linear Regression to map weighted confidence levels across the base estimators
        self.meta_model = LinearRegression()
        self.is_trained = False
        
    def train(self, xgb_preds, lgbm_preds, cat_preds, y_true):
        """
        Trains the meta learner on the base model predictions natively against actual outcomes.
        """
        # Stack horizontal vectors
        X_meta = np.column_stack((xgb_preds, lgbm_preds, cat_preds))
        self.meta_model.fit(X_meta, y_true)
        self.is_trained = True
        
    def predict(self, xgb_preds, lgbm_preds, cat_preds):
        if not self.is_trained:
            raise ValueError("Meta-Learner is not trained!")
        X_meta = np.column_stack((xgb_preds, lgbm_preds, cat_preds))
        return self.meta_model.predict(X_meta)
