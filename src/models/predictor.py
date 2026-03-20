"""
Module for defining the core machine learning models for NASCAR predictions.

This module contains the XGBoost-based NASCARPredictor and utilities for 
running Monte Carlo simulations based on model predictions to forecast 
finishing positions and probabilities.
"""

import xgboost as xgb
import numpy as np

class NASCARPredictor:
    """
    A machine learning predictor for NASCAR races based on XGBRanker.
    
    This predictor uses XGBoost's ranking objective (rank:ndcg) to train on 
    groups (races) of data, learning to rank drivers based on features like 
    starting position and driver rating.
    """
    def __init__(self):
        """
        Initializes the NASCARPredictor with an XGBRanker instance.
        """
        # We use a ranking objective to optimize determining the winner.
        self.model = xgb.XGBRanker(
            objective='rank:ndcg',
            n_estimators=100,
            learning_rate=0.1
        )
        
    def train(self, X, y, group, sample_weights=None):
        """
        Train the model using group data (where each group is a race).
        
        Args:
            X (pd.DataFrame or np.ndarray): Training features predicting the finish.
            y (pd.Series or np.ndarray): Target relevance scores for ranking.
            group (np.ndarray): Arrays indicating the size of each respective group (race).
            sample_weights (np.ndarray, optional): Array of weights for each group to apply time-decay. Defaults to None.
        """
        self.model.fit(X, y, group=group, sample_weight=sample_weights)
        
    def predict(self, X):
        """
        Predict continuous scores that can be converted into rankings.
        
        Args:
            X (pd.DataFrame or np.ndarray): The features to predict on.
            
        Returns:
            np.ndarray: The predicted continuous score out of the XGBRanker. Higher scores indicate better predicted finishes.
        """
        return self.model.predict(X)

def get_chaos_factor(track_type):
    """
    Returns the baseline chaos factor (variance) for a given track archetype.
    
    The chaos factor acts as the standard deviation for the Gaussian noise 
    injected into predictions during Monte Carlo simulations. Different 
    track archetypes carry different levels of inherent unpredictability.
    
    Args:
        track_type (str): The archetype of the track (e.g., "Superspeedway", "Short Track").
        
    Returns:
        float: The standard deviation applicable for the noise simulation. Defaults to 1.0.
    """
    chaos_map = {
        "Superspeedway": 2.5, # High variation, big ones
        "Road Course": 1.2,
        "Short Track": 1.0,
        "Intermediate": 0.8  # Most predictable
    }
    return chaos_map.get(track_type, 1.0)

def run_monte_carlo(predictions, track_type="Intermediate", num_simulations=10000):
    """
    Simulate race outcomes taking into account average predictability (chaos factor).
    
    This function takes deterministic continuous score predictions from the model 
    and simulates thousands of races by injecting random normal noise scaled by 
    the track's specific chaos factor. It then ranks the noisy predictions.
    
    Args:
        predictions (np.ndarray): The continuous XGBoost scores for each driver in a race.
        track_type (str, optional): The archetype of the track to scale variance. Defaults to "Intermediate".
        num_simulations (int, optional): The number of synthetic races to simulate. Defaults to 10000.
        
    Returns:
        np.ndarray: A 2D array of sorted target indices of shape (num_simulations, len(predictions)), 
                    where each row represents the ranked finishing order of one simulation.
    """
    chaos_factor = get_chaos_factor(track_type)
    results = []
    
    for _ in range(num_simulations):
        # Inject gaussian noise scaled by chaos factor
        noise = np.random.normal(0, chaos_factor, size=len(predictions))
        simulated_outcome = predictions + noise
        # XGBRanker assigns higher targets to better results, so sort descending
        results.append(np.argsort(-simulated_outcome))
    
    return np.array(results)
