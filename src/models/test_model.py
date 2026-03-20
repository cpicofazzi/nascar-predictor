"""
Script to test the basic functionality of the XGBoost Ranker model locally.

This script fetches historical race data from the local SQLite database, 
trains the NASCARPredictor model, and simulates a prediction run using the 
most recent race in the database, evaluating against an underlying expected 
average finish from 10,000 Monte Carlo runs.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb

# Add project root to sys.path so we can import modules
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.db import get_connection
from src.features.processing import calculate_dfs_scoring, engineer_features
from src.models.predictor import NASCARPredictor, run_monte_carlo

def test_model():
    """
    Executes the test routine for the NASCAR XGBRanker model.
    
    Queries the database located at src/data/nascar.db for all race_results,
    engineers simple initial features (start_position, driver_rating), trains 
    the ML model, and then simulates 10,000 occurrences of the most recent race.
    Finally, prints out the expected finishes and DFS values into the console.
    """
    print("=== Testing XGBoost Ranker ===")
    conn = get_connection()
    
    # Load all historical data
    query = """
        SELECT r.race_id, r.race_name, r.track_name, r.track_type, r.race_date,
               rr.driver_name, rr.finish_position, rr.start_position, 
               rr.laps_led, rr.driver_rating, rr.average_running_position, 
               rr.crash_involved, rr.make, rr.team
        FROM races r
        LEFT JOIN race_results rr ON r.race_id = rr.race_id
    """
    df = pd.read_sql(query, conn)
    conn.close()
    
    if len(df) == 0:
        print("No data found in database!")
        return
        
    print(f"Loaded {len(df)} historical race records.")
    
    # Simple feature engineering for the model
    # We'll use start position and driver rating as our primary predictors for this baseline
    df['start_position'] = pd.to_numeric(df['start_position'], errors='coerce')
    df['finish_position'] = pd.to_numeric(df['finish_position'], errors='coerce')
    df['driver_rating'] = pd.to_numeric(df['driver_rating'], errors='coerce')
    df['laps_led'] = pd.to_numeric(df['laps_led'], errors='coerce').fillna(0)
    df['year'] = df['race_id'].astype(str).str[:4].astype(int)
    
    # Drop rows with missing critical data
    df = df.dropna(subset=['start_position', 'finish_position', 'driver_rating']).copy()
    
    # Apply rolling feature engineering logic
    df = engineer_features(df)
    
    # XGBRanker needs data sorted by the group (race_id)
    df = df.sort_values(by='race_id')
    
    feature_cols = [
        'start_position', 'driver_rating', 
        'driver_track_history_avg', 'driver_type_history_avg',
        'team_type_history_avg', 'make_type_history_avg',
        'driver_momentum_5', 'driver_season_arp'
    ]
    X = df[feature_cols]
    # For ranking, higher 'y' should be better. 
    # XGBRanker with default ndcg_exp_gain=True expects simple non-negative integers (typically relevance 0-4)
    # So we'll bucket the finishing positions into relevance scores.
    # 1st-5th = 5, 6th-10th = 4, 11th-20th = 3, 21st-30th = 2, 31st+ = 1
    def get_relevance(pos):
        if pos <= 5: return 5
        elif pos <= 10: return 4
        elif pos <= 20: return 3
        elif pos <= 30: return 2
        else: return 1
        
    y = df['finish_position'].apply(get_relevance)
    
    # Calculate group sizes (number of drivers per race)
    groups = df.groupby('race_id').size().values
    
    # Initialize and train our model
    predictor = NASCARPredictor()
    print("Training XGBRanker on historical data...")
    predictor.train(X, y, groups)
    
    # ---- Simulating an Upcoming Race ----
    print("\n=== Simulating 'Upcoming' Race ===")
    # Let's grab the most recent race in the DB to act as our "upcoming" race
    latest_race_id = df['race_id'].max()
    upcoming_race = df[df['race_id'] == latest_race_id].copy()
    
    X_pred = upcoming_race[feature_cols]
    drivers = upcoming_race['driver_name'].values
    
    # 1. Base Predictions
    raw_scores = predictor.predict(X_pred)
    
    # 2. Monte Carlo Simulations (Let's assume it's an Intermediate track)
    print("Running 10,000 Monte Carlo simulations...")
    simulations = run_monte_carlo(raw_scores, track_type="Intermediate", num_simulations=10000)
    
    # Calculate average finish and Top 5 probabilities from simulations
    # simulations is a 2D array of ranks [num_simulations, num_drivers]
    
    # Initialize stats dictionary
    stats = []
    
    for idx, driver in enumerate(drivers):
        # Extract all finishing positions for this driver across 10k simulations
        # np.argsort returned the *indices* of the drivers in order of finish.
        # We need to find where the driver's index is in each simulation array.
        driver_finishes = np.where(simulations == idx)[1] + 1 # +1 to make it 1-indexed (1st place, not 0th)
        
        avg_finish = np.mean(driver_finishes)
        top_5_prob = np.mean(driver_finishes <= 5)
        top_10_prob = np.mean(driver_finishes <= 10)
        
        # Calculate expected DFS Value based on their actual start position vs expected average finish
        start_pos = upcoming_race.iloc[idx]['start_position']
        # Rough expected laps led based on rating (highly simplified)
        exp_laps_led = upcoming_race.iloc[idx]['driver_rating'] / 10 if upcoming_race.iloc[idx]['driver_rating'] > 90 else 0
        
        dfs_value = calculate_dfs_scoring(start_pos, avg_finish, laps_led=exp_laps_led)
        
        stats.append({
            "Driver": driver,
            "Start Pos": int(start_pos),
            "Expected Finish": round(avg_finish, 2),
            "Top 5 %": f"{top_5_prob * 100:.1f}%",
            "Top 10 %": f"{top_10_prob * 100:.1f}%",
            "Exp DFS Pts": round(dfs_value, 1)
        })
        
    results_df = pd.DataFrame(stats)
    results_df = results_df.sort_values(by="Expected Finish").reset_index(drop=True)
    
    print(f"\nPredictions for Race ID: {latest_race_id}")
    print(results_df.head(10).to_string())

if __name__ == "__main__":
    test_model()
