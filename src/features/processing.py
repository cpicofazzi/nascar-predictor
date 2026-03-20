"""
Feature engineering and processing module for NASCAR predictions.

Provides functions to compute custom metrics, such as DraftKings DFS values, 
adjust expected finishes for incidents, and identify track similarities.
"""

import polars as pl
import pandas as pd

def calculate_dfs_scoring(start, finish, laps_led=0, fast_laps=0):
    """
    Calculate DraftKings Daily Fantasy Sports (DFS) value.
    
    Computes a simplified DFS score based on DraftKings standard NASCAR scoring rules.
    
    DraftKings Scoring for NASCAR:
    - Place Differential: +/- 1 point per spot (Start - Finish)
    - Finishing Position: 1st=45, 2nd=42, 3rd=41, 4th=40 ... 40th=1
    - Laps Led: 0.25 points per lap
    - Fastest Laps: 0.45 points per lap
    
    Args:
        start (int or float): Starting position of the driver.
        finish (int or float): Finishing position of the driver.
        laps_led (int or float, optional): Number of laps led. Defaults to 0.
        fast_laps (int or float, optional): Number of fastest laps. Defaults to 0.
        
    Returns:
        float: The projected DraftKings fantasy score.
    """
    place_diff = start - finish
    
    # Simple finish points scale (approximate, full scale needs mapping)
    finish_pts = max(46 - finish, 1) if finish > 1 else 45
    if finish == 2: finish_pts = 42
    if finish == 3: finish_pts = 41
    if finish == 4: finish_pts = 40
    
    return place_diff + finish_pts + (laps_led * 0.25) + (fast_laps * 0.45)

def apply_incident_discount(df):
    """
    Adjusts the 'expected' finish for drivers who were running well but crashed late.
    
    (Placeholder) Will apply logic to discount a driver's bad finish if their
    Average Running Position (ARP) was disproportionately better than their final 
    result, indicating an incident rather than poor performance.
    
    Args:
        df (pd.DataFrame): DataFrame containing race results and ARP data.
        
    Returns:
        pd.DataFrame: Original dataframe with discounted expected finishes.
    """
    # Logic: if Average Running Position (ARP) is high, but Finish is > 30, discount the bad finish.
    pass

def calculate_track_similarity(current_track_id, historical_data_df):
    """
    Weight historical performance based on Track Archetype similarity.
    
    (Placeholder) Computes a similarity matrix between tracks to allow performance 
    from structurally similar venues to impact predictions.
    
    Args:
        current_track_id (str): Identifier for the target track.
        historical_data_df (pd.DataFrame): Full historical dataset matrix.
        
    Returns:
        pd.DataFrame: A matrix of applicable weights based on similarity factors.
    """
    pass

def engineer_features(df_full):
    """
    Generate rolling historical features for each row in the dataset
    prior to the current race to rigorously avoid data leakage.
    
    Uses expanding and rolling window aggregations across grouped datasets 
    (driver, team, manufacturer) and shifts the results by 1 explicitly 
    to represent the knowledge state prior to the green flag.
    
    Args:
        df_full (pd.DataFrame): The complete historical dataset loaded from the DB.
        
    Returns:
        pd.DataFrame: A new DataFrame with appended custom features.
    """
    # Ensure sorted chronologically by race_id
    df = df_full.sort_values('race_id').copy()
    
    # Group and shift to prevent current race data from bleeding into current race features
    # 1. Driver's Historic Track Finish Avg
    df['driver_track_history_avg'] = df.groupby(['driver_name', 'track_name'])['finish_position'].transform(lambda x: x.shift().expanding().mean())
    
    # 2. Driver's Historic Track Type Finish Avg
    df['driver_type_history_avg'] = df.groupby(['driver_name', 'track_type'])['finish_position'].transform(lambda x: x.shift().expanding().mean())
    
    # 3. Team's Historic Track Type Finish Avg
    df['team_type_history_avg'] = df.groupby(['team', 'track_type'])['finish_position'].transform(lambda x: x.shift().expanding().mean())
    
    # 4. Manufacturer's Historic Track Type Finish Avg
    df['make_type_history_avg'] = df.groupby(['make', 'track_type'])['finish_position'].transform(lambda x: x.shift().expanding().mean())
    
    # 5. Driver's Season Momentum (Rolling last 5 races)
    df['driver_momentum_5'] = df.groupby(['driver_name', 'year'])['finish_position'].transform(lambda x: x.shift().rolling(5, min_periods=1).mean())
    
    # 6. Driver's Season Avg Running Position (ARP)
    df['average_running_position'] = pd.to_numeric(df['average_running_position'], errors='coerce')
    df['driver_season_arp'] = df.groupby(['driver_name', 'year'])['average_running_position'].transform(lambda x: x.shift().expanding().mean())
        
    # Fill NAs logically for missing historical data (e.g., first career race, no track type history)
    career_avg = df.groupby('driver_name')['finish_position'].transform(lambda x: x.shift().expanding().mean())
    
    for col in ['driver_track_history_avg', 'driver_type_history_avg', 'driver_momentum_5', 'driver_season_arp']:
        df[col] = df[col].fillna(career_avg)
        df[col] = df[col].fillna(20.0) # Baseline fallback for absolute rookies or missing LapRaptor ARP
        
    df['team_type_history_avg'] = df['team_type_history_avg'].fillna(20.0)
    df['make_type_history_avg'] = df['make_type_history_avg'].fillna(20.0)
    
    return df
