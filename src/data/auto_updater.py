"""
Event-Driven Automation Script for NASCAR Predictor.

Uses the `schedule` library to predictably trigger web-scraping pipelines 
post-qualifying and post-race to keep the local SQLite database warm.
"""

import schedule
import time
import sys
from pathlib import Path
from datetime import datetime

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.data.populate_db import populate_historical_data

def update_race_data():
    """
    Triggers the scraping pipeline to fetch the latest race and qualifying metrics.
    """
    current_year = datetime.now().year
    print(f"[{datetime.now()}] Triggering scheduled data fetch for the {current_year} season...")
    try:
        # Re-run populate for the current season to pull in newest finishes and LapRaptor tables
        populate_historical_data(start_year=current_year, end_year=current_year+1)
        print(f"[{datetime.now()}] Synchronization successfully completed.")
    except Exception as e:
        print(f"[{datetime.now()}] Error during synchronization: {e}")

def run_automation():
    """
    Boots up the scheduling daemon.
    
    Standard NASCAR Cadence:
    - Qualifying usually completes by Saturday evening.
    - Races usually complete by Sunday evening.
    """
    print("Initializing NASCAR Predictor Automation Hooks...")
    print("Scheduling Jobs: Saturday 20:00 (Qualifying updates) & Monday 08:00 (Race Result updates)")
    
    # Schedule logic
    schedule.every().saturday.at("20:00").do(update_race_data)
    schedule.every().monday.at("08:00").do(update_race_data)
    
    # Also run once immediately on startup to ensure we are synced
    print("Running initial synchronization on startup...")
    update_race_data()
    
    print("Entering sleep loop. Process will wake up at scheduled times.")
    while True:
        schedule.run_pending()
        # Sleep for 1 hour between checks to save CPU cycles 
        time.sleep(3600)

if __name__ == "__main__":
    run_automation()
