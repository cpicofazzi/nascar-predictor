"""
Database population script for the NASCAR Predictor.

This script aggregates historical schedule and results data from DriverAverages,
cross-references it with LapRaptor Average Running Position (ARP) metrics, and 
loads it structurally into the local SQLite database for model training and UI use.
"""

import sys
from pathlib import Path
import pandas as pd

# Add project root to sys.path so we can import modules
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.data.historical_scraper import HistoricalScraper
from src.data.lapraptor_scraper import LapRaptorScraper
from src.utils.db import get_connection, init_db

def inject_future_schedule(conn):
    """Manually injects upcoming 2026 schedule stubs so the UI can predict them."""
    future_races = [
        ("2026033", "Bank of America ROVAL 400", "Charlotte Motor Speedway Road Course", "Road Course", "10-11-2026"),
        ("2026034", "South Point 400", "Las Vegas Motor Speedway", "Intermediate", "10-18-2026"),
        ("2026035", "Xfinity 500", "Martinsville Speedway", "Short Track", "11-01-2026"),
        ("2026036", "NASCAR Cup Series Championship", "Phoenix Raceway", "Short Track", "11-08-2026")
    ]
    cursor = conn.cursor()
    for race_id, race_name, track_name, track_type, race_date in future_races:
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO races (race_id, race_name, track_name, track_type, race_date)
                VALUES (?, ?, ?, ?, ?)
            ''', (race_id, race_name, track_name, track_type, race_date))
        except Exception as e:
            print(f"Error injecting future race {race_id}: {e}")
    conn.commit()
    print("Injected future 2026 schedule stubs.")

def populate_historical_data(start_year=2022, end_year=2026):
    """
    Scrapes and populates the local SQLite database with historical race data.
    
    Loops through the specified continuous year span, fetches race metadata from 
    DriverAverages, infers track archetypes heuristically, and extracts the 
    finishing results. It concurrently requests matching LapRaptor data to join 
    ARP and incident involvement before committing rows to the DB.
    
    Args:
        start_year (int, optional): The initial Next Gen season year to start scraping. Defaults to 2022.
        end_year (int, optional): The final season year to include. Defaults to 2026.
    """
    init_db()
    scraper = HistoricalScraper()
    lap_scraper = LapRaptorScraper()
    conn = get_connection()
    
    for year in range(start_year, end_year + 1):
        print(f"=== Starting scrape for {year} season ===")
        race_urls = scraper.get_race_urls_for_season(year)
        
        for url in race_urls:
            race_id = url.split("sked_id=")[-1]
            df, race_meta = scraper.scrape_race_results(url)
            
            track_name = race_meta.get('track_name', 'Unknown')
            race_name = race_meta.get('race_name', f'Race {race_id}')
            race_date = race_meta.get('race_date', '01-01-2000')
            
            # Infer track type
            track_name_lower = track_name.lower()
            track_type = "Intermediate"
            if "daytona" in track_name_lower or "talladega" in track_name_lower or "atlanta" in track_name_lower:
                track_type = "Superspeedway"
            elif "bristol" in track_name_lower or "martinsville" in track_name_lower or "richmond" in track_name_lower or "north wilkesboro" in track_name_lower or "coliseum" in track_name_lower or "bowman" in track_name_lower:
                track_type = "Short Track"
            elif "road" in track_name_lower or "cota" in track_name_lower or "sonoma" in track_name_lower or "watkins glen" in track_name_lower or "roval" in track_name_lower or "chicago" in track_name_lower:
                track_type = "Road Course"
            
            # ALWAYS insert into the schedule schema, even for future un-run races without df results
            try:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO races (race_id, race_name, track_name, track_type, race_date)
                    VALUES (?, ?, ?, ?, ?)
                ''', (race_id, race_name, track_name, track_type, race_date))
                conn.commit()
            except Exception as e:
                print(f"Error inserting race {race_id}: {e}")
                
            if df is not None:
                
                # Fetch LapRaptor stats for this race
                lap_url = lap_scraper.get_race_url_by_date(race_date)
                lap_stats = lap_scraper.scrape_arp_and_crashes(lap_url) if lap_url else {}
                
                for _, row in df.iterrows():
                    driver_name = row.get('Driver')
                    finish_position = row.get('Finish')
                    start_position = row.get('Start')
                    laps_led = row.get('Led')
                    driver_rating = row.get('Rating')
                    make = row.get('Make', 'Unknown')
                    team = row.get('Team', 'Unknown')
                    
                    if pd.isna(driver_rating):
                        driver_rating = 0.0
                        
                    driver_lap_data = lap_stats.get(str(driver_name).strip(), {})
                    arp_val = driver_lap_data.get('ARP', None)
                    crash_val = driver_lap_data.get('crash_involved', 0)
                    
                    try:
                        cursor = conn.cursor()
                        cursor.execute('''
                            INSERT OR REPLACE INTO race_results 
                                (race_id, driver_name, finish_position, start_position, laps_led, driver_rating, average_running_position, crash_involved, make, team)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''', (race_id, driver_name, finish_position, start_position, laps_led, driver_rating, arp_val, crash_val, make, team))
                    except Exception as e:
                        print(f"Error inserting row for {driver_name}: {e}")
                        
                conn.commit()
                print(f"Inserted {len(df)} rows for race {race_id} (LapRaptor mapped: {bool(lap_url)})")
            
    inject_future_schedule(conn)
    conn.close()
    print("Historical data population complete.")

if __name__ == "__main__":
    import pandas as pd
    import sqlite3
    populate_historical_data()
