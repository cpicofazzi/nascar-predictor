"""
Historical Scraper Module.

Handles web scraping logic to pull historical NASCAR race results and metadata 
from DriverAverages.com for the Next Gen Era (2022-present). Uses BeautifulSoup
to parse HTML schedules and pandas to rapidly parse HTML tables.
"""

import pandas as pd
import requests
from bs4 import BeautifulSoup
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HistoricalScraper:
    """
    Scraper for DriverAverages.com to gather historical race results 
    for the Next Gen era (2022-present).
    
    Attributes:
        BASE_URL (str): The root domain for scraping targets.
        session (requests.Session): Persistent HTTP session to retain cookies and headers.
    """
    BASE_URL = "https://www.driveraverages.com/nascar"
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        })
        
    def get_race_urls_for_season(self, year):
        """
        Fetches the URLs for all races in a given Cup season.
        
        Args:
            year (int): The 4-digit calendar year representing the season to scrape.
            
        Returns:
            list[str]: A list of full HTTP URLs pointing individually to race result pages.
        """
        url = f"{self.BASE_URL}/year.php?yr_id={year}"
        logger.info(f"Fetching season schedule from: {url}")
        
        try:
            response = self.session.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            
            race_urls = []
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                # The race links typically look like race.php?sked_id=...
                if 'race.php?sked_id=' in href:
                    race_urls.append(f"{self.BASE_URL}/{href}")
                    
            return list(set(race_urls)) # deduplicate
        except Exception as e:
            logger.error(f"Failed to fetch season {year}: {e}")
            return []

    def scrape_race_results(self, race_url):
        """
        Scrapes a single race's results and metadata.
        
        Connects to the specified endpoint, parses the title to extract track Name,
        race Date, and Race Name. It then utilizes Pandas `read_html` to automatically 
        locate and extract the driver finishing results grid.
        
        Args:
            race_url (str): The exact URL to the target race result page.
            
        Returns:
            tuple: (results_df, race_meta)
                results_df (pd.DataFrame | None): Dataframe of the finishing results, or None if extraction fails.
                race_meta (dict): Dictionary mapping extracted `track_name`, `race_date`, and `race_name`.
        """
        logger.info(f"Scraping race results from: {race_url}")
        try:
            response = self.session.get(race_url)
            response.raise_for_status()
            
            # Extract metadata
            import bs4, re
            from datetime import datetime
            
            soup = bs4.BeautifulSoup(response.text, 'html.parser')
            title_text = soup.title.text.replace('\xa0', ' ') if soup.title else ""
            
            match = re.search(r'NASCAR Race Results at (.*?) - (.*?) \[(.*?)\]', title_text)
            
            race_meta = {}
            if match:
                track_name, date_str, race_name = match.groups()
                # Parse date to MM-DD-YYYY
                try:
                    parsed_date = datetime.strptime(date_str.strip(), '%b %d, %Y')
                    formatted_date = parsed_date.strftime('%m-%d-%Y')
                except ValueError:
                    formatted_date = date_str.strip()
                    
                race_meta = {
                    "track_name": track_name.strip(),
                    "race_date": formatted_date,
                    "race_name": race_name.strip()
                }
            
            # Use pandas read_html to automatically parse tables
            from io import StringIO
            tables = pd.read_html(StringIO(response.text))
            
            results_df = None
            for idx, df in enumerate(tables):
                # Look for a table that has 'Finish' and 'Driver'
                if any('Fin' in str(c) or 'Finish' in str(c) for c in df.columns) and any('Driver' in str(c) for c in df.columns):
                    results_df = df
                    break
            
            if results_df is None:
                logger.warning(f"Could not find a valid results table in {race_url}")
                return None, race_meta
                
            return results_df, race_meta
            
        except Exception as e:
            logger.error(f"Failed to scrape race results from {race_url}: {e}")
            return None, {}

if __name__ == "__main__":
    scraper = HistoricalScraper()
    # Test grabbing some urls from 2022
    urls = scraper.get_race_urls_for_season(2022)
    print(f"Found {len(urls)} races for 2022.")
    if urls:
        df, meta = scraper.scrape_race_results(urls[0])
        print("Meta:", meta)
        if df is not None:
            print(df.head())
