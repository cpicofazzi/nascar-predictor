"""
LapRaptor Scraper Module.

Contains logic to scrape the LapRaptor.com tables to aggregate Average Running 
Position (ARP) and infer Incident (Crash) involvement metrics for use as
features in prediction models.
"""

import requests
import bs4
import pandas as pd
import logging
import re
from io import StringIO
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LapRaptorScraper:
    """
    Scraper for LapRaptor.com to gather Average Running Position (ARP)
    and Incident (Crash) involvement data.
    
    Attributes:
        BASE_URL (str): The root domain for LapRaptor.
        session (requests.Session): Standard HTTP session with User-Agent set.
        _race_map (dict): Internal cached mapping to match dates to race endpoints.
    """
    BASE_URL = "https://www.lapraptor.com"
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
        })
        self._race_map = None # Cache mapping MM-DD-YYYY to lapraptor url
        
    def _build_race_map(self):
        """
        Fetches the main races page and maps date string to URL path.
        
        Since LapRaptor tracks indices differently than other services, this 
        iterates the primary schedule table and generates a lookup dictionary using
        date representations to reliably target the correct events.
        
        Returns:
            dict: A caching map of MM-DD-YYYY strings to fully qualified LapRaptor URLs.
        """
        logger.info("Building LapRaptor race directory map...")
        url = f"{self.BASE_URL}/races/"
        res = self.session.get(url)
        res.raise_for_status()
        
        soup = bs4.BeautifulSoup(res.text, 'html.parser')
        table = soup.find('table')
        if not table:
            return {}
            
        mapping = {}
        for tr in table.find_all('tr')[1:]:
            tds = tr.find_all('td')
            if len(tds) < 3:
                continue
            date_str = tds[0].text.strip() # Usually MM/DD/YYYY
            series = tds[1].text.strip()
            
            if series.lower() != 'cup':
                continue
                
            a_tag = tr.find('a')
            if not a_tag:
                 continue
                 
            href = a_tag['href']
            # Convert MM/DD/YYYY to MM-DD-YYYY for joining
            try:
                dt = datetime.strptime(date_str, '%m/%d/%Y')
                friendly_date = dt.strftime('%m-%d-%Y')
                mapping[friendly_date] = f"{self.BASE_URL}{href}"
            except ValueError:
                pass
                
        self._race_map = mapping
        return mapping
        
    def get_race_url_by_date(self, target_date_mm_dd_yyyy):
        """
        Fetches the explicit LapRaptor URL for a given race date.
        
        Lazy loads the internal `_race_map` on the first call.
        
        Args:
            target_date_mm_dd_yyyy (str): Required date formatted as 'MM-DD-YYYY'.
            
        Returns:
            str | None: The fully qualified URL if found, None otherwise.
        """
        if self._race_map is None:
            self._build_race_map()
        return self._race_map.get(target_date_mm_dd_yyyy)

    def scrape_arp_and_crashes(self, race_url):
        """
        Scrapes a lapraptor race page. 
        
        Finds the primary table tracking drivers to their cars and extracts the ARP.
        Selectively looks for secondary incident tables to dynamically infer which 
        drivers were involved in cautions based on text scraping the descriptions.
        
        Args:
            race_url (str): The specific LapRaptor race endpoint to process.
            
        Returns:
            dict: Mapping of driver_name -> { "ARP": float, "crash_involved": int(0|1) }
        """
        logger.info(f"Scraping LapRaptor data from {race_url}")
        res = self.session.get(race_url)
        if res.status_code != 200:
            return {}
            
        soup = bs4.BeautifulSoup(res.text, 'html.parser')
        tables = soup.find_all('table')
        
        if not tables:
            return {}
            
        # Parse main table for Driver, Car, ARP
        try:
            main_df = pd.read_html(StringIO(str(tables[0])))[0]
        except Exception as e:
            logger.error(f"Error reading LapRaptor main table: {e}")
            return {}
            
        driver_stats = {}
        car_to_driver = {}
        
        for _, row in main_df.iterrows():
            driver = str(row.get('Driver', '')).strip()
            car = str(row.get('Car', '')).strip()
            arp = row.get('ARP')
            
            if not driver or driver == 'nan':
                continue
                
            try:
                arp_val = float(arp)
            except (ValueError, TypeError):
                arp_val = None
                
            car_to_driver[car] = driver
            driver_stats[driver] = {
                "ARP": arp_val,
                "crash_involved": 0
            }
            
        # Try to parse incidents table if available
        if len(tables) > 1:
            try:
                inc_df = pd.read_html(StringIO(str(tables[1])))[0]
                if 'Description' in inc_df.columns:
                    for desc in inc_df['Description'].dropna():
                        desc_str = str(desc).lower()
                        if 'incident' in desc_str or 'spin' in desc_str or 'crash' in desc_str or 'wall' in desc_str or 'contact' in desc_str:
                            # Extract numbers (cars) from string: "#88, 47" -> ['88', '47']
                            nums = re.findall(r'(?:#)?(\d{1,3})', desc_str)
                            for n in nums:
                                # Often the lap count or turn number is captured, lapraptor logs 'turn 4'. 
                                # But we can cross map against known cars.
                                d_name = car_to_driver.get(n)
                                if d_name:
                                    driver_stats[d_name]["crash_involved"] = 1
            except Exception as e:
                logger.warning(f"Could not parse incident table: {e}")
                
        return driver_stats

if __name__ == "__main__":
    lr = LapRaptorScraper()
    url = lr.get_race_url_by_date("03-17-2024")
    print(f"Bristol 2024 URL: {url}")
    if url:
        stats = lr.scrape_arp_and_crashes(url)
        print("Kyle Larson stats:", stats.get("Kyle Larson"))
        print("Total Drivers Parsed:", len(stats))
