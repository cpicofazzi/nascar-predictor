"""
Simple connectivity test script for LapRaptor.com.

Used primarily for prototyping the directory scraping logic.
"""

import requests
import bs4

r = requests.get('https://www.lapraptor.com/races/')
soup = bs4.BeautifulSoup(r.text, 'html.parser')
trs = soup.find('table').find_all('tr')
rows = []
for tr in trs[1:5]:
    a = tr.find('a')
    href = a['href'] if a else None
    tds = tr.find_all('td')
    rows.append([td.text.strip() for td in tds] + [href])
print(rows)
