# 🏁 NASCAR Cup Race Predictor

An advanced machine learning application engineered to predict finishing outcomes for NASCAR Cup Series races using historical tracking data, XGBoost ranking models, and Monte Carlo simulations. 

It aims to highlight expected finishes vs actual finishes and project Daily Fantasy Sports (DFS) value for race iterations occurring within the Next Gen Era (2022-Present).

---

## 🏗 Architecture & Components

The project is structured into three distinct layers: **Data Acquisition** (scrapers), **Feature Engineering & Processing**, and **Machine Learning & UI**. 

### 1. Data Scraping & Acquisition (`src/data/`)
The foundation of the predictor relies on accurate, merged historical datasets. Since NASCAR data is fragmented across various platforms, we use specialized scrapers.

* **`historical_scraper.py`**: Scrapes *DriverAverages.com* to construct the primary backbone of the database. It captures race metadata (Track Name, Archetype, Date) alongside individual driver finishing positions, starting positions, laps led, and proprietary driver ratings. This is the primary source of truth for race results.
* **`lapraptor_scraper.py`**: Scrapes *LapRaptor.com* specifically to acquire **Average Running Position (ARP)** and infer **Incident (Crash)** involvement. 
  * *Why LapRaptor?* LapRaptor uniquely provides accessible lap-by-lap text descriptions and running order tables. ARP is crucial because a driver's finishing position doesn't always reflect their performance (e.g., crashing on the final lap while running 2nd).
* **`populate_db.py`**: The orchestration script that merges data from `historical_scraper` and `lapraptor_scraper`. It cross-references drivers and races, executing DDL and DML statements to save the structured, enriched data into the local SQLite database.
* **`telemetry_scraper.py`**: A scaffolding module designed to eventually integrate practice speeds and live loop-data telemetry for deeper feature engineering.
* **`lapraptor_test.py`**: A rapid prototyping script used to test directory scraping and route mapping logic against the LapRaptor HTML structure.

### 2. Utilities & Feature Engineering (`src/utils/`, `src/features/`)
Data extracted from websites must be processed and structured correctly for the machine learning model.

* **`utils/db.py`**: Handles database connections (`sqlite3`) and defines the foundational table schemas (`races`, `race_results`) allowing data persistence across sessions.
* **`features/processing.py`**: Calculates inferred metrics not naturally provided by the scrapers. Crucially, it calculates predictive **DraftKings Daily Fantasy (DFS)** scoring projections based on standard rules (Start/Finish differentials, Laps Led). It also contains placeholders for track similarity weighting and incident discounting logic.

### 3. Machine Learning & GUI (`src/models/`, `app.py`)
This layer handles the actual forecasting and user interaction.

* **`models/predictor.py`**: Contains the `NASCARPredictor` class. 
  * *Why XGBRanker?* Predicting race finishes is fundamentally a **Learning to Rank** problem. Traditional regressors treat a 1st place and 2nd place finish as separate, independent metrics, often predicting multiple drivers to finish 1st. `XGBRanker (rank:ndcg)` treats the entire race field as a single group, explicitly learning the relative hierarchy (who beats whom) based on features like start position and driver rating.
  * *Monte Carlo Simulation*: The module includes `run_monte_carlo()`, which takes the deterministic outputs of the XGBoost model and injects Gaussian noise scaled by a track-specific "Chaos Factor" (e.g., Superspeedways have high variance; Intermediate tracks have low variance). This creates probabilistic fields (Top 5%, Top 10%) rather than a single sterile prediction.
* **`models/test_model.py`**: A CLI test script used to validate the XGBRanker logic natively without spinning up the web interface.
* **`app.py`**: The core Streamlit web application. It handles the interactive UI, manages data caching, and executes the `train_and_predict` loop. 
  * *Time Decay*: The app applies time-decay sample weighting during training, telling the XGBoost model to value recent races (e.g., 2025/2026) more heavily than older Next Gen races (2022/2023) to account for shifting team momentum.

---

## 🚀 Execution Instructions

### Prerequisites
Ensure you have Python 3.9+ installed. Install the necessary dependencies into a virtual environment:

```bash
python -m venv .venv
# Activate the environment (Windows)
.venv\Scripts\activate
# Install requirements
pip install -r requirements.txt
```

*(If utilizing modules like `polars`, `xgboost`, `streamlit`, ensure they are present in your `requirements.txt`)*

### Step 1: Initialize and Populate the Database
Before running the predictor, you must build the historical database. 
From the project root, run:

```bash
python src/data/populate_db.py
```
*Note: This will execute web scrapers. Allow several minutes for it to iterate through seasons 2022-present and download the data.*

### Step 2: (Optional) Test the Model Core
If you wish to verify the machine learning logic via CLI before opening the app:

```bash
python src/models/test_model.py
```

### Step 3: Launch the UI application
Start the Streamlit GUI to interact with the predictions and the data explorer:

```bash
streamlit run app.py
```

---

## 📝 TODO / Future Feature Roadmap

To further enhance the application's analytical depth and usability, the following features are planned for future development:

- [ ] **Performance Visualization Ecosystem**
  - Implement comprehensive charts using `plotly` or similar graphing libraries within the Streamlit UI.
  - Add line graphs tracking individual **Driver Performance** (Average Finish, ARP, Driver Rating) over the span of a season.
  - Add aggregated graphics grouping performance metrics by **Team** (e.g., Hendrick vs. Gibbs) and **Manufacturer** (Chevy vs. Ford vs. Toyota) to visualize macro-level momentum shifts.

- [ ] **"Trending Drivers" Engine**
  - Develop algorithms capable of identifying drivers performing dynamically *above* or *below* their baseline expectations over a rolling period (e.g., the last 5 races).
  - Create specialized graphics highlighting these "buy low" or "sell high" drivers for DFS and betting insights.

- [ ] **Event-Driven Automation Hooks**
  - Implement scheduling or webhook triggers to automatically execute `telemetry_scraper.py` and updating scripts immediately following real-world events.
  - Seamlessly ingest Qualifying results (Start Positions) as soon as the session ends to prep the model for Race Day.
  - Automatically pull final finish results and LapRaptor updates immediately following the dropping of the checkered flag.

- [ ] **Future Race Predictor Refinement**
  - Fix the bug where not all future season races are appearing in the selection dropdown.
  - Upgrade the synthetic feature generation for future races to make novel predictions per track type.
  - Integrate historic track finishes and similar track-type finishes for drivers, teams, and manufacturers.
  - Consider season-long trending results for drivers, teams, and manufacturers.
  - Incorporate Average Running Position (ARP) across the specific race, track type, and current season.

- [x] **Prediction Performance Signaling (Delta Visualization)**
  - Add visual signals to the predicted data grid to instantly show if a driver overperformed or underperformed their predicted finish.
  - Implement this using color coding (e.g., green/red) and explicit +/- delta values in the cells.

### Advanced Machine Learning Algorithm Exploration
To stay on the cutting edge of sports prediction, we want to expand beyond the baseline XGBoost ranker. Future milestones include integrating and benchmarking the following state-of-the-art algorithms:

- [ ] **LightGBM (LGBMRanker)**: Benchmark against XGBoost. LightGBM's leaf-wise tree growth often yields superior evaluation matrices in learning-to-rank problems and trains significantly faster.
- [ ] **CatBoost**: Ideal for natively digesting high-cardinality categorical features (e.g., specific Track Names, Teams, Manufacturers) without requiring bloated one-hot-encoded matrices.
- [ ] **Temporal Fusion Transformers (TFT)**: Transition to deep learning. TFT natively excels at multivariate time-series forecasting, uniquely supporting both static covariates (Track Type) and time-varying inputs (Driver Momentum/ARP) while natively outputting prediction intervals (reducing reliance on external Monte Carlo simulations).
- [ ] **Ensemble Stacking Meta-Learner**: Develop an ensemble framework that runs XGBRanker, LightGBM, and CatBoost concurrently, feeding their outputs into a final meta-regressor to establish the supreme consensus ranking.
