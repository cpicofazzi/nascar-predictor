"""
Main Streamlit application for the NASCAR Predictor.

This script acts as the entrypoint for the frontend GUI. It handles data 
retrieval from the local SQLite database, filtering options, initiating model 
training and predictions, and rendering interactive data exploration tabs.
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent))

from src.utils.db import get_connection
from src.features.processing import calculate_dfs_scoring, engineer_features
from src.models.predictor import NASCARPredictor, run_monte_carlo

@st.cache_data
def load_historical_data():
    """
    Loads all data explicitly for the Data Explorer Tab and core ML engine.
    
    Queries the database joined over `races` and `race_results` linking 
    metadata containing track names / parameters against historical finishing 
    performances. Casts numeric types suitably and enforces date safety.
    
    Returns:
        pd.DataFrame: Global DataFrame instance holding aggregated race data.
    """
    conn = get_connection()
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
        return pd.DataFrame()
        
    df['start_position'] = pd.to_numeric(df['start_position'], errors='coerce')
    df['finish_position'] = pd.to_numeric(df['finish_position'], errors='coerce')
    df['driver_rating'] = pd.to_numeric(df['driver_rating'], errors='coerce')
    df['laps_led'] = pd.to_numeric(df['laps_led'], errors='coerce').fillna(0)
    # Extract year from race_id for weighting (e.g., '2024036' -> 2024)
    df['year'] = df['race_id'].astype(str).str[:4].astype(int)
    
    # Ensure dates are strings for UI if mapped
    df['race_date'] = df['race_date'].fillna("Unknown")
    
    # Engineer Time-Series Features
    df = engineer_features(df)
    
    return df

@st.cache_data
def train_and_predict(selected_track_type, target_race_id, _df_full):
    """
    Trains model with time decay weights and predicts a specific race.
    
    Given a global DataFrame and target race id, this method holds out the 
    target race and trains an XGBoost Ranker model on the remainder. Newer years 
    receive heavier sample weight. It then queries active drivers and handles 
    interpolative fallbacks for simulating un-run modern races via 
    `run_monte_carlo`.
    
    Args:
        selected_track_type (str): Used to select archetype and map the baseline 
            chaos factor.
        target_race_id (int or string): Database Identifier representing the specific race to holdout and forecast on.
        _df_full (pd.DataFrame): Entire Historical subset loaded originally from sqlite db.
        
    Returns:
        tuple: (results_df, is_future_race, upcoming_race_dataframe)
            results_df (pd.DataFrame): Forecast matrix representing driver expected finish and metrics.
            is_future_race (bool): Flag indicating if finish targets are not currently natively known.
            upcoming_race (pd.DataFrame): Feature representation used against XGB Predictor loop.
    """
    df = _df_full.dropna(subset=['start_position', 'finish_position', 'driver_rating']).copy()
    
    # Exclude the target race from training data to avoid data leakage
    train_df = df[df['race_id'] != target_race_id].sort_values(by='race_id')
    
    if len(train_df) == 0:
        return None
        
    feature_cols = [
        'start_position', 'driver_rating', 
        'driver_track_history_avg', 'driver_type_history_avg',
        'team_type_history_avg', 'make_type_history_avg',
        'driver_momentum_5', 'driver_season_arp'
    ]
    X_train = train_df[feature_cols]
    
    def get_relevance(pos):
        if pos <= 5: return 5
        elif pos <= 10: return 4
        elif pos <= 20: return 3
        elif pos <= 30: return 2
        else: return 1
        
    y_train = train_df['finish_position'].apply(get_relevance)
    groups = train_df.groupby('race_id').size().values
    
    # Time Decay Weighting: 2026 & 2025 get 2.0 weight, 2024 gets 1.5, older gets 1.0
    def get_weight(year):
        if year >= 2025: return 2.0
        elif year == 2024: return 1.5
        return 1.0
        
    # XGBRanker expects one weight per group (race), not per row (driver)
    group_years = train_df.groupby('race_id')['year'].first()
    sample_weights = group_years.apply(get_weight).values
    
    predictor = NASCARPredictor()
    predictor.train(X_train, y_train, groups, sample_weights=sample_weights)
    
    # Prepare target race for prediction
    is_future_race = False
    upcoming_race = _df_full[_df_full['race_id'] == target_race_id].copy()
    
    if len(upcoming_race) == 0 or upcoming_race['start_position'].isna().all() or upcoming_race['finish_position'].isna().all():
        is_future_race = True
        
        # Determine the year and track for the target race
        target_info = _df_full[_df_full['race_id'] == target_race_id]
        if len(target_info) > 0:
            tr_year = target_info.iloc[0]['year']
            tr_track = target_info.iloc[0]['track_name']
        else:
            # Fallback if entirely missing from df_full
            tr_year = int(str(target_race_id)[:4])
            tr_track = "Unknown"
            tr_track_type = selected_track_type
            
        # Get active drivers (raced in the last 20 races)
        recent_races = _df_full.dropna(subset=['finish_position']).sort_values('race_id', ascending=False)
        recent_race_ids = recent_races['race_id'].unique()[:20]
        recent_df = recent_races[recent_races['race_id'].isin(recent_race_ids)]
        
        active_drivers = recent_df['driver_name'].value_counts()
        active_drivers = active_drivers[active_drivers > 3].index.tolist()
        
        synthetic_rows = []
        for d in active_drivers:
            driver_history = _df_full[(_df_full['driver_name'] == d) & _df_full['finish_position'].notna()]
            if len(driver_history) == 0: continue
            
            # 1. Driver's start position average (overall and at track)
            avg_start = driver_history['start_position'].mean()
            track_history = driver_history[driver_history['track_name'] == tr_track]
            if len(track_history) > 0:
                avg_track_start = track_history['start_position'].mean()
                pred_start = (avg_start + avg_track_start) / 2
            else:
                pred_start = avg_start
                
            # 2. Driver Rating Rolling Average (Season, Track, Team, Make)
            current_season = driver_history[driver_history['year'] == tr_year]['driver_rating'].mean()
            if pd.isna(current_season):
                current_season = driver_history[driver_history['year'] == (tr_year - 1)]['driver_rating'].mean()
                
            track_rating = track_history['driver_rating'].mean() if len(track_history) > 0 else current_season
            
            last_record = driver_history.iloc[-1]
            team, make = last_record.get('team', 'Unknown'), last_record.get('make', 'Unknown')
            
            team_rating = _df_full[(_df_full['team'] == team) & (_df_full['year'] >= tr_year - 1)]['driver_rating'].mean()
            make_rating = _df_full[(_df_full['make'] == make) & (_df_full['year'] >= tr_year - 1)]['driver_rating'].mean()
            
            # Blend rating (40% season, 30% track, 15% team, 15% make)
            pred_rating = np.nanmean([current_season, track_rating, team_rating, make_rating])
            
            # --- Novel Track/Team Performance Features ---
            trk_type = target_info.iloc[0]['track_type'] if len(target_info) > 0 else tr_track_type
            type_history = driver_history[driver_history['track_type'] == trk_type]
            
            curr_drv_trk_avg = track_history['finish_position'].mean() if len(track_history) > 0 else driver_history['finish_position'].mean()
            curr_drv_typ_avg = type_history['finish_position'].mean() if len(type_history) > 0 else driver_history['finish_position'].mean()
            
            team_typ_hist = _df_full[(_df_full['team'] == team) & (_df_full['track_type'] == trk_type)]['finish_position'].mean()
            make_typ_hist = _df_full[(_df_full['make'] == make) & (_df_full['track_type'] == trk_type)]['finish_position'].mean()
            
            curr_momentum = driver_history.sort_values('race_id').tail(5)['finish_position'].mean()
            
            curr_season_arp = driver_history[driver_history['year'] == tr_year]['average_running_position'].mean()
            if pd.isna(curr_season_arp): curr_season_arp = driver_history['average_running_position'].mean()
            
            # Base fallbacks
            if pd.isna(curr_drv_trk_avg): curr_drv_trk_avg = 20.0
            if pd.isna(curr_drv_typ_avg): curr_drv_typ_avg = 20.0
            if pd.isna(team_typ_hist): team_typ_hist = 20.0
            if pd.isna(make_typ_hist): make_typ_hist = 20.0
            if pd.isna(curr_momentum): curr_momentum = 20.0
            if pd.isna(curr_season_arp): curr_season_arp = 20.0
            
            synthetic_rows.append({
                'race_id': target_race_id,
                'driver_name': d,
                'start_position': pred_start,
                'driver_rating': pred_rating,
                'track_name': tr_track,
                'driver_track_history_avg': curr_drv_trk_avg,
                'driver_type_history_avg': curr_drv_typ_avg,
                'team_type_history_avg': team_typ_hist,
                'make_type_history_avg': make_typ_hist,
                'driver_momentum_5': curr_momentum,
                'driver_season_arp': curr_season_arp
            })
            
        upcoming_race = pd.DataFrame(synthetic_rows)

    X_pred = upcoming_race[feature_cols]
    drivers = upcoming_race['driver_name'].values
    
    raw_scores = predictor.predict(X_pred)
    simulations = run_monte_carlo(raw_scores, track_type=selected_track_type, num_simulations=5000)
    
    stats = []
    for idx, driver in enumerate(drivers):
        driver_finishes = np.where(simulations == idx)[1] + 1 
        avg_finish = np.mean(driver_finishes)
        top_5_prob = np.mean(driver_finishes <= 5)
        top_10_prob = np.mean(driver_finishes <= 10)
        start_pos = upcoming_race.iloc[idx]['start_position']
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
        
    results_df = pd.DataFrame(stats).sort_values(by="Expected Finish").reset_index(drop=True)
    return results_df, is_future_race, upcoming_race

def main():
    """
    Streamlit GUI entry point.
    
    Main method enforcing page configurations and generating reactive dropdowns
    and visualization metrics corresponding to standard execution patterns.
    """
    st.set_page_config(page_title="NASCAR Predictor Beta", layout="wide")
    st.title("🏁 NASCAR Cup Race Predictor")
    
    # Load all base data first
    df_full = load_historical_data()
    
    if df_full.empty:
        st.error("No data found in the database. Please run the `populate_db.py` script first.")
        return
        
    # Build a lookup map for the predictions dropdown, sorted descending by race_id inherently
    unique_races = df_full[['race_id', 'race_name', 'race_date', 'year']].drop_duplicates().copy()
    unique_races = unique_races.sort_values(by='race_id', ascending=False)
    
    race_map = {}
    for _, row in unique_races.iterrows():
        name = row['race_name'] if pd.notna(row['race_name']) else f"Race {row['race_id']}"
        date = row['race_date'] if pd.notna(row['race_date']) and row['race_date'] != "Unknown" else ""
        label = f"{name} - {date}" if date else name
        race_map[row['race_id']] = label
        
    # --- UI Setup ---
    tab1, tab2, tab3 = st.tabs(["🏎️ Race Predictions", "📊 Data Explorer", "📈 Performance Insights"])
    
    with tab1:
        st.write("Predict race outcomes using time-weighted XGBoost modeling and Monte Carlo simulations.")
        
        # --- Filters ---
        col1, col2, col3 = st.columns(3)
        with col1:
            years = sorted(unique_races['year'].dropna().unique().astype(int).tolist(), reverse=True)
            if not years: years = [2026, 2025, 2024, 2023, 2022]
            year_filter = st.selectbox("Race Year", years)
        with col2:
            archs = ["Any", "Intermediate", "Short Track", "Superspeedway", "Road Course"]
            race_type = st.selectbox("Track Archetype", archs)
            
        # Filter dropdown based on Year and Archetype
        filtered_races = unique_races[
            (unique_races['year'] == year_filter)
        ].copy()
        
        track_types = df_full[['race_id', 'track_type']].drop_duplicates()
        filtered_races = filtered_races.merge(track_types, on='race_id', how='left')
        
        if race_type != "Any":
            filtered_races = filtered_races[filtered_races['track_type'] == race_type]
        
        with col3:
            if len(filtered_races) == 0:
                st.warning("No races match criteria.")
                target_race = None
            else:
                target_race = st.selectbox(
                    "Race to Predict", 
                    options=filtered_races['race_id'].tolist(),
                    format_func=lambda x: race_map.get(x, str(x))
                )
        
        st.info("💡 **Model Logic**: Races from 2025/2026 receive 2x sample weights during XGBoost training to emphasize current momentum.")
        
        if target_race and st.button("Run Prediction Engine"):
            with st.spinner(f"Training XGBRanker & Running 5,000 Monte Carlo Simulations for: {race_map.get(target_race)}..."):
                results_df, is_fut, raw_race = train_and_predict(race_type, target_race, df_full)
                
            if results_df is not None and not results_df.empty:
                st.success(f"Simulation Complete. Evaluated {len(results_df)} drivers.")
                
                # If race has already happened, show Expected vs Actual and Deltas
                if not is_fut:
                    # 'raw_race' contains the actual finish positions
                    actuals_map = dict(zip(raw_race['driver_name'], raw_race['finish_position']))
                    results_df['Actual Finish'] = results_df['Driver'].map(actuals_map)
                    
                    # Calculate Delta: Expected - Actual. 
                    # If Expected is 15th, and Actual is 5th, Delta is +10 (overperformed by 10 spots)
                    results_df['Delta'] = results_df['Expected Finish'] - results_df['Actual Finish']
                    
                    # Style the DataFrame: Green text for positive, Red text for negative
                    def style_delta(val):
                        try:
                            v = float(val)
                            if v > 0:
                                # Saturated Green text (works well on dark and light themes)
                                return 'color: #00cc00; font-weight: bold;'
                            elif v < 0:
                                # Saturated Red text
                                return 'color: #ff2222; font-weight: bold;'
                            # Neutral
                            return 'color: gray;'
                        except:
                            return ''
                            
                    styled_df = results_df.style.applymap(style_delta, subset=['Delta']).format({
                        "Expected Finish": "{:.2f}",
                        "Actual Finish": "{:.0f}",
                        "Delta": "{:+.2f}"
                    })
                    st.dataframe(styled_df, use_container_width=True, height=600)
                else:
                    st.dataframe(results_df, use_container_width=True, height=600)
            else:
                st.warning("Insufficient data to run prediction for this specific race.")

    with tab2:
        st.write("Explore raw performance data across the Next Gen era (2022-Present).")
        
        col_refresh, _ = st.columns([1, 4])
        with col_refresh:
            if st.button("🔄 Refresh Data (Scrape Latest)"):
                with st.spinner("Scraping newest results... This may take a moment."):
                    from src.data.populate_db import populate_historical_data
                    populate_historical_data(start_year=2024, end_year=2026)
                    load_historical_data.clear()
                    train_and_predict.clear()
                    st.rerun()
        
        # Interactive filters for Data Explorer
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            years = sorted(df_full['year'].unique().tolist(), reverse=True)
            selected_years = st.multiselect("Filter by Year", years, default=years)
        with filter_col2:
            drivers = sorted(df_full['driver_name'].dropna().unique().tolist())
            selected_drivers = st.multiselect("Filter by Driver", drivers)
            
        # Apply filters
        explorer_df = df_full.copy()
        if selected_years:
            explorer_df = explorer_df[explorer_df['year'].isin(selected_years)]
        if selected_drivers:
            explorer_df = explorer_df[explorer_df['driver_name'].isin(selected_drivers)]
            
        # Organize columns for nicer viewing
        all_columns = explorer_df.columns.tolist()
        default_cols = ['race_id', 'race_name', 'track_name', 'track_type', 'race_date', 'driver_name', 'start_position', 'finish_position', 'laps_led', 'driver_rating']
        default_cols = [c for c in default_cols if c in all_columns]
        
        st.markdown("---")
        selected_columns = st.multiselect("Select Columns to Display", options=all_columns, default=default_cols)
        
        if selected_columns:
            explorer_df = explorer_df[selected_columns]
            
        st.dataframe(explorer_df, use_container_width=True, height=700)

    with tab3:
        st.header("Driver Performance & Momentum")
        st.markdown("Analyze expected driver trends based on recent output vs historical baseline.")
        
        # --- TRENDING DRIVERS DASHBOARD ---
        st.subheader("🔥 Trending Drivers (Buy Low / Sell High)")
        
        recent_races = df_full.dropna(subset=['finish_position']).sort_values('race_id')
        recent_races_list = recent_races['race_id'].unique()[-20:] # roughly last 20 races
        active_df = recent_races[recent_races['race_id'].isin(recent_races_list)]
        
        active_counts = active_df['driver_name'].value_counts()
        active_drivers = active_counts[active_counts >= 5].index.tolist()
        
        trend_data = []
        for d in active_drivers:
            d_hist = recent_races[recent_races['driver_name'] == d]
            if len(d_hist) < 5: continue
            
            career_avg = d_hist['finish_position'].mean()
            last_5_avg = d_hist.tail(5)['finish_position'].mean()
            
            # Momentum: Positive means outperforming career average
            trend_data.append({
                "Driver": d,
                "Career Avg Finish": round(career_avg, 1),
                "Last 5 Avg Finish": round(last_5_avg, 1),
                "Momentum (spots/race)": round(career_avg - last_5_avg, 1)
            })
            
        if trend_data:
            trend_df = pd.DataFrame(trend_data)
            
            # Split into Buy/Sell
            buy_df = trend_df[trend_df['Momentum (spots/race)'] > 0].sort_values('Momentum (spots/race)', ascending=False).head(10)
            sell_df = trend_df[trend_df['Momentum (spots/race)'] < 0].sort_values('Momentum (spots/race)', ascending=True).head(10)
            
            col_buy, col_sell = st.columns(2)
            with col_buy:
                st.success("🟢 Buy High (Trending Up: Exceeding Career Norms)")
                st.dataframe(buy_df, use_container_width=True, hide_index=True)
                
            with col_sell:
                st.error("🔴 Sell Low (Trending Down: Underperforming)")
                st.dataframe(sell_df, use_container_width=True, hide_index=True)
                
        st.markdown("---")
        
        # --- INTERACTIVE PLOTLY CHARTS ---
        st.subheader("📈 Driver Season Trajectory")
        
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            years_list = sorted(df_full['year'].dropna().unique().tolist(), reverse=True)
            chart_years = st.multiselect("Select Season(s)", years_list, default=[years_list[0]], key='chart_yr')
        
        with col_chart2:
            if chart_years:
                season_drivers = df_full[(df_full['year'].isin(chart_years)) & df_full['finish_position'].notna()]['driver_name'].unique()
            else:
                season_drivers = []
            chart_drivers = st.multiselect("Select Driver(s)", sorted(season_drivers), key='chart_dr')
            
        if chart_years and chart_drivers:
            plot_df = df_full[(df_full['year'].isin(chart_years)) & (df_full['driver_name'].isin(chart_drivers))].copy()
            
            if not plot_df.empty:
                plot_df = plot_df.sort_values('race_id')
                plot_df['race_name_short'] = plot_df['track_name'] + " (" + plot_df['race_date'].astype(str) + ")"
                
                fig = go.Figure()
                colors = px.colors.qualitative.Plotly
                
                for idx, driver in enumerate(chart_drivers):
                    d_df = plot_df[plot_df['driver_name'] == driver]
                    if d_df.empty: continue
                    
                    c = colors[idx % len(colors)]
                    
                    fig.add_trace(go.Scatter(x=d_df['race_name_short'], y=d_df['finish_position'], 
                                             mode='lines+markers', name=f'{driver} (Finish)', line=dict(color=c, width=3)))
                    
                    # Add ARP if available
                    if 'average_running_position' in d_df.columns and not d_df['average_running_position'].isna().all():
                        fig.add_trace(go.Scatter(x=d_df['race_name_short'], y=d_df['average_running_position'], 
                                                 mode='lines+markers', name=f'{driver} (ARP)', line=dict(color=c, width=2, dash='dot')))
                                                 
                title_years = ", ".join(map(str, sorted(chart_years)))
                fig.update_layout(
                    title=f"Performance Trajectory - Seasons: {title_years}",
                    yaxis_title="Position (1 is Best)",
                    yaxis=dict(autorange="reversed"), # 1st place at the top
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No data found for this selection.")
        else:
            st.info("Please select at least one season and one driver to view trajectories.")
            
        # --- TEAM / MANUFACTURER AGGREGATES ---
        st.markdown("---")
        st.subheader("🏢 Manufacturer Win & Top 5 Shares")
        
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            years_list = ["All"] + sorted(df_full['year'].unique().tolist(), reverse=True)
            agg_year = st.selectbox("Select Season to Aggregate", years_list, key='agg_yr')
            
        if agg_year != "All":
            year_df = df_full[(df_full['year'] == agg_year) & df_full['finish_position'].notna()].copy()
            title_year = str(agg_year)
        else:
            year_df = df_full[df_full['finish_position'].notna()].copy()
            title_year = "All-Time"
        
        with col_f2:
            track_types = ["All"] + sorted(year_df['track_type'].dropna().unique().tolist())
            agg_type = st.selectbox("Filter by Track Type", track_types, key='agg_type')
            
        if agg_type != "All":
            type_df = year_df[year_df['track_type'] == agg_type]
        else:
            type_df = year_df
            
        with col_f3:
            tracks = ["All"] + sorted(type_df['track_name'].dropna().unique().tolist())
            agg_track = st.selectbox("Filter by Specific Track", tracks, key='agg_trk')
            
        agg_df = type_df.copy()
        if agg_track != "All":
            agg_df = agg_df[agg_df['track_name'] == agg_track]
        
        if not agg_df.empty:
            agg_df['Is Win'] = (agg_df['finish_position'] == 1).astype(int)
            agg_df['Is Top 5'] = (agg_df['finish_position'] <= 5).astype(int)
            
            make_stats = agg_df.groupby('make').agg(
                Wins=('Is Win', 'sum'),
                Top_5s=('Is Top 5', 'sum')
            ).reset_index()
            
            make_stats = make_stats[make_stats['make'] != 'Unknown']
            
            # Typical NASCAR primary colors
            color_map = {'Chevrolet': '#FFB300', 'Ford': '#0033A0', 'Toyota': '#EB0A1E'}
            
            title_suffix = ""
            if agg_track != "All":
                title_suffix = f" at {agg_track}"
            elif agg_type != "All":
                title_suffix = f" on {agg_type} Tracks"
            
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                if make_stats['Wins'].sum() > 0:
                    fig_pie = px.pie(make_stats, values='Wins', names='make', title=f"{title_year} Manufacturer Wins{title_suffix}",
                                     color='make', color_discrete_map=color_map)
                    st.plotly_chart(fig_pie, use_container_width=True)
                else:
                    st.info(f"No wins recorded yet for this selection{title_suffix}.")
                
            with col_m2:
                if make_stats['Top_5s'].sum() > 0:
                    fig_bar = px.bar(make_stats.sort_values('Top_5s', ascending=False), x='make', y='Top_5s', 
                                     title=f"{title_year} Top 5 Finishes by Manufacturer{title_suffix}",
                                     color='make', color_discrete_map=color_map, text='Top_5s')
                    fig_bar.update_traces(textposition='outside')
                    st.plotly_chart(fig_bar, use_container_width=True)
                else:
                    st.info(f"No Top 5s recorded yet for this selection{title_suffix}.")

if __name__ == "__main__":
    main()
