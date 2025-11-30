
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, accuracy_score
import warnings
import os, sys, subprocess
warnings.filterwarnings('ignore')

def createMarkers(): 
    st.set_page_config(
        page_title="Fantasy Basketball Predictor",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown("""
        <style>
            .main-header {
                font-size: 3rem;
                color: #1f77b4;
                text-align: center;
                margin-bottom: 2rem;
            }
            .metric-card {
                background-color: #f0f2f6;
                padding: 1rem;
                border-radius: 0.5rem;
                margin: 0.5rem 0;
            }
            .team-card {
                background-color: #e8f4fd;
                padding: 1rem;
                border-radius: 0.5rem;
                margin: 0.5rem 0;
                border-left: 4px solid #1f77b4;
            }
            .section-header {
                font-size: 1.5rem;
                color: #2c3e50;
                margin-top: 2rem;
                margin-bottom: 1rem;
            }
            .position-card {
                background-color: #f8f9fa;
                padding: 1rem;
                border-radius: 0.5rem;
                margin: 0.5rem 0;
                border-left: 4px solid #28a745;
            }
            .player-card {
                background-color: rgba(61, 157, 243, 0.2);
                padding: 1rem;
                border-radius: 0.5rem;
                margin: 0.5rem 0;
                border-left: 4px solid #ffc107;
            }
            .injury-high {
                background-color: #f8d7da;
                border-left: 4px solid #dc3545;
            }
            .injury-medium {
                background-color: #fff3cd;
                border-left: 4px solid #ffc107;
            }
            .injury-low {
                background-color: #d1ecf1;
                border-left: 4px solid #17a2b8;
            }
        </style>
        """, unsafe_allow_html=True)


@st.cache_data
def load_data():
        """Load and prepare all datasets"""
       
        # Load NBA Player Stats 1998-2025
        try:
            nba_stats_df = pd.read_csv('./dataset_new/NBA Player Stats_1998-2025.csv')
            st.success("✅ Successfully loaded NBA Player Stats 1998-2025")
           
            # Show available years
            available_years = sorted(nba_stats_df['Year'].unique())
            available = [str(year) for year in available_years]
            st.info(f"📊 Available years in dataset: {", ".join(available)}")
           
        except Exception as e:
            st.error(f"❌ Error loading NBA Player Stats: {e}")
            return None, None, None
       
        # Load injury data
        try:
            injuries_df = pd.read_csv('./dataset_new/injuries_2010-2020.csv')
            injury_stats_df = pd.read_csv('./dataset_new/NBA Player Injury Stats(1951 - 2023).csv')
            st.success("✅ Successfully loaded injury data")
           
            # Show injury data structure
            st.info(f"📊 Injury data columns: {", ".join(list(injuries_df.columns))}")
            st.info(f"📊 Injury stats columns: {", ".join(list(injury_stats_df.columns))}")
           
        except Exception as e:
            st.error(f"❌ Error loading injury data: {e}")
            return None, None, None
       
        return nba_stats_df, injuries_df, injury_stats_df


@st.cache_data
def process_current_players(nba_stats_df):
        """Process current players from 2024-2025 season"""
       
        # Filter for 2024-2025 season only (Year column)
        current_season = nba_stats_df[nba_stats_df['Year'] == 2025].copy()
        st.info(f"📊 Players in 2025 season: {len(current_season)}")
       
        # Calculate per-player averages for current season
        player_stats = current_season.groupby('Player').agg({
            'PTS': 'mean',
            'FT': 'mean',
            'TRB': 'mean',
            'AST': 'mean',
            'BLK': 'mean',
            'TOV': 'mean',
            'G': 'sum'  # Games played
        }).reset_index()
       
        # Only keep players with significant games played (at least 10 games)
        player_stats = player_stats[player_stats['G'] >= 10]
       
        st.info(f"📊 Players with 10+ games: {len(player_stats)}")
       
        # Rename columns for consistency
        player_stats.columns = ['PLAYER_NAME', 'PTS_AVG', 'FTM_AVG', 'REB_AVG',
                            'AST_AVG', 'BLK_AVG', 'TOV_AVG', 'GAMES_PLAYED']
       
        return player_stats


@st.cache_data
def process_injury_data(injuries_df, injury_stats_df):
        """Process injury data to calculate injury risk scores"""
       
        # Count injuries per player from 2010-2020 data
        injury_counts = injuries_df.groupby('Relinquished').size().reset_index(name='INJURY_COUNT')
        injury_counts.columns = ['PLAYER_NAME', 'INJURY_COUNT']
       
        # For the injury stats data, we'll use the Relinquished column as player name
        # Since the injury stats file seems to have the same structure as injuries_2010-2020
        if 'Relinquished' in injury_stats_df.columns:
            injury_stats_counts = injury_stats_df.groupby('Relinquished').size().reset_index(name='INJURY_COUNT_EXTENDED')
            injury_stats_counts.columns = ['PLAYER_NAME', 'INJURY_COUNT_EXTENDED']
           
            # Combine both injury datasets
            injury_risk = injury_counts.merge(injury_stats_counts, on='PLAYER_NAME', how='outer')
            injury_risk = injury_risk.fillna(0)
           
            # Sum up total injuries from both sources
            injury_risk['INJURY_COUNT'] = injury_risk['INJURY_COUNT'] + injury_risk['INJURY_COUNT_EXTENDED']
            injury_risk = injury_risk[['PLAYER_NAME', 'INJURY_COUNT']]
        else:
            # If structure is different, just use the 2010-2020 data
            injury_risk = injury_counts
       
        return injury_risk


@st.cache_data
def calculate_fantasy_scores(player_stats, injury_risk):
        """Calculate fantasy basketball scores using the weighted formula"""
       
        # Merge player stats with injury data - ONLY players in BOTH datasets
        fantasy_data = player_stats.merge(injury_risk, on='PLAYER_NAME', how='inner') # "If one player appears in injury dataset but not in game dataset, we discard it --> how = inner"
       
        if len(fantasy_data) == 0:
            st.error("❌ No players found in both stats and injury datasets!")
            return None
       
        # Normalize performance stats (0-1 scale)
        performance_cols = ['PTS_AVG', 'FTM_AVG', 'REB_AVG', 'AST_AVG', 'BLK_AVG']
       
        for col in performance_cols:
            fantasy_data[f'{col}_NORM'] = (fantasy_data[col] - fantasy_data[col].min()) / \
                                        (fantasy_data[col].max() - fantasy_data[col].min())
       
        # Normalize turnovers (lower is better, so we invert and make it negative)
        fantasy_data['TOV_NORM'] = 1 - (fantasy_data['TOV_AVG'] - fantasy_data['TOV_AVG'].min()) / \
                                    (fantasy_data['TOV_AVG'].max() - fantasy_data['TOV_AVG'].min())


        # Calculate performance score (70% weight) - turnovers are NEGATIVE
        fantasy_data['PERFORMANCE_SCORE'] = (
            0.35 * fantasy_data['PTS_AVG_NORM'] +      # Points (most important)
            0.10 * fantasy_data['FTM_AVG_NORM'] +      # Free throws
            0.15 * fantasy_data['REB_AVG_NORM'] +      # Rebounds
            0.20 * fantasy_data['AST_AVG_NORM'] +      # Assists
            0.05 * fantasy_data['BLK_AVG_NORM'] +      # Blocks
            -0.15 * fantasy_data['TOV_NORM']           # Turnovers (NEGATIVE - we want least)
           
        )
        return fantasy_data


def get_injury_category(injury_count):
        'Categorized Injury List'
        if injury_count >= 4:
            return 'high', 'injury high'
        elif injury_count >=2:
            return 'medium', 'injury medium'
        else:
            return 'low', 'injury low'

def createTeams(fantasy_data, nba_stats_df):
        point_guards = []
        shooting_guards = []
        small_forwards = []
        power_forwards = []
        centers = []
       
        for _, row in nba_stats_df.iterrows(): #Loop through each index row in the column inside the nba_stats_df df.
            if row['MIN'] > 10 and row['Year'] >= 2022:
                    if row['POS'] == 'PG' and row['AST'] > 5:
                        point_guards.append(row['PLAYER'])
                    elif row['POS'] in ['SG', 'SG-SF']:
                        if row['PTS'] > 12:
                            shooting_guards.append(row['PLAYER'])
                        else:
                            small_forwards.append(row['PLAYER'])
                    elif row['POS'] == 'SF':
                        small_forwards.append(row['PLAYER'])
                    elif row['POS'] in ['SF-PF','PF']:
                        power_forwards.append(row['PLAYER'])
                    elif row['POS'] == 'C' and row['TRB'] >= 7:
                        centers.append(row['PLAYER'])

        sorted_players = fantasy_data.sort_values('PERFORMANCE_SCORE', ascending = False).copy()
        positions = ['PG', 'SG', 'SF', 'PF', 'C']

        teams = []
        for team in range(5):
            team_players = []
            team_score = 0


            for pos in positions:
                best_players = sorted_players[sorted_players['POSITION'] == pos]
                if not best_players.empty:
                    best_player = best_players.iloc[0]
                    team_players.append(best_player)
                    team_score += best_player['PERFORMANCE_SCORE']
                    # Drop that player so they can’t be picked again
                    sorted_players = sorted_players.drop(best_player.name)
                if team_players:
                    teams.append(team_players, team_score)

        features = ['PTS_AVG', 'FTM_AVG', 'TOV_AVG', 'INJURY_COUNT', 'BLK_AVG', 'REB_AVG', 'AST_AVG']
        X = fantasy_data[features].fillna(0)
        y = fantasy_data['PERFORMANCE_SCORE']

        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=50, test_size=0.2)
        rfr = RandomForestRegressor(n_estimators = 100, random_state = 42)
        rfr.fit(X_train, y_train)
        y_prediction = rfr.predict(X_test)
        mse = mean_squared_error(y_test, y_prediction)
        r2_score = r2_score(y_test, y_prediction)
        print('Model trained successfully!')
        print('Mean Squared Error: ' , mse)
        print('R Squared Error: ', r2_score)
        

        #Lines 298-300: Converting from a 1 or 0 to a True or False value. Converting from a regressor model to classification model. 
        y_binary = (y > y.median()).astype(int)
        y_test_binary = (y_test > y.median()).astype(int)
        y_pred_binary = (y_prediction > y.median()).astype(int)

        try: 
            auc = roc_auc_score(y_test_binary, y_prediction)
        except:
            auc = 0.5  # fallback if it fails ---> more of a random guess than a prediction

        accuracy = accuracy_score(y_test_binary, y_pred_binary)

        return X_test, y_test, mse, r2_score, y_pred_binary, y_prediction, auc, accuracy, features


def main():
   """Main Streamlit application"""
   createMarkers()
   # Header
   st.markdown('<h1 class="main-header"> Fantasy Basketball Predictor</h1>', unsafe_allow_html=True)
   st.markdown("### Predict the Top Fantasy Basketball Players using ML")
   st.markdown("**Filter: Current Players (2024-2025 Season) with Injury Data**")
  
   # Load data
   with st.spinner("Loading and processing data..."):
       nba_stats_df, injuries_df, injury_stats_df = load_data()
      
       if nba_stats_df is None:
           st.error("❌ Failed to load data. Please check your file paths.")
           return
      
       # Process data
       player_stats = process_current_players(nba_stats_df)
       injury_risk = process_injury_data(injuries_df, injury_stats_df)
       fantasy_data = calculate_fantasy_scores(player_stats, injury_risk)
      
       if fantasy_data is None:
           st.error("❌ No valid players found. Please check your data.")
           return
          
       # Positions come from NBA stats ('POSITION'); no heuristic assignment
  
   st.success("✅ Data loaded and processed successfully!")
  
  
   st.markdown('<h2 class="section-header"> Data Overview</h2>', unsafe_allow_html=True)
    
   col1, col2, col3 = st.columns(3)
   with col1:
        st.metric("Current Players (2024-25)", len(fantasy_data))
   with col2:
        st.metric("Players with Injury Data", len(injury_risk))
   with col3:
        st.metric("Total NBA Stats Records", len(nba_stats_df))

   # Top 10 Players
   st.markdown('<h2 class="section-header"> Top 10 Current Fantasy Players</h2>', unsafe_allow_html=True)
  
   top_10_players = fantasy_data.sort_values('PERFORMANCE_SCORE', ascending=False).head(10)
  
   for i, (_, player) in enumerate(top_10_players.iterrows(), 1):
       injury_count = player['INJURY_COUNT']
       injury_category, injury_class = get_injury_category(injury_count)
       st.markdown(f"""
       <div class="player-card {injury_class}">
       <h3>#{i} {player['PLAYER_NAME']}</h3>
   
       <p><strong>Stats:</strong> {player['PTS_AVG']:.1f} PTS, {player['REB_AVG']:.1f} REB, {player['AST_AVG']:.1f} AST, {player['FTM_AVG']:.1f} FTM, {player['BLK_AVG']:.1f} BLK, {player['TOV_AVG']:.1f} TOV</p>
       <p><strong>Games Played:</strong> {player['GAMES_PLAYED']}</p>
       </div>
       """, unsafe_allow_html=True)
       #{player['TEAM']} 
       #—({player['POSITION']})
if __name__ == "__main__":
    if get_script_run_ctx() is None:
        script_path = os.path.abspath(__file__)
        subprocess.run([sys.executable, "-m","streamlit", "run", script_path])
    else:
        main()

       #    <p><strong>Fantasy:</strong> {player['FANTASY_PCT']:.1f}%</p>
       #<p><strong>Performance:</strong> {player['PERFORMANCE_PCT']:.1f}%</p>