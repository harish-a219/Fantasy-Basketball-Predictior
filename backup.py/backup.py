
import pandas as pd
import numpy as np
import streamlit as st
import warnings 
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')


#Kind of a user interface, but only to display the stats using streamlit.
st.set_page_config(
    page_title = 'NBA Fantasy Basketball Analytics'
    page_icon = 'whatever'
    layout = 'wide'
    initial_side_bar_state = 'expanded'
)

#Creating a mini world inside of a larger space is a class
class StreamlitFantasyBasketballApp:
    def __init__(self):
        self.games_details = None #Games details will hold games details
        self.players = None #Holds players stats in game
        self.teams = None 
        self.player_stats = None
        self.injury_model = None
        self.scoring_model = None 
        self.performance_model = None #Combines all main features
        self.scalar = StandardScalar()

        #None: "I dont have it yet, but I will fill it later. We are just assigning it to a value for now, which we will
        #fill in later"


#For this model, we will use the following weights to calculate the best Fantasy team
#1. PPG 2. APG 3. RPG 4. SPG 5. BPG.
#We will subtract the number of turnovers from each feature to find the most efficient player.

@st.Cache_Data() #Everytime you open Streamlit, don't reload the page. Use previous memory to load the information

def loadData(_self): #Attribute of our class
    """Load all NBA datasets using Cache"""
    try:
        games_details =  pd.read_csv('nba_game_data/games_details.csv')
        players = pd.read_csv('nba_game_data/players.csv')
        teams = pd.read_csv('nba_game_data/teams.csv')
        return games_details, players, teams
    except Exception as e: #The error part. If  the stuff in the try section works well, you will return everything
        #Otherwise, you go to the except section
        st.error(f"Error loading data: {e}")
        return None, None, None
    
def prepareData(_self): #Attribute of our class
    """Process and return the data"""
    with st.spinner('Fetching Data...'): 
        self.games_details, self.players, self.teams = self.LoadData()
        """We are making a spinner logo that says fetching data. Once the data loads, 
            the 3 attributes of our class become
            self.LoadData"""
    if self.games_details is None: #if it is still None at this point, it failed to load the data.
        st.error('Failed to Load Data. Please try again.')
        return False
    
    converted_minutes = self.games_details['MIN'] = pd.to_numeric(self.games_details['MIN'], Error = 'coerce') #converting the minutes format to a version the computer 
                                                                                            #can read
    active_players = self.games_details[(
        self.games_details['MIN'].notna()) &
        (self.games_details['MIN']> 0)].copy() #filtering active players

    #So I wasn't sure how to do this (creating the variable that handles all player stats), so I have two version of it. This is the first version, where I create different variables for each
    #key in the dictionary, then assign it to the respective value.

    #This is the second version, where I have strings as the value to each one in the dictionary.
    player_stats = active_players.groupby(['PLAYER_ID', 'PLAYER_NAME']).agg({'PTS':['mean','std', 'sum','count'], 
                                                                             'MIN':['mean','std','sum','count'], 
                                                                             'FGM': ['mean','std','sum','count'],
                                                                             'FG3M':['mean','std','sum','count']
                                                                             'REB':['mean','std','sum','count']
                                                                             'BLK':['mean','std','sum','count'],
                                                                             'AST':['mean','std','sum','count']
                                                                             })
    
    player_stats.columns = [f"{col[0]}_{col[1]}" if col[1] != '' else col[0] for col in player_stats.columns]
    player_stats = player_stats.reset_index()
    #This allows to get the string "PTS_mean", "REB_mean", etc instead of 'Pts: Mean', Reb: Mean, etc - column flattening
    
    #Categories for weighting the categories we will measure fantasy points with: 
    
    points = df['PTS_mean']/df['PTS_mean'].max()  
    rebounds = df['REB_mean']/df['REB_mean'].max()
    assist = df['AST_mean']/df['AST_mean'].max()
    block = df['BLK_mean']/df['BLK_mean'].max()
    stl = df['STL_mean']/df['STL_mean'].max()
    tov = df['TOV_mean']/df['TOV_mean'].max()

    weighted_categories = (points * 0.3 +
                       rebounds * 0.2 +
                       assist * 0.25 +
                       stl * 0.1 +
                       block * 0.15 +
                       tov * -1.0)


    fta_injury = (player_stats['FTA_mean'] / player_stats['FTA_mean'].max()) * 0.4 
    minutes_injury = (player_stats['MIN_mean']/ player_stats['MIN_mean'].max()) * 0.3 
    consistency_injury = (1 - player_stats['minutes_consistency']) * 0.3
    player_stats['injury_risk'] = fta_injury + minutes_injury + consistency_injury

    player_stats['physical_play'] = (player_stats['REB_mean'].fillna(0) + player_stats['BLK_mean'].fillna(0) + player_stats['PF_mean'].fillna(0)) // 3

    player_stats['fantasy_points'] = (
            player_stats['PTS_mean'].fillna(0) * 1.4 +
            player_stats['REB_mean'].fillna(0) * 1.2 +
            player_stats['AST_mean'].fillna(0) * 1.3 +
            player_stats['STL_mean'].fillna(0) * 1.3 +
            player_stats['BLK_mean'].fillna(0) * 1.2 +
            player_stats['TO_mean'].fillna(0) * (-1.5)
    )

    df_2 = pd.read_csv('Injury_History.csv')
    for player in df_2['Name']:
        count = df_2['Name'].value_counts()[player]
        if count <= 25:
            player_stats['fantasy_points'] = player_stats['fantasy_points'] + (player_stats['fantasty_points'] * (-0.05))
        elif count <= 35:
            player_stats['fantasy_points'] = player_stats['fantasy_points'] + (player_stats['fantasy_points'] * (-0.15))
        elif count > 35:
            player_stats['fantasy_points'] = player_stats['fantasy_points'] + (player_stats['fantasy_points'] * (-0.2))

