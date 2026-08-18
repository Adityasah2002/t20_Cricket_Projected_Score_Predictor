import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Page configuration
st.set_page_config(
    page_title="T20 Score Predictor | AI Analytics",
    page_icon="🏏",
    layout="centered"
)

# Custom cricket-themed CSS with high-contrast label overrides
st.markdown("""
<style>
    /* Main app background */
    .stApp {
        background: linear-gradient(135deg, #0d1b1e 0%, #16382c 50%, #0b1315 100%);
        font-family: 'Segoe UI', sans-serif;
    }
    
    /* Header box styling */
    .header-box {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 24px;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 24px;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    .header-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #4ade80 !important;
        margin-bottom: 4px;
    }
    .header-subtitle {
        font-size: 1rem;
        color: #cbd5e1 !important;
    }

    /* Force all widget labels to be bright and visible */
    label, .stSelectbox label, .stNumberInput label, .stSlider label {
        color: #f8fafc !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
    }

    /* Section headings */
    h4, h5, .stMarkdown h4, .stMarkdown h5 {
        color: #38bdf8 !important;
        font-weight: 700 !important;
    }

    /* Metric values & labels */
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 0.95rem !important;
    }
    [data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-weight: 700 !important;
    }

    /* Result Card */
    .result-container {
        background: linear-gradient(135deg, #065f46 0%, #047857 100%);
        border: 2px solid #34d399;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-top: 24px;
        box-shadow: 0 10px 25px -5px rgba(52, 211, 153, 0.3);
    }
    .result-title {
        font-size: 1.1rem;
        color: #d1fae5;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .result-score {
        font-size: 3.5rem;
        font-weight: 900;
        color: #ffffff;
        margin: 8px 0;
    }
    .result-range {
        font-size: 1.05rem;
        color: #a7f3d0;
    }
</style>
""", unsafe_allow_html=True)

import gzip

# Load the compressed trained model
@st.cache_resource
def load_pipeline():
    with gzip.open('pipe.pkl.gz', 'rb') as f:
        return pickle.load(f)

pipe = load_pipeline()

# Team and city definitions matching training dataset
teams = [
    'Australia', 'India', 'Bangladesh', 'New Zealand', 
    'South Africa', 'England', 'West Indies', 'Afghanistan', 
    'Pakistan', 'Sri Lanka', 'Zimbabwe'
]

cities = [
    'Colombo', 'Mirpur', 'Johannesburg', 'Dubai', 'Auckland', 
    'Cape Town', 'London', 'Pallekele', 'Barbados', 'Sydney', 
    'Melbourne', 'Durban', 'St Lucia', 'Wellington', 'Lauderhill', 
    'Hamilton', 'Centurion', 'Manchester', 'Abu Dhabi', 'Mumbai', 
    'Nottingham', 'Southampton', 'Mount Maunganui', 'Chittagong', 
    'Kolkata', 'Lahore', 'Delhi', 'Nagpur', 'Chandigarh', 'Adelaide', 
    'Bangalore', 'St Kitts', 'Cardiff', 'Christchurch', 'Trinidad'
]

# Header
st.markdown("""
<div class="header-box">
    <div class="header-title">🏏 T20 Match Score Predictor</div>
    <div class="header-subtitle">Machine Learning Engine for Real-Time 1st Innings Projections</div>
</div>
""", unsafe_allow_html=True)

# Section 1: Match Setup
st.markdown("#### 🏟️ Match Details")
c1, c2 = st.columns(2)
with c1:
    batting_team = st.selectbox('Select Batting Team', sorted(teams), index=teams.index('India') if 'India' in teams else 0)
with c2:
    bowling_team = st.selectbox('Select Bowling Team', sorted([t for t in teams if t != batting_team]))

city = st.selectbox('Select Host City / Venue', sorted(cities))

st.markdown("---")

# Section 2: Match Progress
st.markdown("#### 📊 Match Progression")
col3, col4, col5 = st.columns(3)
with col3:
    current_score = st.number_input('Current Score', min_value=0, max_value=350, value=75, step=1)
with col4:
    overs = st.number_input('Overs Completed (≥ 5.0)', min_value=5.0, max_value=19.5, value=10.0, step=0.1)
with col5:
    wickets = st.slider('Wickets Fallen', min_value=0, max_value=9, value=2, step=1)

last_five = st.number_input('Runs Scored in Last 5 Overs (30 balls)', min_value=0, max_value=150, value=42, step=1)

# Metric Calculations
balls_bowled = int(np.floor(overs)) * 6 + int(round((overs - np.floor(overs)) * 10))
balls_left = 120 - balls_bowled
wickets_left = 10 - wickets
crr = current_score / overs if overs > 0 else 0.0

st.markdown("---")
st.markdown("##### ⚡ Live Match Metrics")
m1, m2, m3 = st.columns(3)
m1.metric("Current Run Rate (CRR)", f"{crr:.2f}")
m2.metric("Balls Remaining", f"{balls_left}")
m3.metric("Wickets In Hand", f"{wickets_left}")

# Section 3: Prediction Trigger
st.markdown("---")
if st.button('⚡ Predict Final Score', use_container_width=True, type="primary"):
    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [city],
        'current_score': [current_score],
        'balls_left': [balls_left],
        'wickets_left': [wickets_left],
        'crr': [crr],
        'last_five': [last_five]
    })

    result = pipe.predict(input_df)
    predicted_score = int(round(result[0]))
    lower_bound = max(current_score, predicted_score - 5)
    upper_bound = predicted_score + 5

    st.markdown(f"""
    <div class="result-container">
        <div class="result-title">Projected 1st Innings Total</div>
        <div class="result-score">{predicted_score} Runs</div>
        <div class="result-range">Expected Range: <strong>{lower_bound} – {upper_bound}</strong> runs</div>
    </div>
    """, unsafe_allow_html=True)