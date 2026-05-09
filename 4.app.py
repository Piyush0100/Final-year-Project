import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Pharmacy BI Dashboard", layout="wide")
st.title("Cloud-Based Business Intelligence: MVI Forecasting")
st.markdown("Predict future medicine demand and assess stockout vulnerability using XGBoost.")

# 1. Load the model and encoder
@st.cache_resource
def load_assets():
    model = joblib.load('optimized_xgboost_model.pkl')
    encoder = joblib.load('medicine_encoder.pkl') 
    return model, encoder

model, encoder = load_assets()

# 2. Sidebar Inputs
st.sidebar.header("Scenario Parameters")

medicine_names = [
    "Pantoprazole 40mg", 
    "Paracetamol 500mg", 
    "Cefixime Tablets 200mg", 
    "Cetirizine 10mg", 
    "Metrogyl 400mg"
]
selected_med = st.sidebar.selectbox("Select Target Medicine", options=medicine_names)

# Added: Days remaining in the bi-monthly period (from the research paper)
days_remaining = st.sidebar.slider("Days Remaining in Bi-Monthly Period", min_value=1, max_value=60, value=14)
current_stock = st.sidebar.number_input("Current Physical Stock (Units)", min_value=0, value=250)

st.sidebar.markdown("---")
st.sidebar.subheader("Today's Variables")
is_outbreak = st.sidebar.checkbox("Active outbreak?", value=False)
day_of_week = st.sidebar.selectbox(
    "Day of the Week", 
    options=[0, 1, 2, 3, 4, 5, 6], 
    format_func=lambda x: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][x]
)

st.sidebar.subheader("Recent Demand Context")
demand_lag_1 = st.sidebar.number_input("Demand Yesterday", min_value=0, value=15)
demand_lag_7 = st.sidebar.number_input("Demand Last Week", min_value=0, value=15)
demand_rolling_avg_7 = st.sidebar.slider("7-Day Avg", min_value=0.0, max_value=150.0, value=15.0)
demand_rolling_avg_14 = st.sidebar.slider("14-Day Avg", min_value=0.0, max_value=150.0, value=15.0)

# 3. Prediction & MVI Engine
if st.sidebar.button("Calculate MVI & Predict", type="primary"):
    
    med_mapping = {
        "Pantoprazole 40mg": "Med_01",
        "Paracetamol 500mg": "Med_02",
        "Cefixime Tablets 200mg": "Med_03",
        "Cetirizine 10mg": "Med_04",
        "Metrogyl 400mg": "Med_05"
    }
    internal_id = med_mapping[selected_med]
    med_numeric = encoder.transform([internal_id])[0]

    input_data = pd.DataFrame({
        'medicine_numeric': [med_numeric],
        'is_outbreak': [int(is_outbreak)],
        'day_of_week': [day_of_week],
        'demand_lag_1': [demand_lag_1],
        'demand_lag_7': [demand_lag_7],
        'demand_rolling_avg_7': [demand_rolling_avg_7],
        'demand_rolling_avg_14': [demand_rolling_avg_14]
    })

    # Base daily prediction from AI
    daily_prediction = model.predict(input_data)[0]
    
    # Paper Equation 2 & 4: Add +5 unit safety buffer and multiply by days remaining
    buffered_daily_need = daily_prediction + 5
    total_remaining_need = np.ceil(buffered_daily_need * days_remaining)
    
    # Paper Equation 5: The MVI Math
    safe_stock = current_stock if current_stock > 0 else 0.1 
    mvi_score = round(total_remaining_need / safe_stock, 2)

    # Status Logic
    if mvi_score <= 1.0:
        status, color = "Healthy", "green"
    elif 1.0 < mvi_score <= 1.15:
        status, color = "Warning", "orange"
    else:
        status, color = "Critical", "red"

    # 4. Display Results
    st.markdown("---")
    st.subheader(f"Vulnerability Assessment: {selected_med}")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Predicted Daily Need", f"{int(np.ceil(daily_prediction))} units")
    col2.metric(f"Total Need ({days_remaining} days)", f"{int(total_remaining_need)} units", delta="Includes 5% buffer")
    col3.metric("Current Stock", f"{int(current_stock)} units")
    col4.metric("MVI Score", mvi_score, delta=status, delta_color="inverse" if status == "Critical" else "normal")

    st.markdown(f"**Status:** :{color}[**{status}**] - " + 
                ("Adequate stock." if status == "Healthy" else 
                 "Procurement must be initiated without delay." if status == "Critical" else 
                 "Monitor closely, procurement needed soon."))

    # 5. Visualizations
    st.markdown("---")
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        # The Clustered Bar Chart from the Research Paper
        fig_bar = go.Figure(data=[
            go.Bar(name='Total Remaining Need', x=[selected_med], y=[total_remaining_need], marker_color='#4169E1'),
            go.Bar(name='Remaining Stock', x=[selected_med], y=[current_stock], marker_color='#FFA500')
        ])
        fig_bar.update_layout(title='Remaining Need vs. Physical Stock', barmode='group', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_chart2:
        # Mockup of Figure 5: Seasonal Trend Line
        # In a production app, this would pull from df.groupby('bi_month').mean()
        months = ['Jan-Feb', 'Mar-Apr', 'May-Jun', 'Jul-Aug', 'Sep-Oct', 'Nov-Dec']
        mock_trend = [200, 250, 220, 300, 280, 210] # Example shape
        
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(x=months, y=mock_trend, mode='lines+markers', name='Historical Avg', line=dict(color='#ff7f0e', width=3)))
        fig_line.update_layout(title='Historical Seasonal Trend (Bi-Monthly)', plot_bgcolor='rgba(0,0,0,0)', yaxis_title='Avg Units')
        st.plotly_chart(fig_line, use_container_width=True)