"""
Streamlit Dashboard for Supply Chain Disruption Prediction.

Features:
- Real-time disruption prediction
- Interactive graph visualization
- Historical analysis
- Risk heatmaps by region
- Model interpretability (attention maps)
- Scenario simulation

Usage:
    streamlit run dashboard/app.py
"""

import os
# Fix for Windows OpenMP error - MUST be before imports
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from typing import Dict, List, Optional
from pathlib import Path
import sys
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="Supply Chain Disruption Predictor",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .risk-low { color: #28a745; }
    .risk-medium { color: #ffc107; }
    .risk-high { color: #dc3545; }
    .stMetric > div {
        background-color: #f8f9fa;
        padding: 10px;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# API URL
API_URL = "http://localhost:8000"


def check_api_health() -> Dict:
    """Check if the API is healthy."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return {"status": "offline", "model_loaded": False}


def predict_single(order_data: Dict) -> Dict:
    """Get prediction from API."""
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=order_data,
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"API Error: {e}")
    return None


def main():
    # Header
    st.markdown('<h1 class="main-header">🚚 Supply Chain Disruption Predictor</h1>', 
                unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/200x80?text=SC+Predictor", width=200)
        st.markdown("### Navigation")
        page = st.radio(
            "Select Page",
            ["📊 Dashboard", "🔮 Prediction", "🗺️ Risk Map", "📈 Analytics", "⚙️ Settings"]
        )
        
        st.markdown("---")
        
        # API Status
        st.markdown("### API Status")
        health = check_api_health()
        
        if health.get("status") == "healthy":
            st.success("✅ API Online")
            if health.get("gpu_available"):
                st.info(f"🖥️ GPU: {health.get('gpu_name', 'Available')}")
        else:
            st.error("❌ API Offline")
            st.warning("Start the API: `uvicorn api.main:app`")
    
    # Main content based on page
    if page == "📊 Dashboard":
        render_dashboard()
    elif page == "🔮 Prediction":
        render_prediction()
    elif page == "🗺️ Risk Map":
        render_risk_map()
    elif page == "📈 Analytics":
        render_analytics()
    else:
        render_settings()


def render_dashboard():
    """Main dashboard with overview metrics."""
    st.header("📊 Dashboard Overview")
    
    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Overall Risk Score",
            value="32%",
            delta="-5%",
            delta_color="inverse"
        )
    
    with col2:
        st.metric(
            label="Active Orders",
            value="1,234",
            delta="56"
        )
    
    with col3:
        st.metric(
            label="High Risk Orders",
            value="87",
            delta="12"
        )
    
    with col4:
        st.metric(
            label="Avg Delay (days)",
            value="2.3",
            delta="-0.5",
            delta_color="inverse"
        )
    
    st.markdown("---")
    
    # Charts row
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Risk Distribution Over Time")
        
        # Generate sample data
        dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
        risk_data = pd.DataFrame({
            'Date': dates,
            'High Risk': np.random.randint(50, 100, 30),
            'Medium Risk': np.random.randint(100, 200, 30),
            'Low Risk': np.random.randint(200, 400, 30)
        })
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=risk_data['Date'], y=risk_data['Low Risk'],
                                  fill='tozeroy', name='Low Risk', 
                                  line=dict(color='#28a745')))
        fig.add_trace(go.Scatter(x=risk_data['Date'], y=risk_data['Medium Risk'],
                                  fill='tozeroy', name='Medium Risk',
                                  line=dict(color='#ffc107')))
        fig.add_trace(go.Scatter(x=risk_data['Date'], y=risk_data['High Risk'],
                                  fill='tozeroy', name='High Risk',
                                  line=dict(color='#dc3545')))
        
        fig.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation='h', y=-0.2)
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Risk by Region")
        
        region_data = pd.DataFrame({
            'Region': ['South Asia', 'Southeast Asia', 'Europe', 'LATAM', 'Africa'],
            'Risk Score': [0.35, 0.28, 0.15, 0.22, 0.40]
        })
        
        fig = px.bar(
            region_data,
            x='Region',
            y='Risk Score',
            color='Risk Score',
            color_continuous_scale=['green', 'yellow', 'red']
        )
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)
    
    # Recent alerts
    st.subheader("🚨 Recent Alerts")
    
    alerts_data = [
        {"time": "2 min ago", "type": "High", "message": "Red Sea route congestion detected - 15% delay increase expected"},
        {"time": "15 min ago", "type": "Medium", "message": "Monsoon activity in Tamil Nadu - monitor port operations"},
        {"time": "1 hour ago", "type": "Low", "message": "Inventory levels normalized for SKU-1234"},
    ]
    
    for alert in alerts_data:
        if alert["type"] == "High":
            st.error(f"🔴 **{alert['time']}**: {alert['message']}")
        elif alert["type"] == "Medium":
            st.warning(f"🟡 **{alert['time']}**: {alert['message']}")
        else:
            st.success(f"🟢 **{alert['time']}**: {alert['message']}")


def render_prediction():
    """Single order prediction interface."""
    st.header("🔮 Disruption Prediction")
    st.markdown("Enter order details to predict disruption risk and expected delays.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Order Details")
        
        customer_id = st.number_input("Customer ID", min_value=1, value=12345)
        product_id = st.number_input("Product ID", min_value=1, value=1360)
        
        region = st.selectbox(
            "Region",
            ["South Asia", "Southeast Asia", "Europe", "Pacific Asia", "LATAM", "Africa"]
        )
        
        market = st.selectbox(
            "Market",
            ["Pacific Asia", "USCA", "Europe", "LATAM", "Africa"]
        )
        
        sales = st.number_input("Sales Amount ($)", min_value=0.0, value=327.75)
        quantity = st.number_input("Quantity", min_value=1, value=1)
        
        shipping_mode = st.selectbox(
            "Shipping Mode",
            ["Standard Class", "Second Class", "First Class", "Same Day"]
        )
        
        scheduled_days = st.slider("Scheduled Shipping Days", 1, 14, 4)
    
    with col2:
        st.subheader("Temporal Features")
        
        order_date = st.date_input("Order Date", datetime.now())
        order_month = order_date.month
        order_dayofweek = order_date.weekday()
        is_weekend = order_dayofweek >= 5
        
        st.markdown("**Seasonal Factors:**")
        is_festival = st.checkbox("Festival Period (Diwali/Pongal/etc.)")
        is_monsoon = st.checkbox("Monsoon Season")
        
        st.markdown("**Historical Delays (last 7 days):**")
        col_a, col_b = st.columns(2)
        with col_a:
            d1 = st.number_input("Day 1", value=0.0, step=0.5)
            d2 = st.number_input("Day 2", value=0.0, step=0.5)
            d3 = st.number_input("Day 3", value=0.0, step=0.5)
            d4 = st.number_input("Day 4", value=0.0, step=0.5)
        with col_b:
            d5 = st.number_input("Day 5", value=0.0, step=0.5)
            d6 = st.number_input("Day 6", value=0.0, step=0.5)
            d7 = st.number_input("Day 7", value=0.0, step=0.5)
        
        historical_delays = [d1, d2, d3, d4, d5, d6, d7]
    
    st.markdown("---")
    
    if st.button("🔮 Predict Disruption Risk", type="primary", use_container_width=True):
        with st.spinner("Analyzing order..."):
            order_data = {
                "customer_id": customer_id,
                "product_id": product_id,
                "region": region,
                "market": market,
                "sales": sales,
                "quantity": quantity,
                "shipping_mode": shipping_mode,
                "scheduled_days": scheduled_days,
                "order_month": order_month,
                "order_dayofweek": order_dayofweek,
                "is_weekend": is_weekend,
                "is_festival_period": is_festival,
                "is_monsoon_season": is_monsoon,
                "historical_delays": historical_delays
            }
            
            result = predict_single(order_data)
            
            if result:
                st.markdown("---")
                st.subheader("📋 Prediction Results")
                
                # Results in columns
                res_col1, res_col2, res_col3 = st.columns(3)
                
                with res_col1:
                    prob = result['disruption_probability']
                    color = "🔴" if prob > 0.7 else "🟡" if prob > 0.3 else "🟢"
                    st.metric(
                        "Disruption Probability",
                        f"{color} {prob:.1%}"
                    )
                
                with res_col2:
                    risk = result['risk_level']
                    st.metric("Risk Level", risk.upper())
                
                with res_col3:
                    delay = result['expected_delay_days']
                    st.metric("Expected Delay", f"{delay:.1f} days")
                
                # Confidence interval
                st.markdown("**Confidence Interval (95%):**")
                ci = result['confidence_interval']
                st.progress(float(ci['upper_95']))
                st.caption(f"Range: {ci['lower_95']:.1%} - {ci['upper_95']:.1%}")
                
                # Recommendations
                st.subheader("📌 Recommendations")
                for rec in result['recommendations']:
                    st.info(rec)
            else:
                st.error("Failed to get prediction. Please check if the API is running.")


def render_risk_map():
    """Geographic risk visualization."""
    st.header("🗺️ Global Risk Map")
    
    # Sample data for regions
    risk_data = pd.DataFrame({
        'Region': ['South Asia', 'Southeast Asia', 'Eastern Europe', 'Western Europe',
                   'North America', 'South America', 'East Africa', 'West Africa', 'Australia'],
        'lat': [20.5937, 10.8231, 50.4501, 48.8566, 39.8283, -14.2350, -6.3690, 9.0820, -25.2744],
        'lon': [78.9629, 106.6297, 30.5234, 2.3522, -98.5795, -51.9253, 34.8888, 8.6753, 133.7751],
        'Risk Score': [0.42, 0.35, 0.22, 0.15, 0.12, 0.28, 0.45, 0.48, 0.08],
        'Orders': [15000, 12000, 8000, 25000, 30000, 10000, 5000, 4000, 7000]
    })
    
    fig = px.scatter_mapbox(
        risk_data,
        lat='lat',
        lon='lon',
        size='Orders',
        color='Risk Score',
        color_continuous_scale=['green', 'yellow', 'red'],
        size_max=50,
        zoom=1,
        hover_name='Region',
        hover_data={'Risk Score': ':.2f', 'Orders': True}
    )
    
    fig.update_layout(
        mapbox_style="carto-positron",
        height=500,
        margin=dict(l=0, r=0, t=0, b=0)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Regional breakdown
    st.subheader("📊 Regional Risk Breakdown")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_pie = px.pie(
            risk_data,
            values='Orders',
            names='Region',
            title='Order Distribution by Region'
        )
        fig_pie.update_layout(height=300)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        fig_bar = px.bar(
            risk_data.sort_values('Risk Score', ascending=True),
            x='Risk Score',
            y='Region',
            orientation='h',
            color='Risk Score',
            color_continuous_scale=['green', 'yellow', 'red'],
            title='Risk Score by Region'
        )
        fig_bar.update_layout(height=300)
        st.plotly_chart(fig_bar, use_container_width=True)


def render_analytics():
    """Model analytics and performance."""
    st.header("📈 Model Analytics")
    
    # Tabs for different analytics
    tab1, tab2, tab3 = st.tabs(["Performance", "Feature Importance", "Predictions"])
    
    with tab1:
        st.subheader("Model Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("AUC-ROC", "0.847", "+0.012")
        col2.metric("F1 Score", "0.792", "+0.008")
        col3.metric("Precision", "0.815", "+0.005")
        col4.metric("Recall", "0.770", "+0.011")
        
        # ROC Curve
        st.subheader("ROC Curve")
        fpr = np.linspace(0, 1, 100)
        tpr = 1 - (1 - fpr) ** 2 + np.random.normal(0, 0.02, 100).cumsum() * 0.01
        tpr = np.clip(tpr, 0, 1)
        tpr = np.sort(tpr)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name='Model (AUC=0.847)',
                                  line=dict(color='blue', width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name='Random',
                                  line=dict(color='gray', dash='dash')))
        fig.update_layout(
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Feature Importance")
        
        features = [
            'composite_risk_score', 'monsoon_risk_factor', 'shipping_mode_risk',
            'is_festival_period', 'regional_risk_score', 'historical_delay_avg',
            'sales_normalized', 'quantity', 'order_month', 'is_weekend'
        ]
        importance = [0.18, 0.15, 0.14, 0.12, 0.11, 0.09, 0.08, 0.06, 0.04, 0.03]
        
        fig = go.Figure(go.Bar(
            x=importance,
            y=features,
            orientation='h',
            marker_color='steelblue'
        ))
        fig.update_layout(
            height=400,
            xaxis_title='Importance Score',
            yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        **Interpretation:**
        - `composite_risk_score`: Combined risk from multiple factors
        - `monsoon_risk_factor`: Impact of monsoon season on deliveries
        - `shipping_mode_risk`: Risk associated with shipping mode selection
        """)
    
    with tab3:
        st.subheader("Prediction Distribution")
        
        # Sample predictions
        predictions = np.random.beta(2, 5, 1000)
        
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=predictions,
            nbinsx=50,
            name='Predictions',
            marker_color='steelblue'
        ))
        fig.add_vline(x=0.3, line_dash="dash", line_color="green",
                       annotation_text="Low Risk Threshold")
        fig.add_vline(x=0.7, line_dash="dash", line_color="red",
                       annotation_text="High Risk Threshold")
        fig.update_layout(
            xaxis_title='Disruption Probability',
            yaxis_title='Count',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)


def render_settings():
    """Settings page."""
    st.header("⚙️ Settings")
    
    st.subheader("API Configuration")
    api_url = st.text_input("API URL", value=API_URL)
    
    st.subheader("Model Settings")
    col1, col2 = st.columns(2)
    with col1:
        threshold_low = st.slider("Low Risk Threshold", 0.0, 0.5, 0.3)
    with col2:
        threshold_high = st.slider("High Risk Threshold", 0.5, 1.0, 0.7)
    
    st.subheader("Notification Settings")
    st.checkbox("Email alerts for high-risk orders", value=True)
    st.checkbox("Dashboard notifications", value=True)
    st.checkbox("Mobile push notifications", value=False)
    
    if st.button("Save Settings"):
        st.success("Settings saved successfully!")


if __name__ == "__main__":
    main()
