import streamlit as st
import pandas as pd
import plotly.graph_objects as fgo
from plotly.subplots import make_subplots
import os
import sqlite3
from pathlib import Path

import config
from nifty_dhan_fetcher import NiftyDataFetcher

st.set_page_config(
    page_title="NIFTY 50 Multi-Timeframe Data Terminal (Dhan API)",
    page_icon="📈",
    layout="wide"
)

# Custom CSS styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #1E222D;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #2B3040;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">📈 NIFTY 50 Multi-Timeframe OHLCV Data Terminal</div>', unsafe_allow_html=True)
st.caption("Powered by Dhan API v2 • Complete 1-Minute to 20-Minute Timeframe Engine")

sidebar = st.sidebar
sidebar.title("⚙️ Control Center")

days_to_fetch = sidebar.slider("Historical Days to Fetch", min_value=7, max_value=90, value=90, step=7)

if sidebar.button("🔄 Fetch & Regenerate All Timeframes", type="primary", use_container_width=True):
    with st.spinner("Fetching NIFTY 50 data from Dhan API and resampling 1m to 20m..."):
        try:
            fetcher = NiftyDataFetcher()
            df_1m = fetcher.fetch_1min_raw_data(days_back=days_to_fetch)
            fetcher.process_and_save_all_timeframes(df_1m)
            st.success("✨ Successfully updated all 20 timeframes & SQLite DB!")
        except Exception as e:
            st.error(f"Error updating data: {e}")

st.divider()

# Timeframe selector
selected_tf = st.selectbox(
    "⏱️ Select Timeframe to View:",
    options=[f"{i} Minute ({i}m)" for i in range(1, 21)],
    index=4 # Default 5m
)

tf_num = int(selected_tf.split()[0])
csv_file_path = config.OUTPUT_DIR / f"{config.SYMBOL_NAME}_{tf_num}m.csv"

if not csv_file_path.exists():
    st.warning("Data files not found. Please click 'Fetch & Regenerate All Timeframes' in the sidebar.")
else:
    df = pd.read_csv(csv_file_path)
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Candles", f"{len(df):,}")
    with col2:
        st.metric("Latest Close", f"₹{df['close'].iloc[-1]:,.2f}")
    with col3:
        high_val = df['high'].max()
        st.metric("Period High", f"₹{high_val:,.2f}")
    with col4:
        low_val = df['low'].min()
        st.metric("Period Low", f"₹{low_val:,.2f}")
    with col5:
        total_vol = df['volume'].sum()
        st.metric("Total Volume", f"{total_vol:,.0f}")

    # Plotly Candlestick Chart
    st.subheader(f"📊 NIFTY 50 - {tf_num} Minute Interactive Chart")
    
    # Range slider for candles
    max_candles = len(df)
    show_candles = st.slider("Select number of recent candles to display on chart:", min_value=50, max_value=min(2000, max_candles), value=min(300, max_candles))
    
    chart_df = df.tail(show_candles)
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.75, 0.25],
        subplot_titles=(f"Price ({tf_num}m OHLC)", "Volume")
    )
    
    fig.add_trace(
        fgo.Candlestick(
            x=chart_df['datetime'],
            open=chart_df['open'],
            high=chart_df['high'],
            low=chart_df['low'],
            close=chart_df['close'],
            name="NIFTY 50",
            increasing_line_color='#26a69a',
            decreasing_line_color='#ef5350'
        ),
        row=1, col=1
    )
    
    colors = ['#26a69a' if c >= o else '#ef5350' for c, o in zip(chart_df['close'], chart_df['open'])]
    fig.add_trace(
        fgo.Bar(
            x=chart_df['datetime'],
            y=chart_df['volume'],
            name="Volume",
            marker_color=colors
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=650,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)

    # Data Table & Download
    st.subheader("📋 Raw Data View")
    st.dataframe(df, use_container_width=True)
    
    st.download_button(
        label=f"📥 Download {config.SYMBOL_NAME}_{tf_num}m.csv",
        data=csv_file_path.read_text(),
        file_name=f"{config.SYMBOL_NAME}_{tf_num}m.csv",
        mime="text/csv",
        type="secondary"
    )
