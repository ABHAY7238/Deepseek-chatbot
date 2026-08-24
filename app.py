import streamlit as st
import pandas as pd
import yfinance as yf
from prophet import Prophet
from prophet.plot import plot_plotly
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import numpy as np
import plotly.graph_objs as go

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Stock Prediction App",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Price Prediction App")

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.header("Configuration")

# STOCK DROPDOWN
stock_options = {
    "Apple": "AAPL",
    "Google": "GOOG",
    "Microsoft": "MSFT",
    "Tesla": "TSLA",
    "Amazon": "AMZN",
    "Netflix": "NFLX",
    "Meta": "META",
    "Nvidia": "NVDA"
}

selected_stock_name = st.sidebar.selectbox(
    "Select Stock",
    list(stock_options.keys())
)

stock_symbol = stock_options[selected_stock_name]

# MODEL DROPDOWN
model_name = st.sidebar.selectbox(
    "Select Model",
    [
        "Prophet",
        "Linear Regression",
        "Random Forest"
    ]
)

# YEARS SLIDER
years = st.sidebar.slider(
    "Years of Prediction",
    1,
    5
)

period = years * 365

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data(ticker):

    data = yf.download(
        ticker,
        start="2015-01-01",
        progress=False
    )

    data.reset_index(inplace=True)

    # Fix multi-index issue
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    return data

with st.spinner("Loading Stock Data..."):
    data = load_data(stock_symbol)

# =====================================================
# RAW DATA
# =====================================================

st.subheader(f"Raw Data - {selected_stock_name}")

st.write(data.tail())

# =====================================================
# RAW DATA PLOT
# =====================================================

st.subheader("Stock Price Chart")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=data['Date'],
        y=data['Open'],
        name='Open Price'
    )
)

fig.add_trace(
    go.Scatter(
        x=data['Date'],
        y=data['Close'],
        name='Close Price'
    )
)

fig.layout.update(
    title_text='Stock Market Data',
    xaxis_rangeslider_visible=True
)

st.plotly_chart(fig, use_container_width=True)

# =====================================================
# PROPHET MODEL
# =====================================================

if model_name == "Prophet":

    st.subheader("Using Prophet Model")

    df_train = pd.DataFrame()

    df_train['ds'] = pd.to_datetime(data['Date'])
    df_train['y'] = data['Close'].astype(float)

    df_train.dropna(inplace=True)

    model = Prophet()

    with st.spinner("Training Prophet Model..."):
        model.fit(df_train)

    future = model.make_future_dataframe(
        periods=period
    )

    forecast = model.predict(future)

    st.subheader("Forecast Data")

    st.write(
        forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail()
    )

    st.subheader("Forecast Plot")

    fig1 = plot_plotly(model, forecast)

    st.plotly_chart(fig1, use_container_width=True)

# =====================================================
# LINEAR REGRESSION MODEL
# =====================================================

elif model_name == "Linear Regression":

    st.subheader("Using Linear Regression")

    df = data[['Close']].copy()

    df['Prediction'] = df[['Close']].shift(-period)

    X = np.array(df.drop(['Prediction'], axis=1))[:-period]
    y = np.array(df['Prediction'])[:-period]

    model = LinearRegression()

    with st.spinner("Training Linear Regression..."):
        model.fit(X, y)

    x_future = df.drop(['Prediction'], axis=1)[:-period]
    x_future = x_future.tail(period)

    prediction = model.predict(x_future)

    st.subheader("Predicted Prices")

    st.write(prediction)

    # Plot
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            y=prediction,
            name="Predicted Price"
        )
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# RANDOM FOREST MODEL
# =====================================================

elif model_name == "Random Forest":

    st.subheader("Using Random Forest")

    df = data[['Close']].copy()

    df['Prediction'] = df[['Close']].shift(-period)

    X = np.array(df.drop(['Prediction'], axis=1))[:-period]
    y = np.array(df['Prediction'])[:-period]

    model = RandomForestRegressor(
        n_estimators=100
    )

    with st.spinner("Training Random Forest..."):
        model.fit(X, y)

    x_future = df.drop(['Prediction'], axis=1)[:-period]
    x_future = x_future.tail(period)

    prediction = model.predict(x_future)

    st.subheader("Predicted Prices")

    st.write(prediction)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            y=prediction,
            name="Predicted Price"
        )
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")
st.write("Built with Streamlit, Prophet, Scikit-Learn and Yahoo Finance")


    
  
