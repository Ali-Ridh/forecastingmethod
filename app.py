import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from pathlib import Path
import os

# --- Helper Functions ---

COLUMNS = ["timestamp", "instance_type", "os", "availability_zone", "price"]

def get_cleaned_data_filepaths(data_dir: Path):
    return sorted(data_dir.glob("clean_*.csv"))

# --- ARIMA Diagnostic Plot Function ---
def plot_arima_diagnostics_for_streamlit(model_fit, title="ARIMA Diagnostic Plots"):
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=16)

    residuals = model_fit.resid

    # Top Left: Residuals over Time
    ax[0, 0].plot(residuals, color='blue', alpha=0.7)
    ax[0, 0].axhline(0, color='red', linestyle='--')
    ax[0, 0].set_title('Standardized Residuals Over Time')
    ax[0, 0].set_xlabel('Observation Index')
    ax[0, 0].set_ylabel('Residuals')

    # Top Right: Normal Q-Q Plot
    sm.qqplot(residuals, line='45', fit=True, alpha=0.3, markersize=3, ax=ax[0, 1])
    ax[0, 1].set_title('Normal Q-Q Plot')

    # Bottom Left: Histogram + KDE of Residuals
    sns.histplot(residuals, kde=True, ax=ax[1, 0], color='purple', stat="density")
    ax[1, 0].set_title('Residual Density vs Normal')
    ax[1, 0].set_xlabel('Residuals')

    # Bottom Right: Autocorrelation (ACF) of Residuals
    plot_acf(residuals.dropna(), ax=ax[1, 1], lags=min(20, max(1, len(residuals) - 1)))
    ax[1, 1].set_title('Residual Autocorrelation (ACF)')

    plt.tight_layout()
    return fig

# --- Main Modeling Function using ARIMA ---

def generate_dashboard_content(
    selected_region_file: str,
    selected_az: str,
    selected_instance: str,
    selected_os: str
):
    # Initialize default outputs
    forecast_plot_fig = plt.figure(figsize=(10, 2))
    ax = forecast_plot_fig.add_subplot(111)
    ax.text(0.5, 0.5, "Please select inputs and submit.", horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
    ax.set_title("Forecast Plot")
    ax.axis('off')

    diagnostics_plot_fig = plt.figure(figsize=(10, 2))
    ax = diagnostics_plot_fig.add_subplot(111)
    ax.text(0.5, 0.5, "Diagnostic plots will appear here.", horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
    ax.set_title("Diagnostics")
    ax.axis('off')

    model_summary_text = "Model not trained or summary unavailable."
    data_head_df = pd.DataFrame([["No training data available."]], columns=["Info"])
    criteria_data_df = pd.DataFrame([["Model Criteria data not available."]], columns=["Info"])
    ljung_box_results_text = "Ljung-Box test results not available."

    try:
        # Load the specified cleaned data
        df_path = Path(__file__).parent / 'data' / selected_region_file
        df = pd.read_csv(
            df_path,
            dtype={
                "instance_type": "category",
                "os": "category",
                "availability_zone": "category",
                "region": "category"
            }
        )
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Ensure selected categories exist in the dataframe
        if selected_az not in df['availability_zone'].cat.categories or \
           selected_instance not in df['instance_type'].cat.categories or \
           selected_os not in df['os'].cat.categories:
            return (forecast_plot_fig, diagnostics_plot_fig, "Error: Selected combination not found in data. Please check inputs.", data_head_df, criteria_data_df, ljung_box_results_text)

        # Filter historical subset for the specific series
        historical_subset = df[
            (df['availability_zone'] == selected_az) &
            (df['instance_type'] == selected_instance) &
            (df['os'] == selected_os)
        ].copy()
        
        historical_subset = historical_subset.sort_values('timestamp').reset_index(drop=True)

        if historical_subset.empty:
            return (forecast_plot_fig, diagnostics_plot_fig, "Error: No historical data for this specific configuration.", data_head_df, criteria_data_df, ljung_box_results_text)

        # Apply log transformation to the price for modeling
        historical_subset['log_price'] = np.log(historical_subset['price'].replace(0, np.nan))
        historical_subset = historical_subset.dropna(subset=['log_price']).reset_index(drop=True)

        # Train ARIMA model on the series
        # We try ARIMA(1, 1, 1), fallback to ARIMA(1, 0, 0) if fitting fails
        try:
            model = ARIMA(historical_subset['log_price'], order=(1, 1, 1))
            model_fit = model.fit()
        except Exception:
            model = ARIMA(historical_subset['log_price'], order=(1, 0, 0))
            model_fit = model.fit()

        model_summary_text = str(model_fit.summary())

        # Generate 24-step out-of-sample forecast
        forecast_steps = 24
        last_historical_time = historical_subset['timestamp'].max()
        future_timestamps = pd.date_range(
            start=last_historical_time + pd.Timedelta(hours=1),
            periods=forecast_steps,
            freq='h'
        )

        forecast_res = model_fit.get_forecast(steps=forecast_steps)
        pred_mean_log = forecast_res.predicted_mean
        conf_int_log = forecast_res.conf_int(alpha=0.05)

        future_data = pd.DataFrame({
            'timestamp': future_timestamps,
            'predicted_price': np.exp(pred_mean_log).values,
            'lower_ci': np.exp(conf_int_log.iloc[:, 0]).values,
            'upper_ci': np.exp(conf_int_log.iloc[:, 1]).values
        })

        # Plot Forecast with Confidence Intervals
        forecast_plot_fig, ax_forecast = plt.subplots(figsize=(15, 7))
        sns.lineplot(x='timestamp', y='price', data=historical_subset, label='Historical Price', color='blue', ax=ax_forecast)
        sns.lineplot(x='timestamp', y='predicted_price', data=future_data, label='ARIMA Forecast', color='red', linestyle='--', ax=ax_forecast)
        ax_forecast.fill_between(
            future_data['timestamp'],
            future_data['lower_ci'],
            future_data['upper_ci'],
            color='red',
            alpha=0.2,
            label='95% Confidence Interval'
        )
        ax_forecast.set_title(f'ARIMA Historical vs. Forecasted AWS Spot Prices for {selected_instance} ({selected_os}) in {selected_az}')
        ax_forecast.set_xlabel('Timestamp')
        ax_forecast.set_ylabel('Price')
        ax_forecast.grid(True)
        ax_forecast.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()

        # Generate Diagnostic Plots
        diagnostics_plot_fig = plot_arima_diagnostics_for_streamlit(
            model_fit,
            title=f"ARIMA Diagnostics: {selected_instance} ({selected_os}) - {selected_az}"
        )

        # Training Data Head
        data_head_df = historical_subset[['timestamp', 'availability_zone', 'instance_type', 'os', 'price', 'log_price']].head(10)

        # Model Selection & Information Criteria
        criteria_data_df = pd.DataFrame({
            "Metric": ["AIC (Akaike Information Criterion)", "BIC (Bayesian Information Criterion)", "HQIC (Hannan-Quinn Info Criterion)", "Log-Likelihood", "No. Observations"],
            "Value": [
                f"{model_fit.aic:.4f}",
                f"{model_fit.bic:.4f}",
                f"{model_fit.hqic:.4f}",
                f"{model_fit.llf:.4f}",
                f"{model_fit.nobs}"
            ]
        })

        # Ljung-Box Test for Serial Correlation in Residuals
        lb_test = acorr_ljungbox(model_fit.resid.dropna(), lags=[10], return_df=True)
        lb_stat = lb_test['lb_stat'].iloc[0]
        lb_pvalue = lb_test['lb_pvalue'].iloc[0]
        ljung_box_results_text = (
            f"Ljung-Box Test (lag=10):\n"
            f"Statistic: {lb_stat:.4f}\n"
            f"P-value: {lb_pvalue:.4f}\n\n"
            f"Interpretation: {'Residuals display independence (no significant autocorrelation).' if lb_pvalue > 0.05 else 'Residuals exhibit remaining autocorrelation.'}"
        )

    except Exception as e:
        model_summary_text = f"An error occurred: {e}"
        print(model_summary_text)

    return (forecast_plot_fig, diagnostics_plot_fig, model_summary_text, data_head_df, criteria_data_df, ljung_box_results_text)

# --- Streamlit Interface Setup ---

st.set_page_config(
    page_title="AWS Spot Price ARIMA Forecast & Diagnostics",
    page_icon="📈",
    layout="wide"
)

st.title("AWS Spot Price ARIMA Forecast Dashboard")
st.markdown("Select a region, availability zone, instance type, and OS to generate an ARIMA time-series price forecast and diagnostic metrics.")

# Get available region files from the data directory
data_dir_path = Path(__file__).parent / 'data'
available_region_files = [f.name for f in get_cleaned_data_filepaths(data_dir_path)]

if not available_region_files:
    st.error("No clean region data files found in the data directory!")
    st.stop()

# Layout inputs in columns
col1, col2, col3, col4 = st.columns(4)

with col1:
    selected_region_file = st.selectbox(
        "Select Region File",
        options=available_region_files,
        index=0
    )

# Load the selected dataframe to get categories dynamically
@st.cache_data
def load_categories(selected_region):
    df_path = data_dir_path / selected_region
    temp_df = pd.read_csv(
        df_path,
        dtype={
            "instance_type": "category",
            "os": "category",
            "availability_zone": "category",
            "region": "category"
        }
    )
    new_azs = temp_df['availability_zone'].cat.categories.tolist()
    new_instances = temp_df['instance_type'].cat.categories.tolist()
    new_oss = temp_df['os'].cat.categories.tolist()
    return new_azs, new_instances, new_oss

try:
    available_azs, available_instances, available_oss = load_categories(selected_region_file)
except Exception as e:
    st.error(f"Error loading categories: {e}")
    st.stop()

with col2:
    selected_az = st.selectbox(
        "Select Availability Zone",
        options=available_azs,
        index=0 if available_azs else None
    )

with col3:
    selected_instance = st.selectbox(
        "Select Instance Type",
        options=available_instances,
        index=0 if available_instances else None
    )

with col4:
    selected_os = st.selectbox(
        "Select OS",
        options=available_oss,
        index=0 if available_oss else None
    )

st.markdown("---")

# Run button
submit_clicked = st.button("Generate ARIMA Forecast and Diagnostics", type="primary")

# Check if inputs have changed since last submit
inputs_changed = False
current_inputs = (selected_region_file, selected_az, selected_instance, selected_os)
if 'last_inputs' in st.session_state:
    if st.session_state.last_inputs != current_inputs:
        inputs_changed = True

# If inputs changed, clear the stored forecast results to avoid displaying stale data
if inputs_changed:
    for key in ['forecast_plot_fig', 'diagnostics_plot_fig', 'model_summary_text', 'data_head_df', 'criteria_data_df', 'ljung_box_results_text']:
        if key in st.session_state:
            del st.session_state[key]

# Display outputs
if submit_clicked or 'forecast_plot_fig' in st.session_state:
    # Run the forecast if the button was clicked
    if submit_clicked:
        with st.spinner("Training ARIMA model and generating forecast..."):
            forecast_plot_fig, diagnostics_plot_fig, model_summary_text, data_head_df, criteria_data_df, ljung_box_results_text = generate_dashboard_content(
                selected_region_file,
                selected_az,
                selected_instance,
                selected_os
            )
            st.session_state.forecast_plot_fig = forecast_plot_fig
            st.session_state.diagnostics_plot_fig = diagnostics_plot_fig
            st.session_state.model_summary_text = model_summary_text
            st.session_state.data_head_df = data_head_df
            st.session_state.criteria_data_df = criteria_data_df
            st.session_state.ljung_box_results_text = ljung_box_results_text
            st.session_state.last_inputs = current_inputs

    # Show results in tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Forecast Plot", 
        "Diagnostic Plots", 
        "Model Summary", 
        "Training Data Head", 
        "Information Criteria (AIC/BIC)", 
        "Ljung-Box Test"
    ])

    with tab1:
        st.subheader("Historical vs. ARIMA Forecasted AWS Spot Prices")
        st.pyplot(st.session_state.forecast_plot_fig)

    with tab2:
        st.subheader("ARIMA Residual Diagnostic Plots")
        st.pyplot(st.session_state.diagnostics_plot_fig)

    with tab3:
        st.subheader("ARIMA Model Summary")
        st.code(st.session_state.model_summary_text)

    with tab4:
        st.subheader("Training Data Head")
        st.dataframe(st.session_state.data_head_df)

    with tab5:
        st.subheader("Model Information Criteria")
        st.dataframe(st.session_state.criteria_data_df)

    with tab6:
        st.subheader("Ljung-Box Autocorrelation Test Results")
        st.text(st.session_state.ljung_box_results_text)
else:
    st.info("Click the 'Generate ARIMA Forecast and Diagnostics' button to start.")