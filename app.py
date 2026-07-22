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

# --- ARIMA/SARIMA Diagnostic Plot Function ---
def plot_arima_diagnostics_for_streamlit(model_fit, title="Diagnostic Plots"):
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

# --- Main Modeling Function using ARIMA/SARIMA ---

def generate_dashboard_content(
    selected_region_file: str,
    selected_az: str,
    selected_instance: str,
    selected_os: str,
    model_type: str = "ARIMA",
    clean_data: bool = False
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
    autocorr_test_results_text = "Autocorrelation test results not available."
    cleaning_summary_text = "Advanced data cleaning was not enabled."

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
            return (forecast_plot_fig, diagnostics_plot_fig, "Error: Selected combination not found in data. Please check inputs.", data_head_df, criteria_data_df, autocorr_test_results_text, cleaning_summary_text)

        # Filter historical subset for the specific series
        historical_subset = df[
            (df['availability_zone'] == selected_az) &
            (df['instance_type'] == selected_instance) &
            (df['os'] == selected_os)
        ].copy()
        
        historical_subset = historical_subset.sort_values('timestamp').reset_index(drop=True)

        if historical_subset.empty:
            return (forecast_plot_fig, diagnostics_plot_fig, "Error: No historical data for this specific configuration.", data_head_df, criteria_data_df, autocorr_test_results_text, cleaning_summary_text)

        # Apply log transformation to the price for modeling
        historical_subset['log_price'] = np.log(historical_subset['price'].replace(0, np.nan))
        historical_subset = historical_subset.dropna(subset=['log_price']).reset_index(drop=True)

        # Optional Data Cleaning/Prep Pipeline
        if clean_data:
            logs = []
            original_len = len(historical_subset)

            # 1. Outlier Removal via IQR
            q1 = historical_subset['price'].quantile(0.25)
            q3 = historical_subset['price'].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            filtered_subset = historical_subset[
                (historical_subset['price'] >= lower_bound) & 
                (historical_subset['price'] <= upper_bound)
            ].copy()
            outliers_removed = original_len - len(filtered_subset)
            if outliers_removed > 0:
                historical_subset = filtered_subset.reset_index(drop=True)
                logs.append(f"[OK] Outlier Removal: Excluded {outliers_removed} price outliers outside [{lower_bound:.4f}, {upper_bound:.4f}].")

            # 2. Resampling & Forward-Fill Imputation
            historical_subset = historical_subset.set_index('timestamp')
            # Resample to hourly and forward-fill values
            historical_subset = historical_subset.resample('h').ffill().reset_index()
            logs.append("[OK] Hourly Resampling: Converted series to strict hourly timestamps and imputed intermediate gaps using forward-fill.")

            cleaning_summary_text = "\n".join(logs)
        else:
            cleaning_summary_text = "Advanced data cleaning and preparation was disabled. Using raw filtered historical dataset."

        # Train selected model on the series
        if model_type == "SARIMA":
            try:
                # 24 indicates 24-hour daily seasonality in hourly AWS Spot Price data
                model = ARIMA(historical_subset['log_price'], order=(1, 1, 1), seasonal_order=(1, 1, 1, 24))
                model_fit = model.fit()
            except Exception:
                model = ARIMA(historical_subset['log_price'], order=(1, 0, 0), seasonal_order=(1, 0, 0, 24))
                model_fit = model.fit()
        else:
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
        sns.lineplot(x='timestamp', y='predicted_price', data=future_data, label=f'{model_type} Forecast', color='red', linestyle='--', ax=ax_forecast)
        ax_forecast.fill_between(
            future_data['timestamp'],
            future_data['lower_ci'],
            future_data['upper_ci'],
            color='red',
            alpha=0.2,
            label='95% Confidence Interval'
        )
        ax_forecast.set_title(f'{model_type} Historical vs. Forecasted AWS Spot Prices for {selected_instance} ({selected_os}) in {selected_az}')
        ax_forecast.set_xlabel('Timestamp')
        ax_forecast.set_ylabel('Price')
        ax_forecast.grid(True)
        ax_forecast.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()

        # Generate Diagnostic Plots
        diagnostics_plot_fig = plot_arima_diagnostics_for_streamlit(
            model_fit,
            title=f"{model_type} Diagnostics: {selected_instance} ({selected_os}) - {selected_az}"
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

        # Autocorrelation Test for Serial Correlation in Residuals
        lb_test = acorr_ljungbox(model_fit.resid.dropna(), lags=[10], return_df=True)
        lb_stat = lb_test['lb_stat'].iloc[0]
        lb_pvalue = lb_test['lb_pvalue'].iloc[0]
        autocorr_test_results_text = (
            f"Autocorrelation Test (lag=10):\n"
            f"Statistic: {lb_stat:.4f}\n"
            f"P-value: {lb_pvalue:.4f}\n\n"
            f"Interpretation: {'Residuals display independence (no significant autocorrelation).' if lb_pvalue > 0.05 else 'Residuals exhibit remaining autocorrelation.'}"
        )

    except Exception as e:
        model_summary_text = f"An error occurred: {e}"
        print(model_summary_text)

    return (forecast_plot_fig, diagnostics_plot_fig, model_summary_text, data_head_df, criteria_data_df, autocorr_test_results_text, cleaning_summary_text)

# --- Streamlit Interface Setup ---

st.set_page_config(
    page_title="AWS Spot Price Forecast & Diagnostics",
    page_icon="📈",
    layout="wide"
)

st.title("AWS Spot Price Forecast Dashboard")
st.markdown("Select a region, availability zone, instance type, OS, and model type to generate a time-series price forecast and diagnostic metrics.")

# Get available region files from the data directory
data_dir_path = Path(__file__).parent / 'data'
available_region_files = [f.name for f in get_cleaned_data_filepaths(data_dir_path)]

if not available_region_files:
    st.error("No clean region data files found in the data directory!")
    st.stop()

# Layout inputs in columns
col1, col2, col3, col4, col5 = st.columns(5)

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

with col5:
    selected_model_type = st.selectbox(
        "Select Model Type",
        options=["ARIMA", "SARIMA"],
        index=0
    )

# Additional Pipeline Settings Expander
with st.expander("Data Cleaning & Pipeline Configuration"):
    enable_cleaning = st.checkbox(
        "Enable Advanced Data Cleaning & Prep",
        value=False,
        help="Enables outlier removal via IQR and hourly timestamp resampling/forward-fill imputation."
    )

st.markdown("---")

# Run button
submit_clicked = st.button("Generate Forecast and Diagnostics", type="primary")

# Check if inputs have changed since last submit
inputs_changed = False
current_inputs = (selected_region_file, selected_az, selected_instance, selected_os, selected_model_type, enable_cleaning)
if 'last_inputs' in st.session_state:
    if st.session_state.last_inputs != current_inputs:
        inputs_changed = True

# If inputs changed, clear the stored forecast results to avoid displaying stale data
if inputs_changed:
    for key in ['forecast_plot_fig', 'diagnostics_plot_fig', 'model_summary_text', 'data_head_df', 'criteria_data_df', 'autocorr_test_results_text', 'cleaning_summary_text']:
        if key in st.session_state:
            del st.session_state[key]

# Display outputs
if submit_clicked or 'forecast_plot_fig' in st.session_state:
    # Run the forecast if the button was clicked
    if submit_clicked:
        with st.spinner(f"Training {selected_model_type} model and generating forecast..."):
            forecast_plot_fig, diagnostics_plot_fig, model_summary_text, data_head_df, criteria_data_df, autocorr_test_results_text, cleaning_summary_text = generate_dashboard_content(
                selected_region_file,
                selected_az,
                selected_instance,
                selected_os,
                selected_model_type,
                enable_cleaning
            )
            st.session_state.forecast_plot_fig = forecast_plot_fig
            st.session_state.diagnostics_plot_fig = diagnostics_plot_fig
            st.session_state.model_summary_text = model_summary_text
            st.session_state.data_head_df = data_head_df
            st.session_state.criteria_data_df = criteria_data_df
            st.session_state.autocorr_test_results_text = autocorr_test_results_text
            st.session_state.cleaning_summary_text = cleaning_summary_text
            st.session_state.last_inputs = current_inputs

    # Show results in tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "Forecast Plot", 
        "Diagnostic Plots", 
        "Model Summary", 
        "Training Data Head", 
        "Information Criteria (AIC/BIC)", 
        "Autocorrelation Test",
        "Data Pipeline Logs"
    ])

    with tab1:
        st.subheader(f"Historical vs. {selected_model_type} Forecasted AWS Spot Prices")
        st.pyplot(st.session_state.forecast_plot_fig)

    with tab2:
        st.subheader(f"{selected_model_type} Residual Diagnostic Plots")
        st.pyplot(st.session_state.diagnostics_plot_fig)

    with tab3:
        st.subheader(f"{selected_model_type} Model Summary")
        st.code(st.session_state.model_summary_text)

    with tab4:
        st.subheader("Training Data Head")
        st.dataframe(st.session_state.data_head_df)

    with tab5:
        st.subheader("Model Information Criteria")
        st.dataframe(st.session_state.criteria_data_df)

    with tab6:
        st.subheader("Autocorrelation Test Results")
        st.text(st.session_state.autocorr_test_results_text)

    with tab7:
        st.subheader("Data Cleaning & Pipeline Preprocessing logs")
        st.info(st.session_state.cleaning_summary_text)
else:
    st.info("Click the 'Generate Forecast and Diagnostics' button to start.")