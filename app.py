import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from patsy import dmatrices
from pathlib import Path
import os

# --- Helper Functions (Copied from earlier cells for self-containment) ---

COLUMNS = ["timestamp", "instance_type", "os", "availability_zone", "price"]

def get_cleaned_data_filepaths(data_dir: Path):
    return sorted(data_dir.glob("clean_*.csv"))

# --- Modified Diagnostic Plot Function ---
def plot_diagnostics_for_streamlit(model, title="Diagnostic Plots"):
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=16)

    # Top Left: Residuals vs Fitted
    sns.residplot(x=model.fittedvalues, y=model.resid, lowess=True,
                  scatter_kws={'alpha': 0.1, 's': 5},
                  line_kws={'color': 'red', 'lw': 2}, ax=ax[0, 0])
    ax[0, 0].set_title('Residuals vs Fitted')
    ax[0, 0].set_xlabel('Fitted values')
    ax[0, 0].set_ylabel('Residuals')

    # Top Right: Q-Q Plot
    sm.qqplot(model.resid, line='45', fit=True, alpha=0.1, markersize=2, ax=ax[0, 1])
    ax[0, 1].set_title('Normal Q-Q')

    # Bottom Left: Scale-Location
    model_norm_residuals = model.get_influence().resid_studentized_internal
    model_norm_residuals_abs_sqrt = np.sqrt(np.abs(model_norm_residuals))
    sns.regplot(x=model.fittedvalues, y=model_norm_residuals_abs_sqrt,
                scatter_kws={'alpha': 0.1, 's': 5}, lowess=True,
                line_kws={'color': 'red', 'lw': 2}, ax=ax[1, 0])
    ax[1, 0].set_title('Scale-Location')
    ax[1, 0].set_xlabel('Fitted values')
    ax[1, 0].set_ylabel('Sqrt(|Standardized Residuals|)')

    # Bottom Right: Residuals vs Leverage
    leverage = model.get_influence().hat_matrix_diag
    sns.regplot(x=leverage, y=model_norm_residuals,
                scatter_kws={'alpha': 0.1, 's': 5}, lowess=True,
                line_kws={'color': 'red', 'lw': 2}, ax=ax[1, 1])
    ax[1, 1].set_title('Residuals vs Leverage')
    ax[1, 1].set_xlabel('Leverage')
    ax[1, 1].set_ylabel('Standardized Residuals')

    plt.tight_layout()
    return fig

# --- Main Modeling Function ---

# Pre-define a common formula for the model
MODEL_FORMULA = 'log_price ~ is_observed + is_price_outlier + availability_zone + instance_type + os'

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
    vif_data_df = pd.DataFrame([["VIF data not available."]], columns=["Info"])
    bp_test_results_text = "Breusch-Pagan test results not available."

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
        # Apply log transformation to the price for modeling
        # Replace 0 prices with NaN before log transformation, then drop rows with NaN log_price
        df['log_price'] = np.log(df['price'].replace(0, np.nan))
        df = df.dropna(subset=['log_price']).copy() # Filter rows with NaN log_price

        # Ensure selected categories exist in the dataframe
        if selected_az not in df['availability_zone'].cat.categories or \
           selected_instance not in df['instance_type'].cat.categories or \
           selected_os not in df['os'].cat.categories:
            return (forecast_plot_fig, diagnostics_plot_fig, "Error: Selected combination not found in data. Please check inputs.", data_head_df, vif_data_df, bp_test_results_text)

        # Filter historical subset
        historical_subset = df[
            (df['availability_zone'] == selected_az) &
            (df['instance_type'] == selected_instance) &
            (df['os'] == selected_os)
        ].copy()
        historical_subset['timestamp'] = pd.to_datetime(historical_subset['timestamp'])

        if historical_subset.empty:
            return (forecast_plot_fig, diagnostics_plot_fig, "Error: No historical data for this specific configuration.", data_head_df, vif_data_df, bp_test_results_text)

        # Train the model
        model_for_forecast = smf.ols(formula=MODEL_FORMULA, data=df).fit()
        model_summary_text = str(model_for_forecast.summary())

        # Generate future data and predictions
        last_historical_time = historical_subset['timestamp'].max()
        future_start_time = last_historical_time + pd.Timedelta(hours=1)
        future_end_time = future_start_time + pd.Timedelta(hours=23)
        future_timestamps = pd.date_range(start=future_start_time, end=future_end_time, freq='h')

        future_data = pd.DataFrame({
            'timestamp': future_timestamps,
            'is_observed': True,
            'is_price_outlier': False,
            'availability_zone': selected_az,
            'instance_type': selected_instance,
            'os': selected_os
        })

        for col in ['availability_zone', 'instance_type', 'os']:
            future_data[col] = pd.Categorical(future_data[col], categories=df[col].cat.categories)

        future_log_predictions = model_for_forecast.predict(future_data)
        future_data['predicted_price'] = np.exp(future_log_predictions).values

        # Plot Forecast
        forecast_plot_fig, ax_forecast = plt.subplots(figsize=(15, 7))
        # Ensure 'price' column exists in historical_subset for plotting
        if 'price' not in historical_subset.columns:
            historical_subset['price'] = np.exp(historical_subset['log_price'])
        sns.lineplot(x='timestamp', y='price', data=historical_subset, label='Historical Price', color='blue', ax=ax_forecast)
        sns.lineplot(x='timestamp', y='predicted_price', data=future_data, label='Forecasted Price', color='red', linestyle='--', ax=ax_forecast)
        ax_forecast.set_title(f'Historical vs. Forecasted AWS Spot Prices for {selected_instance} ({selected_os}) in {selected_az}')
        ax_forecast.set_xlabel('Timestamp')
        ax_forecast.set_ylabel('Price')
        ax_forecast.grid(True)
        ax_forecast.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()

        # Generate Diagnostic Plots
        diagnostics_plot_fig = plot_diagnostics_for_streamlit(model_for_forecast, title=f"{selected_region_file.replace('clean_', '').replace('.csv', '')} Diagnostics")

        # Other diagnostic data
        data_head_df = df.head()
        y_ols, X_ols = dmatrices(MODEL_FORMULA, data=df, return_type='dataframe')
        vif_data_df = pd.DataFrame()
        vif_data_df["Variable"] = X_ols.columns
        # Skip Intercept for VIF calculation as it can be arbitrarily high and not indicative of multicollinearity between predictors
        vif_data_df["VIF"] = [variance_inflation_factor(X_ols.values, i) for i in range(X_ols.shape[1])]
        bp_test = het_breuschpagan(model_for_forecast.resid, model_for_forecast.model.exog)
        bp_test_results_text = f"Lagrange Multiplier Statistic: {bp_test[0]:.4f}\nP-value: {bp_test[1]:.4f}"

    except Exception as e:
        model_summary_text = f"An error occurred: {e}"
        print(model_summary_text) # For debugging in console

    return (forecast_plot_fig, diagnostics_plot_fig, model_summary_text, data_head_df, vif_data_df, bp_test_results_text)

# --- Streamlit Interface Setup ---

st.set_page_config(
    page_title="AWS Spot Price Forecast & Diagnostics",
    page_icon="📈",
    layout="wide"
)

st.title("AWS Spot Price Forecast Dashboard")
st.markdown("Select a region, availability zone, instance type, and OS to generate a price forecast and diagnostic plots.")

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
submit_clicked = st.button("Generate Forecast and Diagnostics", type="primary")

# Check if inputs have changed since last submit
inputs_changed = False
current_inputs = (selected_region_file, selected_az, selected_instance, selected_os)
if 'last_inputs' in st.session_state:
    if st.session_state.last_inputs != current_inputs:
        inputs_changed = True

# If inputs changed, clear the stored forecast results to avoid displaying stale data
if inputs_changed:
    for key in ['forecast_plot_fig', 'diagnostics_plot_fig', 'model_summary_text', 'data_head_df', 'vif_data_df', 'bp_test_results_text']:
        if key in st.session_state:
            del st.session_state[key]

# Display outputs
if submit_clicked or 'forecast_plot_fig' in st.session_state:
    # Run the forecast if the button was clicked
    if submit_clicked:
        with st.spinner("Training model and generating dashboard..."):
            forecast_plot_fig, diagnostics_plot_fig, model_summary_text, data_head_df, vif_data_df, bp_test_results_text = generate_dashboard_content(
                selected_region_file,
                selected_az,
                selected_instance,
                selected_os
            )
            st.session_state.forecast_plot_fig = forecast_plot_fig
            st.session_state.diagnostics_plot_fig = diagnostics_plot_fig
            st.session_state.model_summary_text = model_summary_text
            st.session_state.data_head_df = data_head_df
            st.session_state.vif_data_df = vif_data_df
            st.session_state.bp_test_results_text = bp_test_results_text
            st.session_state.last_inputs = current_inputs

    # Show results in tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Forecast Plot", 
        "Diagnostic Plots", 
        "Model Summary", 
        "Training Data Head", 
        "VIF Data", 
        "Breusch-Pagan Test"
    ])

    with tab1:
        st.subheader("Historical vs. Forecasted AWS Spot Prices")
        st.pyplot(st.session_state.forecast_plot_fig)

    with tab2:
        st.subheader("Model Diagnostic Plots")
        st.pyplot(st.session_state.diagnostics_plot_fig)

    with tab3:
        st.subheader("Model OLS Regression Summary")
        st.code(st.session_state.model_summary_text)

    with tab4:
        st.subheader("Training Data Head")
        st.dataframe(st.session_state.data_head_df)

    with tab5:
        st.subheader("Variance Inflation Factors (VIF)")
        st.dataframe(st.session_state.vif_data_df)

    with tab6:
        st.subheader("Breusch-Pagan Test Results")
        st.text(st.session_state.bp_test_results_text)
else:
    st.info("Click the 'Generate Forecast and Diagnostics' button to start.")