from cumulative_demand.data_processing import load_shipment_data
from cumulative_demand.demand_calculation import calculate_cumulative_demand
from cumulative_demand.demand_statistics import annually_average_cumulative_demand
from cumulative_demand.deviation_analysis import compute_deviation_from_mean
from cumulative_demand.plots import plot_cumulative_demand_per_year, plot_cumulative_demand_statistics, plot_deviation_from_mean
from cumulative_demand.pipeline import full_cumulative_demand_pipeline

from Models.sarimax_model import train_predict_sarimax, plot_predictions
from Models.data_processing import plot_train_test_split, smape_kun
from Models.arima_model import train_arima
from Models.xgboost_model import train_xgb_regressor

from exogenous_variables.wheat import process_and_merge_wheat_data
from exogenous_variables.soybeans import process_and_merge_soybeans_data
from exogenous_variables.corn import process_and_merge_corn_data
from exogenous_variables.gas import process_and_merge_gas_data
from exogenous_variables.exogenous_pipeline import add_exogenous_variables

from Price.data_loader import load_data
from Price.data_processing import process_commodity_data, preprocess_quantity_data
from Price.currency_conversion import convert_currency
from Price.price_calculation import calculate_adjusted_weighted_price
from Price.deviation_analysis import add_deviation_to_price
from Price.pipeline import full_pipeline_for_weighted_prices

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from scipy.optimize import minimize


# Utility function to calculate SMAPE
def calculate_smape(y_true, y_pred):
    return np.mean((np.abs(y_pred - y_true) * 200 / (np.abs(y_pred) + np.abs(y_true))))

# Create lag features for XGBoost
def create_lag_features(data, lags):
    lagged_data = pd.DataFrame()
    for lag in range(1, lags + 1):
        lagged_data[f'lag_{lag}'] = data.shift(lag)
    return lagged_data

# Utility function for plotting
def update_plot(ax, train_data, test_data, y_train, y_test, dates, predictions, title):
    """
    Updates the plot with the given data.
    
    :param ax: Matplotlib axis object to plot on.
    :param train_data: DataFrame containing training data.
    :param test_data: DataFrame containing test data.
    :param y_train: Series or array of training target values.
    :param y_test: Series or array of test target values.
    :param dates: List of dates corresponding to predictions.
    :param predictions: List of predictions to plot.
    :param title: Title for the plot.
    """
    ax.clear()  # Clear previous data from axis
    ax.plot(train_data['period_start'], y_train, color='blue', label='Training Data', markersize=1)
    ax.plot(test_data['period_start'], y_test, color='red', label='Actual Price', markersize=1)
    ax.plot(dates, predictions, color='green', marker='o', linestyle='dashed', label='Predicted Price', markersize=1)
    ax.set_title(title)
    ax.set_xlabel('Dates')
    ax.set_ylabel('Prices')
    ax.legend()

# Function to run the XGBoost model
def forecast_prices(data, lags=2, use_gas=True, use_wheat=True, use_corn=True, use_soybeans=True, use_demand=True, cutoff_date='2020-01-01'):
    lagged_data = create_lag_features(data['MAP_price'], lags)
    lagged_data['MAP_price'] = data['MAP_price']
    lagged_data['period_start'] = data['period_start']

    if use_wheat:
        lagged_data['wheat_value'] = data['wheat_value']
    if use_corn:
        lagged_data['corn_value'] = data['corn_value']
    if use_soybeans:
        lagged_data['soybeans_value'] = data['soybeans_value']
    if use_gas:
        lagged_data['gas_price'] = data['gas_price']
    if use_demand:
        lagged_data['deviation_from_mean'] = data['deviation_from_mean']

    lagged_data.dropna(inplace=True)
    cutoff_date = pd.to_datetime(cutoff_date)

    train_data = lagged_data[lagged_data['period_start'] < cutoff_date]
    test_data = lagged_data[lagged_data['period_start'] >= cutoff_date]

    X_train = train_data.drop(['MAP_price', 'period_start'], axis=1)
    y_train = train_data['MAP_price']
    X_test = test_data.drop(['MAP_price', 'period_start'], axis=1)
    y_test = test_data['MAP_price']

    model = XGBRegressor(objective='reg:squarederror', n_estimators=200)
    model.fit(X_train, y_train)

    history_X = X_train.copy()
    history_y = y_train.copy()
    xgb_predictions = []

    # Initialize progress bar and percentage display
    progress_bar = st.progress(0)
    progress_text = st.empty()
    progress_step = 100 / len(X_test)  # Step size for each iteration

    # Initialize plot container
    plot_placeholder = st.empty()
    fig, ax = plt.subplots(figsize=(12, 7))

    # Store dates and predictions for updating the plot dynamically
    dates = []
    predictions = []

    for t in range(len(X_test)):
        x_input = X_test.iloc[t].values.reshape(1, -1)
        yhat = model.predict(x_input)
        xgb_predictions.append(yhat[0])

        new_row = X_test.iloc[t].tolist()
        new_row.append(y_test.iloc[t])
        new_history_X = pd.DataFrame([new_row[:-1]], columns=history_X.columns)
        new_history_y = pd.Series([new_row[-1]])

        history_X = pd.concat([history_X, new_history_X], ignore_index=True)
        history_y = pd.concat([history_y, new_history_y], ignore_index=True)

        model.fit(history_X, history_y)

        # Update data for the plot
        dates.append(test_data['period_start'].iloc[t])
        predictions.append(yhat[0])

        # Update the plot dynamically
        update_plot(ax, train_data, test_data, y_train, y_test, dates, predictions, 'XGBoost MAP Price Prediction')
        plot_placeholder.pyplot(fig)  # Update the plot in the placeholder

        # Update progress bar and percentage
        progress = int((t + 1) * progress_step)
        progress_bar.progress(progress)
        progress_text.write(f"Progress: {progress}%")

    mse = mean_squared_error(y_test, xgb_predictions)
    smape_value = calculate_smape(y_test, xgb_predictions)

    return mse, smape_value, xgb_predictions, y_test, test_data['period_start']

# Function to run the SARIMAX model
def train_predict_sarimax_local(merged_df, price_col, date_col, cutoff_date_str, exog_variable, order=(1, 0, 0)):
    cutoff_date = pd.to_datetime(cutoff_date_str)
    train_data = merged_df[merged_df[date_col] < cutoff_date]
    test_data = merged_df[merged_df[date_col] >= cutoff_date]

    train_price = train_data[price_col].values
    train_exog = train_data[exog_variable].values
    test_price = test_data[price_col].values
    test_exog = test_data[exog_variable].values

    history_price = [x for x in train_price]
    history_exog = [x for x in train_exog]

    predictions = []

    # Initialize progress bar and percentage display
    progress_bar = st.progress(0)
    progress_text = st.empty()
    progress_step = 100 / len(test_price)  # Step size for each iteration

    # Initialize plot container
    plot_placeholder = st.empty()
    fig, ax = plt.subplots(figsize=(12, 7))

    # Store dates and predictions for updating the plot dynamically
    dates = []
    pred_values = []

    for t in range(len(test_price)):
        model = SARIMAX(history_price, exog=history_exog, order=order)
        model_fit = model.fit(disp=False)
        output = model_fit.forecast(steps=1, exog=[test_exog[t]])
        yhat = output[0]
        predictions.append(yhat)
        history_price.append(test_price[t])
        history_exog.append(test_exog[t])

        # Update data for the plot
        dates.append(test_data[date_col].iloc[t])
        pred_values.append(yhat)

        # Update the plot dynamically
        update_plot(ax, train_data, test_data, train_price, test_price, dates, pred_values, 'SARIMAX MAP Price Prediction')
        plot_placeholder.pyplot(fig)  # Update the plot in the placeholder

        # Update progress bar and percentage
        progress = int((t + 1) * progress_step)
        progress_bar.progress(progress)
        progress_text.write(f"Progress: {progress}%")

    mse = mean_squared_error(test_price, predictions)
    smape_value = calculate_smape(test_price, predictions)

    return predictions, test_data, mse, smape_value

# Function to run the Ensemble model dynamically
def ensemble_forecast_dynamic(xgb_predictions, sarimax_predictions, actual_values, dates, plot_placeholder):
    """
    Combine XGBoost and SARIMAX predictions using ensemble learning dynamically.
    
    :param xgb_predictions: List of predictions from the XGBoost model.
    :param sarimax_predictions: List of predictions from the SARIMAX model.
    :param actual_values: Actual observed values to calculate the RMSE.
    :param dates: List of dates corresponding to predictions.
    :param plot_placeholder: Streamlit placeholder to update the plot dynamically.
    :return: Tuple containing the optimal weights (alpha, beta) and the combined predictions.
    """
    # Convert predictions to numpy arrays
    xgb_predictions = np.array(xgb_predictions)
    sarimax_predictions = np.array(sarimax_predictions)
    actual_values = np.array(actual_values)
    
    # Objective function to minimize RMSE
    def objective(weights):
        alpha, beta = weights
        ensemble_predictions = alpha * xgb_predictions + beta * sarimax_predictions
        return np.sqrt(mean_squared_error(actual_values, ensemble_predictions))
    
    # Constraints for the weights
    constraints = [
        {'type': 'eq', 'fun': lambda weights: weights[0] + weights[1] - 1}  # alpha + beta = 1
    ]
    
    # Bounds for the weights
    bounds = [(0, 1), (0, 1)]
    
    # Initial guess for the weights
    initial_weights = [0.5, 0.5]
    
    # Optimize the weights
    result = minimize(objective, initial_weights, bounds=bounds, constraints=constraints)
    
    # Get optimal weights
    alpha_opt, beta_opt = result.x
    
    # Calculate the combined predictions
    ensemble_predictions = []

    # Dynamic plotting
    fig, ax = plt.subplots(figsize=(12, 7))
    for i in range(len(actual_values)):
        combined_pred = alpha_opt * xgb_predictions[i] + beta_opt * sarimax_predictions[i]
        ensemble_predictions.append(combined_pred)
        
        # Update the plot dynamically
        ax.clear()
        ax.plot(dates[:i+1], actual_values[:i+1], color='red', marker='o', label='Actual Price', markersize=1)
        ax.plot(dates[:i+1], ensemble_predictions, color='blue', marker='o', linestyle='dashed', label='Ensemble Predicted Price', markersize=1)
        ax.set_title('Ensemble MAP Price Prediction')
        ax.set_xlabel('Dates')
        ax.set_ylabel('Prices')
        ax.legend()
        plot_placeholder.pyplot(fig)

    return alpha_opt, beta_opt, ensemble_predictions

# Streamlit App
st.title('Price Prediction App')

# Model selection
model_choice = st.selectbox('Choose a Model', ['XGBoost', 'SARIMAX', 'Ensemble'])
Frequency = st.selectbox('Choose a frequency', ['W', 'M', 'Q'])
if Frequency == 'W':
    new_merged_df_wscgd = pd.read_excel("Data/weighted_price_w.xlsx")
if Frequency == 'M':
    new_merged_df_wscgd = pd.read_excel("final_merged_df_m.xlsx")
if Frequency == 'Q':
    new_merged_df_wscgd = pd.read_excel("Data/weighted_price_q.xlsx")
   
# Average price for the commodity
average_price = 500

# Common input parameters
cutoff_date = '2020-01-01'

# Model parameters
if model_choice == 'XGBoost':
    lags = st.slider('Lags', min_value=1, max_value=10, value=2)
    use_gas = st.checkbox('Use Gas', value=True)
    use_wheat = st.checkbox('Use Wheat', value=True)
    use_corn = st.checkbox('Use Corn', value=True)
    use_soybeans = st.checkbox('Use Soybeans', value=True)
    use_demand = st.checkbox('Use Cumulative Demand', value=True)
    if st.button('Run XGBoost'):
        mse, smape_value, xgb_predictions, actuals, dates = forecast_prices(new_merged_df_wscgd, lags, use_gas, use_wheat, use_corn, use_soybeans, use_demand)
        rmse = np.sqrt(mse)

        # Display metrics using Streamlit's st.metric
        st.metric(label="RMSE", value=f"{rmse:.3f}")
        st.metric(label="SMAPE", value=f"{smape_value:.3f}")

elif model_choice == 'SARIMAX':
    order_p = st.slider('AR (p)', min_value=0, max_value=5, value=1)
    order_d = st.slider('I (d)', min_value=0, max_value=2, value=0)
    order_q = st.slider('MA (q)', min_value=0, max_value=5, value=0)
    exog_variable = st.selectbox('Exogenous Variable', ['wheat_value', 'corn_value', 'soybeans_value', 'gas_price', 'deviation_from_mean'])
    if st.button('Run SARIMAX'):
        sarimax_predictions, test_data, mse, smape_value = train_predict_sarimax_local(new_merged_df_wscgd, 'MAP_price', 'period_start', cutoff_date, exog_variable, order=(order_p, order_d, order_q))
        rmse = np.sqrt(mse)

        # Display metrics using Streamlit's st.metric
        st.metric(label="RMSE", value=f"{rmse:.3f}")
        st.metric(label="SMAPE", value=f"{smape_value:.3f}")

elif model_choice == 'Ensemble':
    # Run both models first to get predictions
    lags = st.slider('Lags', min_value=1, max_value=10, value=2)
    use_gas = st.checkbox('Use Gas', value=True)
    use_wheat = st.checkbox('Use Wheat', value=True)
    use_corn = st.checkbox('Use Corn', value=True)
    use_soybeans = st.checkbox('Use Soybeans', value=True)
    use_demand = st.checkbox('Use Cumulative Demand', value=True)
    
    order_p = st.slider('AR (p)', min_value=0, max_value=5, value=1)
    order_d = st.slider('I (d)', min_value=0, max_value=2, value=0)
    order_q = st.slider('MA (q)', min_value=0, max_value=5, value=0)
    exog_variable = st.selectbox('Exogenous Variable', ['wheat_value', 'corn_value', 'soybeans_value', 'gas_price', 'deviation_from_mean'])

    if st.button('Run Ensemble'):
        mse_xgb, smape_xgb, xgb_predictions, actuals_xgb, dates_xgb = forecast_prices(new_merged_df_wscgd, lags, use_gas, use_wheat, use_corn, use_soybeans, use_demand)
        sarimax_predictions, test_data, mse_sarimax, smape_sarimax = train_predict_sarimax_local(new_merged_df_wscgd, 'MAP_price', 'period_start', cutoff_date, exog_variable, order=(order_p, order_d, order_q))
        
        xgb_predictions = np.array(xgb_predictions)
        sarimax_predictions = np.array(sarimax_predictions)
        actuals = np.array(actuals_xgb)
        
        # Initialize plot container
        plot_placeholder = st.empty()
        
        # Calculate ensemble dynamically
        alpha, beta, ensemble_predictions = ensemble_forecast_dynamic(xgb_predictions, sarimax_predictions, actuals, dates_xgb, plot_placeholder)
        rmse_ensemble = np.sqrt(mean_squared_error(actuals, ensemble_predictions))
        smape_ensemble = calculate_smape(actuals, ensemble_predictions)

        # Display ensemble results
        # # st.metric(label="Ensemble RMSE", value=f"{rmse_ensemble:.3f}")
        # # st.metric(label="Ensemble SMAPE", value=f"{smape_ensemble:.3f}")
        # st.write(f"Optimal weights: Alpha (XGBoost) = {alpha:.3f}, Beta (SARIMAX) = {beta:.3f}")
