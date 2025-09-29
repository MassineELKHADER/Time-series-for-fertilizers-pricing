from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from .data_processing import smape_kun, create_lag_features

def train_rf_regressor(data, lags=2, use_gas=True, use_wheat=True, use_corn=True, use_soybeans=True, use_demand=True, cutoff_date='2020-01-01'):
    # Create lag features
    lagged_data = create_lag_features(data['MAP_price'], lags)
    
    # Include the target and date columns
    lagged_data['MAP_price'] = data['MAP_price']
    lagged_data['date'] = data['date']
    
    # Conditionally include features based on the provided flags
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
    
    # Drop rows with NaN values resulting from lagging
    lagged_data.dropna(inplace=True)
    
    # Define the cutoff date
    cutoff_date = pd.to_datetime(cutoff_date)
    
    # Split the data into training and testing sets based on the cutoff date
    train_data = lagged_data[lagged_data['date'] < cutoff_date]
    test_data = lagged_data[lagged_data['date'] >= cutoff_date]
    
    X_train = train_data.drop(['MAP_price', 'date'], axis=1)
    y_train = train_data['MAP_price']
    X_test = test_data.drop(['MAP_price', 'date'], axis=1)
    y_test = test_data['MAP_price']
    
    # Initialize the Random Forest model and train on the initial data
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    
    # Dynamic forecasting
    history_X = X_train.copy()
    history_y = y_train.copy()
    rf_predictions = []

    for t in range(len(X_test)):
        # Make prediction for the next step
        x_input = X_test.iloc[t].values.reshape(1, -1)
        yhat = model.predict(x_input)
        rf_predictions.append(yhat[0])
        
        # Update the history with the new observation
        new_row = X_test.iloc[t].tolist()
        new_row.append(y_test.iloc[t])
        new_history_X = pd.DataFrame([new_row[:-1]], columns=history_X.columns)
        new_history_y = pd.Series([new_row[-1]])
        
        history_X = pd.concat([history_X, new_history_X], ignore_index=True)
        history_y = pd.concat([history_y, new_history_y], ignore_index=True)
        
        # Retrain the model with the updated history
        model.fit(history_X, history_y)
    
    # Calculate errors
    mse = mean_squared_error(y_test, rf_predictions)
    smape = smape_kun(y_test, rf_predictions)
    print(f'Testing Mean Squared Error: {mse:.3f}')
    print(f'Symmetric Mean Absolute Percentage Error: {smape:.3f}')
    
    # Plot predictions vs actual values
    plt.figure(figsize=(12, 7))
    plt.plot(test_data['date'], rf_predictions, color='green', marker='o', linestyle='dashed', label='Predicted price')
    plt.plot(test_data['date'], y_test.values, marker='o', color='red', label='Actual Price')
    plt.ylabel('Prices')
    plt.legend()
    plt.show()

    # Plot prediction error
    error = y_test.values - np.array(rf_predictions)
    plt.figure(figsize=(12, 7))
    plt.plot(test_data['date'], error, color='green', marker='o', linestyle='dashed', label='Prediction error')
    plt.ylabel('Error')
    plt.legend()
    plt.show()

    print('RMSE = ', np.sqrt(np.mean(error**2)))

    return mse, smape, rf_predictions, y_test
