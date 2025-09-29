# sarimax_model.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error
from .data_processing import smape_kun

def train_predict_sarimax(merged_df, price_col, date_col, cutoff_date_str, exog_variable, order=(1,1,1)):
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

    for t in range(len(test_price)):
        model = SARIMAX(history_price, exog=history_exog, order=order)
        model_fit = model.fit(disp=False)
        output = model_fit.forecast(steps=1, exog=[test_exog[t]])
        yhat = output[0]
        predictions.append(yhat)
        history_price.append(test_price[t])
        history_exog.append(test_exog[t])

    mse = mean_squared_error(test_price, predictions)
    smape = smape_kun(test_price, predictions)
    
    return predictions, test_data, mse, smape

def plot_predictions(test_data, date_col, price_col, predictions):
    plt.figure(figsize=(12, 7))
    
    plt.scatter(test_data[date_col], predictions, color='green', marker='o', label='Predicted Price')
    plt.scatter(test_data[date_col], test_data[price_col], color='red', marker='o', label='Actual Price')
    plt.title('Price Prediction')
    plt.xlabel('Dates')
    plt.ylabel('Prices')
    plt.legend()
    plt.show()

    error = test_data[price_col] - predictions
    plt.figure(figsize=(12, 7))
    plt.plot(test_data[date_col], error, color='green', marker='o', linestyle='dashed', label='Prediction Error')
    plt.title('Prediction Error over Time')
    plt.xlabel('Dates')
    plt.ylabel('Error')
    plt.legend()
    plt.show()

    rmse = np.sqrt(mean_squared_error(test_data[price_col], predictions))
    print('RMSE = ', rmse)
