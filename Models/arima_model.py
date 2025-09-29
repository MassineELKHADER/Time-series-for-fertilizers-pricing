# arima_model.py
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt
from .data_processing import smape_kun

def train_arima(df, price_col, date_col, cutoff_date_str='2020-01-01', order=(1,1,1)):
    cutoff_date = pd.to_datetime(cutoff_date_str)

    train_data = df[df[date_col] < cutoff_date]
    test_data = df[df[date_col] >= cutoff_date]

    train_ar = train_data[price_col].values
    test_ar = test_data[price_col].values

    history = [x for x in train_ar]
    arima_predictions = []

    for t in range(len(test_ar)):
        model = ARIMA(history, order=order)
        model_fit = model.fit()
        output = model_fit.forecast()
        yhat = output[0]
        arima_predictions.append(yhat)
        obs = test_ar[t]
        history.append(obs)

    error_smape = smape_kun(test_ar, arima_predictions)
    
    print('Symmetric Mean Absolute Percentage Error: %.3f' % error_smape)

    plt.figure(figsize=(12, 7))
    plt.plot(test_data[date_col], arima_predictions, color='green', marker='o', linestyle='dashed', label='Predicted Price')
    plt.plot(test_data[date_col], test_data[price_col], color='red', marker='o', label='Actual Price')
    plt.ylabel('Prices')
    plt.legend()
    plt.show()
    
    error = test_data[price_col] - arima_predictions
    plt.figure(figsize=(12,7))
    plt.plot(test_data[date_col], error, color='green', marker='o', linestyle='dashed', label='Prediction error')
    plt.show()
    print('RMSE = ', np.sqrt(np.mean(error**2)))

    return arima_predictions, test_data, error, error_smape
