# data_processing.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

color_pal = sns.color_palette()
plt.style.use('fivethirtyeight')

def plot_train_test_split(df: pd.DataFrame, split_date: str) -> None:
    train = df.loc[df.index < split_date]
    test = df.loc[df.index >= split_date]

    fig, ax = plt.subplots(figsize=(15, 5))
    train.plot(ax=ax, label='Training Set', title='Data Train/Test Split', linewidth=1, markersize=5)
    test.plot(ax=ax, label='Test Set', linewidth=1, markersize=5)
    ax.axvline(pd.Timestamp(split_date), color='black', ls='--')
    ax.legend(['Training Set', 'Test Set'])
    plt.show()

def smape_kun(y_true, y_pred):
    return np.mean((np.abs(y_pred - y_true) * 200 / (np.abs(y_pred) + np.abs(y_true))))

def create_lag_features(data, lags):
    lagged_data = pd.DataFrame()
    for lag in range(1, lags + 1):
        lagged_data[f'lag_{lag}'] = data.shift(lag)
    return lagged_data
