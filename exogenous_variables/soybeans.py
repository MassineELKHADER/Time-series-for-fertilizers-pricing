# soybeans.py

import pandas as pd

def process_and_merge_soybeans_data(soybeans_file_path, df, cutoff_date='2004-01-01', commodity='MAP', freq='W'):
    """
    Processes soybeans price data and merges it with another DataFrame based on date.
    
    :param soybeans_file_path: Path to the Excel file containing soybeans prices historical data.
    :param df: DataFrame to merge with the processed soybeans price data.
    :param cutoff_date: Cutoff date for filtering data. Defaults to '2004-01-01'.
    :param commodity: String indicating the commodity type for renaming. Defaults to 'MAP'.
    :return: Merged DataFrame with soybeans prices and another DataFrame's prices.
    """
    soybeans_prices = pd.read_excel(soybeans_file_path)
    soybeans_prices.columns = soybeans_prices.columns.str.strip()
    soybeans_prices['date'] = pd.to_datetime(soybeans_prices['date'])
    soybeans_prices.set_index('date', inplace=True)
    weekly_soybeans_prices = soybeans_prices.resample(freq).mean()
    
    cutoff_date = pd.to_datetime(cutoff_date)
    weekly_soybeans_prices = weekly_soybeans_prices[weekly_soybeans_prices.index > cutoff_date]
    
    merged_df = pd.merge_asof(weekly_soybeans_prices, df, on='date', direction='nearest')
    merged_df.rename(columns={'value': 'soybeans_value', 'price': f'{commodity}_price'}, inplace=True)
    merged_df = merged_df[:-4]  # Remove the last 4 rows
    
    return merged_df
