# corn.py

import pandas as pd

def process_and_merge_corn_data(corn_file_path, df, cutoff_date='2004-01-01', commodity='MAP', freq='W'):
    """
    Processes corn price data and merges it with another DataFrame based on date.
    
    :param corn_file_path: Path to the Excel file containing corn prices historical data.
    :param df: DataFrame to merge with the processed corn price data.
    :param cutoff_date: Cutoff date for filtering data. Defaults to '2004-01-01'.
    :param commodity: String indicating the commodity type for renaming. Defaults to 'MAP'.
    :return: Merged DataFrame with corn prices and another DataFrame's prices.
    """
    corn_prices = pd.read_excel(corn_file_path)
    corn_prices.columns = corn_prices.columns.str.strip()
    corn_prices['date'] = pd.to_datetime(corn_prices['date'])
    corn_prices.set_index('date', inplace=True)
    weekly_corn_prices = corn_prices.resample(freq).mean()
    
    cutoff_date = pd.to_datetime(cutoff_date)
    weekly_corn_prices = weekly_corn_prices[weekly_corn_prices.index > cutoff_date]
    
    merged_df = pd.merge_asof(weekly_corn_prices, df, on='date', direction='nearest')
    merged_df.rename(columns={'value': 'corn_value', 'price': f'{commodity}_price'}, inplace=True)
    merged_df = merged_df[:-4]  # Remove the last 4 rows
    
    return merged_df
