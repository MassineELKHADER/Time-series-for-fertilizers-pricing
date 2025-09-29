# wheat.py

import pandas as pd

def process_and_merge_wheat_data(wheat_file_path, df, cutoff_date='2004-01-01', commodity='MAP', freq='W'):
    """
    Processes wheat price data and merges it with another DataFrame based on date.
    
    :param wheat_file_path: Path to the Excel file containing wheat prices historical data.
    :param df: DataFrame to merge with the processed wheat price data.
    :param cutoff_date: Cutoff date for filtering data. Defaults to '2004-01-01'.
    :param commodity: String indicating the commodity type for renaming. Defaults to 'MAP'.
    :return: Merged DataFrame with wheat prices and another DataFrame's prices.
    """
    wheat_prices = pd.read_excel(wheat_file_path)
    wheat_prices.columns = wheat_prices.columns.str.strip()
    wheat_prices['date'] = pd.to_datetime(wheat_prices['date'])
    wheat_prices.set_index('date', inplace=True)
    weekly_wheat_prices = wheat_prices.resample(freq).mean()
    
    cutoff_date = pd.to_datetime(cutoff_date)
    weekly_wheat_prices = weekly_wheat_prices[weekly_wheat_prices.index > cutoff_date]
    
    merged_df = pd.merge_asof(weekly_wheat_prices, df, on='date', direction='nearest')
    merged_df.rename(columns={'value': 'wheat_value', 'price': f'{commodity}_price'}, inplace=True)
    merged_df = merged_df[:-4]  # Remove the last 4 rows
    
    return merged_df
