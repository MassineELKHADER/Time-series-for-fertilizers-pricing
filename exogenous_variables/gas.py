# gas.py

import pandas as pd

def process_and_merge_gas_data(gas_file_path, df, cutoff_date='2004-01-01', commodity='MAP', freq='W'):
    """
    Processes natural gas data and merges it with another DataFrame based on date.
    
    :param gas_file_path: Path to the Excel file containing natural gas futures historical data.
    :param df: DataFrame to merge with the processed natural gas data.
    :param cutoff_date: Cutoff date for merging data. Defaults to '2004-01-01'.
    :param commodity: String indicating the commodity type for renaming. Defaults to 'MAP'.
    :return: Merged DataFrame with natural gas prices and another DataFrame's prices.
    """
    natural_gas = pd.read_excel(gas_file_path)
    natural_gas = natural_gas[['Date', 'Price', 'Change %']]
    natural_gas['Date'] = pd.to_datetime(natural_gas['Date'])
    natural_gas.rename(columns={'Date': 'date', 'Price': 'gas_price'}, inplace=True)
    natural_gas = natural_gas.sort_values(by='date', ascending=True).reset_index(drop=True)
    natural_gas.set_index('date', inplace=True)
    weekly_natural_gas = natural_gas.resample(freq).mean()
    
    cutoff_date = pd.to_datetime(cutoff_date)
    weekly_natural_gas = weekly_natural_gas[weekly_natural_gas.index > cutoff_date]
    
    merged_df = pd.merge_asof(weekly_natural_gas, df, on='date', direction='nearest')
    merged_df.rename(columns={'price': f'{commodity}_price'}, inplace=True)
    
    return merged_df
