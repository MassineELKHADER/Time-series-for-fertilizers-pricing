# exogenous_pipeline.py

import pandas as pd
from .gas import process_and_merge_gas_data
from .wheat import process_and_merge_wheat_data
from .soybeans import process_and_merge_soybeans_data
from .corn import process_and_merge_corn_data

def add_exogenous_variables(df, gas_file_path, wheat_file_path, soybeans_file_path, corn_file_path, cutoff_date='2004-01-01', commodity='MAP', freq='W'):
    """
    Adds exogenous variables (natural gas, wheat, soybeans, corn prices) to the main DataFrame.
    
    :param df: Main DataFrame with weighted prices.
    :param gas_file_path: Path to the Excel file containing natural gas prices.
    :param wheat_file_path: Path to the Excel file containing wheat prices.
    :param soybeans_file_path: Path to the Excel file containing soybeans prices.
    :param corn_file_path: Path to the Excel file containing corn prices.
    :param cutoff_date: Cutoff date for filtering data. Defaults to '2004-01-01'.
    :param commodity: String indicating the commodity type for renaming. Defaults to 'MAP'.
    :return: Final DataFrame with all exogenous variables added.
    """
    df = df.rename(columns={'period_start': 'date', 'adjusted_price': 'price'})
    
    # Merge gas data
    merged_df_gas = process_and_merge_gas_data(gas_file_path, df, cutoff_date, commodity, freq=freq)
    
    # Merge wheat data
    merged_df_wheat = process_and_merge_wheat_data(wheat_file_path, merged_df_gas, cutoff_date, commodity, freq=freq)
    
    # Filter wheat merged data
    merged_df_wheat_filtered = merged_df_wheat[merged_df_wheat['date'] > pd.Timestamp('2013-01-07')]
    
    # Merge soybeans data
    merged_df_soybeans = process_and_merge_soybeans_data(soybeans_file_path, merged_df_wheat_filtered, cutoff_date, commodity, freq=freq)
    
    # Filter soybeans merged data
    merged_df_soybeans_filtered = merged_df_soybeans[merged_df_soybeans['date'] > pd.Timestamp('2013-01-07')]
    
    # Merge corn data
    merged_df_corn = process_and_merge_corn_data(corn_file_path, merged_df_soybeans_filtered, cutoff_date, commodity, freq=freq)
    
    # Filter corn merged data
    final_merged_df = merged_df_corn[merged_df_corn['date'] > pd.Timestamp('2013-01-07')]
    
    if 'Unnamed: 0' in final_merged_df.columns:
        final_merged_df = final_merged_df.drop(columns=['Unnamed: 0'])
    
    return final_merged_df
