# data_processing.py

import pandas as pd
import numpy as np

def preprocess_price_data(price_data):
    # Replace column names
    price_data.columns = ['Year', 'Quarter', 'Month', 'PriceDate'] + list(price_data.columns[4:])
    
    price_data = price_data.dropna(subset=['Year', 'Quarter', 'Month', 'PriceDate'], how='all')

    price_data = price_data[price_data['Year'] != 'Year']

    price_data = price_data.reset_index(drop=True)

    return price_data

def process_commodity_data(df, commodity):
    """
    Process the dataset for a given commodity (DAP, MAP, NPK).
    
    :param df: DataFrame containing the raw data.
    :param commodity: String indicating the commodity type ('DAP', 'MAP', 'NPK').
    :return: Processed DataFrame for the specified commodity.
    """
    if commodity not in {"DAP", "MAP", "NPK"}:
        raise ValueError("The commodity you are specifying is neither DAP, MAP, nor NPK.")
    
    commodity_cols = [col for col in df.columns if col.startswith(commodity)]
    commodity_dataset = df[['Back to Contents', 'Unnamed: 1', 'Unnamed: 2', 'Unnamed: 3'] + commodity_cols]

    commodity_dataset.rename(columns={
        'Back to Contents': 'Year',
        'Unnamed: 1': 'Quarter',
        'Unnamed: 2': 'Month',
        'Unnamed: 3': 'PriceDate'
    }, inplace=True)

    commodity_dataset = commodity_dataset.drop(1).reset_index(drop=True)

    return commodity_dataset

def preprocess_quantity_data(quantity_data, freq='W'):
    """
    Preprocess the quantity_data DataFrame to keep only the relevant columns and group the data by a specified frequency and 'load_country'.
    
    :param quantity_data: Original DataFrame containing shipping data.
    :param freq: Frequency for grouping the data ('W' for weekly, 'M' for monthly, etc.).
    :return: Processed DataFrame with grouped data by the specified frequency and 'load_country'.
    """
    # Convert 'discharge_end_date' to datetime if it's not already
    quantity_data['discharge_end_date'] = pd.to_datetime(quantity_data['discharge_end_date'])
    
    # Extract the period based on the specified frequency
    quantity_data['period_start'] = quantity_data['discharge_end_date'].dt.to_period(freq).apply(lambda r: r.start_time)

    # Keep only the relevant columns
    relevant_columns = ['period_start', 'load_country', 'voyage_intake_metric_ton']
    quantity_data = quantity_data[relevant_columns]
    
    # Group by 'period_start' and 'load_country' and sum the 'voyage_intake_metric_ton'
    quantity_data = quantity_data.groupby(['period_start', 'load_country'], as_index=False).sum()
    
    return quantity_data
