# data_loader.py

import pandas as pd

def load_data(freq='W'):
    """
    Load price, quantity, and exchange rate data from Excel files.
    
    :param freq: Frequency of the price data ('W', 'M', 'Q', 'A').
    :return: Tuple containing price_data, quantity_data, and exchange_rates DataFrames.
    """
    file_path = "Data/CRU_dataset.xlsx"
    
    all_w = pd.read_excel(file_path, sheet_name='All_W')
    all_m = pd.read_excel(file_path, sheet_name='All_M')
    all_q = pd.read_excel(file_path, sheet_name='All_Q')
    all_a = pd.read_excel(file_path, sheet_name='All_A')

    if freq == 'W':
        price_data = all_w
    elif freq == 'M':
        price_data = all_m
    elif freq == 'Q':
        price_data = all_q
    elif freq == 'A':
        price_data = all_a

    data_ships = pd.read_excel("Data/fertilizers_trade.xlsx")
    data_ships['duration'] = data_ships['discharge_end_date'] - data_ships['load_end_date']

    quantity_data = data_ships
    exchange_rates = pd.read_excel("Data/exchange_rate_to_usd.xlsx")
    
    return price_data, quantity_data, exchange_rates
