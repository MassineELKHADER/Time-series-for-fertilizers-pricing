# pipeline.py

from .data_loader import load_data
from .data_processing import preprocess_price_data, process_commodity_data, preprocess_quantity_data
from .currency_conversion import convert_currency, preprocess_exchange_rates_and_convert
from .price_calculation import calculate_adjusted_weighted_price

import pandas as pd
import numpy as np

def full_pipeline_for_weighted_prices(exchange_rates_path, ars_to_usd_path, cutoff_date_str, commodity='MAP', freq='W'):
    """
    Execute the full pipeline to calculate the weighted price for the specified commodity.
    
    :param exchange_rates_path: Path to the exchange rate dataset.
    :param ars_to_usd_path: Path to the exchange rate dataset for ARS.
    :param cutoff_date_str: Cutoff date for considering price data.
    :param commodity: String indicating the commodity type ('DAP', 'MAP', 'NPK').
    :param freq: Frequency of the forecast ('W', 'M', 'Q', 'A').
    :return: DataFrame with 'week_start' and calculated 'adjusted_price'.
    """
    
    price_data, quantity_data, _ = load_data(freq)
    quantity_data_processed = preprocess_quantity_data(quantity_data, freq=freq)
    commodity_dataset = process_commodity_data(price_data, commodity=commodity)
    converted_df = preprocess_exchange_rates_and_convert(commodity_dataset, exchange_rates_path, ars_to_usd_path, cutoff_date_str, freq=freq)
    price_data_processed = preprocess_price_data(converted_df)

    weekly_weighted_price = calculate_adjusted_weighted_price(price_data_processed, quantity_data_processed, commodity=commodity, freq=freq)
    weekly_weighted_price.replace(0, np.nan, inplace=True)
    weekly_weighted_price.fillna(method='ffill', inplace=True)
    return weekly_weighted_price
