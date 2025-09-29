# data_processing.py

import pandas as pd

def load_shipment_data(data_ships_path, freq='W'):
    """
    Load shipment data from the given Excel file path.

    :param data_ships_path: Path to the Excel file containing the shipment data.
    :return: Processed DataFrame with relevant shipment information.
    """
    data_ships = pd.read_excel(data_ships_path)

    # Select relevant columns
    cols = ['load_start_date', 'discharge_end_date', 'voyage_intake_metric_ton', 'discharge_country']
    df_discharge_country = data_ships[cols]

    # Create a new column for the week start based on discharge_end_date
    df_discharge_country['period_start'] = df_discharge_country['discharge_end_date'].dt.to_period(freq).apply(lambda r: r.start_time)

    # Create a year column
    df_discharge_country['year'] = df_discharge_country['period_start'].dt.year

    return df_discharge_country
