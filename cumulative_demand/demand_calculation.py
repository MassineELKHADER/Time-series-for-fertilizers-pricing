# demand_calculation.py

import pandas as pd

def calculate_cumulative_demand(df_discharge_country, freq='W'):
    """
    Calculate the cumulative demand for each specific period based on the frequency.

    :param df_discharge_country: DataFrame with shipment data.
    :param freq: Frequency for grouping ('W' for weekly, 'M' for monthly, 'Q' for quarterly, 'A' for yearly).
    :return: A DataFrame with cumulative demand for each period.
    """

    # Convert 'discharge_end_date' to datetime if it's not already
    df_discharge_country['discharge_end_date'] = pd.to_datetime(df_discharge_country['discharge_end_date'])

    # Define the period based on the frequency provided
    if freq == 'W':
        df_discharge_country['period_start'] = df_discharge_country['discharge_end_date'].dt.to_period('W').apply(lambda r: r.start_time)
    elif freq == 'M':
        df_discharge_country['period_start'] = df_discharge_country['discharge_end_date'].dt.to_period('M').apply(lambda r: r.start_time)
    elif freq == 'Q':
        df_discharge_country['period_start'] = df_discharge_country['discharge_end_date'].dt.to_period('Q').apply(lambda r: r.start_time)
    elif freq == 'A':
        df_discharge_country['period_start'] = df_discharge_country['discharge_end_date'].dt.to_period('A').apply(lambda r: r.start_time)
    else:
        raise ValueError(f"Unsupported frequency: {freq}")

    # Group by year and the selected period, summing up the intake metric tons
    df_discharge_country['year'] = df_discharge_country['discharge_end_date'].dt.year
    period_totals = df_discharge_country.groupby(['year', 'period_start'])['voyage_intake_metric_ton'].sum().reset_index()

    period_totals['period_id'] = period_totals.groupby('year').cumcount() + 1

    # Calculate the cumulative sum of deliveries (cumulative demand) for each year
    period_totals['cumulative_demand'] = period_totals.groupby('year')['voyage_intake_metric_ton'].cumsum()

    return period_totals
