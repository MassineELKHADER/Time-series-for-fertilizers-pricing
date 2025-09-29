# demand_statistics.py

import pandas as pd

def annually_average_cumulative_demand(cumulative_demand_data, freq='W'):
    """
    Compute the mean, max, and min of C_{n,p} for the given frequency.

    :param cumulative_demand_data: DataFrame containing cumulative demand C_{n,p}.
    :param freq: Frequency ('W' for weekly, 'M' for monthly, 'Q' for quarterly, 'A' for annually).
    :return: A DataFrame with mean, max, and min of C_{n,p} for each period.
    """

    # Group by the period_id and calculate the mean, min, and max of cumulative demand
    grouped = cumulative_demand_data.groupby('period_id').agg(
        mean_Cnw=('cumulative_demand', 'mean'),
        max_Cnw=('cumulative_demand', 'max'),
        min_Cnw=('cumulative_demand', 'min')
    ).reset_index()

    return grouped
