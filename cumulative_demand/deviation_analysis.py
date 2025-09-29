# deviation_analysis.py

import pandas as pd

def compute_deviation_from_mean(cumulative_demand_data, cumulative_stats, freq='W'):
    """
    Compute the deviation of the cumulative demand C_{n,p} from the average cumulative demand Cbar_p,
    where p represents the period (e.g., week, month, quarter, year) based on the given frequency.
    
    :param cumulative_demand_data: DataFrame containing cumulative demand C_{n,p}.
    :param cumulative_stats: DataFrame containing mean, max, and min of C_{n,p}.
    :param freq: Frequency ('W' for weekly, 'M' for monthly, 'Q' for quarterly, 'A' for annually).
    :return: A DataFrame with deviations from the mean cumulative demand.
    """

    # Determine the correct period identifier based on the frequency
    if freq == 'W':
        period_id = 'week_id'
    elif freq == 'M':
        period_id = 'month_id'
    elif freq == 'Q':
        period_id = 'quarter_id'
    elif freq == 'A':
        period_id = 'year_id'
    else:
        raise ValueError(f"Unsupported frequency: {freq}")

    # Merge cumulative demand data with cumulative stats to get the average cumulative demand for each period
    merged_data = pd.merge(cumulative_demand_data, cumulative_stats[["period_id", 'mean_Cnw']], on="period_id", how='left')

    # Calculate the deviation from the mean
    merged_data['deviation_from_mean'] = merged_data['cumulative_demand'] - merged_data['mean_Cnw']

    return merged_data
