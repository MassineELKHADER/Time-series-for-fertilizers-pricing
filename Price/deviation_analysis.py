# deviation_analysis.py

import pandas as pd

def add_deviation_to_price(df_price, deviation_data, freq='W'):
    """
    Merge the deviation from mean cumulative demand into df_price DataFrame, adjusting for different frequencies.

    :param df_price: DataFrame containing price data with a date column.
    :param deviation_data: DataFrame containing deviation from mean cumulative demand.
    :param freq: Frequency ('W' for weekly, 'M' for monthly, 'Q' for quarterly, 'A' for annually).
    :return: Updated df_price DataFrame with a new 'deviation_from_mean' column.
    """

    # Create the period start column and period ID based on the frequency
    if freq == 'W':
        df_price['period_start'] = df_price['date'].dt.to_period('W').apply(lambda r: r.start_time)
        df_price['period_id'] = df_price.groupby(df_price['date'].dt.year).cumcount() + 1
        period_label = 'week_id'
    elif freq == 'M':
        df_price['period_start'] = df_price['date'].dt.to_period('M').apply(lambda r: r.start_time)
        df_price['period_id'] = df_price.groupby(df_price['date'].dt.year).cumcount() + 1
        period_label = 'month_id'
    elif freq == 'Q':
        df_price['period_start'] = df_price['date'].dt.to_period('Q').apply(lambda r: r.start_time)
        df_price['period_id'] = df_price.groupby(df_price['date'].dt.year).cumcount() + 1
        period_label = 'quarter_id'
    elif freq == 'A':
        df_price['period_start'] = df_price['date'].dt.to_period('A').apply(lambda r: r.start_time)
        df_price['period_id'] = df_price.groupby(df_price['date'].dt.year).cumcount() + 1
        period_label = 'year_id'
    else:
        raise ValueError(f"Unsupported frequency: {freq}")

    # Ensure the deviation_data has the appropriate period ID based on the frequency
    deviation_data = deviation_data.rename(columns={period_label: 'period_id'})

    # Merge df_price with deviation_data on 'year' and 'period_id'
    df_price['year'] = df_price['date'].dt.year
    new_df_price = pd.merge(df_price, deviation_data[['year', 'period_id', 'deviation_from_mean']], 
                            on=['year', 'period_id'], how='left')

    return new_df_price
