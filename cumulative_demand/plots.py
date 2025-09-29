# plots.py

import matplotlib.pyplot as plt

def plot_cumulative_demand_per_year(cumulative_demand_data, freq='W'):
    """
    Plot the cumulative demand C_{n,p} for each year n, where p is the period (week, month, quarter, or year).

    :param cumulative_demand_data: DataFrame containing cumulative demand C_{n,p}.
    :param freq: Frequency ('W' for weekly, 'M' for monthly, 'Q' for quarterly, 'A' for annually).
    """
    plt.figure(figsize=(14, 8))

    # Determine the correct period identifier and label based on the frequency
    if freq == 'W':
        period_id = 'period_id'
        xlabel = 'Week'
    elif freq == 'M':
        period_id = 'period_id'
        xlabel = 'Month'
    elif freq == 'Q':
        period_id = 'period_id'
        xlabel = 'Quarter'
    elif freq == 'A':
        period_id = 'period_id'
        xlabel = 'Year'
    else:
        raise ValueError(f"Unsupported frequency: {freq}")

    # Plot cumulative demand for each year
    for year in cumulative_demand_data['year'].unique():
        yearly_data = cumulative_demand_data[cumulative_demand_data['year'] == year]
        plt.plot(yearly_data['period_id'], yearly_data['cumulative_demand'], label=f'Year {year}')

    plt.xlabel(xlabel)
    plt.ylabel(f'Cumulative Demand (C_{{n,{xlabel.lower()[0]}}})')
    plt.title(f'Cumulative Demand per {xlabel}')
    plt.legend(loc='upper left')
    plt.show()

def plot_cumulative_demand_statistics(cumulative_stats, freq='W'):
    """
    Plot the mean, min, and max cumulative demand C_{n,p} across years, where p is the period (week, month, quarter, or year).
    
    :param cumulative_stats: DataFrame containing mean, max, and min of C_{n,p}.
    :param freq: Frequency ('W' for weekly, 'M' for monthly, 'Q' for quarterly, 'A' for annually).
    """
    plt.figure(figsize=(14, 8))

    # Determine the correct period identifier and label based on the frequency
    if freq == 'W':
        period_id = 'period_idperiod_id'
        xlabel = 'Week'
    elif freq == 'M':
        period_id = 'period_idperiod_id'
        xlabel = 'Month'
    elif freq == 'Q':
        period_id = 'period_idperiod_id'
        xlabel = 'Quarter'
    elif freq == 'A':
        period_id = 'period_idperiod_id'
        xlabel = 'Year'
    else:
        raise ValueError(f"Unsupported frequency: {freq}")

    # Plot the mean cumulative demand and the min-max range
    plt.plot(cumulative_stats["period_id"], cumulative_stats['mean_Cnw'], color='blue', label='Mean Cumulative Demand')
    plt.fill_between(cumulative_stats["period_id"], cumulative_stats['min_Cnw'], cumulative_stats['max_Cnw'], color='gray', alpha=0.3, label='Min-Max Range')

    plt.xlabel(xlabel)
    plt.ylabel('Cumulative Demand')
    plt.title(f'Mean, Min, and Max Cumulative Demand Across Years ({xlabel})')
    plt.legend()
    plt.show()

def plot_deviation_from_mean(deviation_data, year, freq='W'):
    """
    Plot the deviation of the cumulative demand C_{n,p} from the average cumulative demand Cbar_p for a specified year,
    where p is the period (week, month, quarter, or year).

    :param deviation_data: DataFrame containing deviations from the mean.
    :param year: The specific year to plot the deviations for.
    :param freq: Frequency ('W' for weekly, 'M' for monthly, 'Q' for quarterly, 'A' for annually).
    """
    # Determine the correct period identifier and label based on the frequency
    if freq == 'W':
        period_id = 'period_id'
        xlabel = 'Week'
    elif freq == 'M':
        period_id = 'period_id'
        xlabel = 'Month'
    elif freq == 'Q':
        period_id = 'period_id'
        xlabel = 'Quarter'
    elif freq == 'A':
        period_id = 'period_id'
        xlabel = 'Year'
    else:
        raise ValueError(f"Unsupported frequency: {freq}")

    # Filter the data for the specific year
    yearly_deviation = deviation_data[deviation_data['year'] == year]
    
    # Plot the deviation from the mean for the specified year
    plt.figure(figsize=(10, 6))
    plt.plot(yearly_deviation["period_id"], yearly_deviation['deviation_from_mean'], marker='o', linestyle='-', color='red', label=f'Deviation for Year {year}')
    plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
    plt.xlabel(xlabel)
    plt.ylabel(f'Deviation from Mean $C_{{n,{xlabel.lower()[0]}}} - \\mathbb{{E}}[C_{{{xlabel.lower()[0]}}}]$')
    plt.title(f'Deviation from Mean Cumulative Demand for Year {year} ({xlabel})')
    plt.legend(loc='upper left')
    plt.show()
