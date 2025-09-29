# pipeline.py

import matplotlib.pyplot as plt
from .data_processing import load_shipment_data
from .demand_calculation import calculate_cumulative_demand
from .demand_statistics import annually_average_cumulative_demand
from .deviation_analysis import compute_deviation_from_mean
from .plots import plot_cumulative_demand_per_year, plot_cumulative_demand_statistics

def plot_deviation_from_mean_grid(deviation_data, freq='W'):
    """
    Plot the deviation of the cumulative demand C_{n,p} from the average cumulative demand Cbar_p for each year
    in a 4x3 grid of subplots, where p is the period (week, month, quarter, year).

    :param deviation_data: DataFrame containing deviations from the mean.
    :param freq: Frequency ('W' for weekly, 'M' for monthly, 'Q' for quarterly, 'A' for annually).
    """
    years = range(2013, 2024)
    fig, axes = plt.subplots(4, 3, figsize=(15, 12), constrained_layout=True)
    
    # Determine the correct period identifier and label based on the frequency
    if freq == 'W':
        period_id = 'week_id'
        xlabel = 'Week'
    elif freq == 'M':
        period_id = 'month_id'
        xlabel = 'Month'
    elif freq == 'Q':
        period_id = 'quarter_id'
        xlabel = 'Quarter'
    elif freq == 'A':
        period_id = 'year_id'
        xlabel = 'Year'
    else:
        raise ValueError(f"Unsupported frequency: {freq}")

    # Loop through each year and create subplots
    for i, year in enumerate(years):
        ax = axes[i // 3, i % 3]  # Calculate the position in the grid
        yearly_deviation = deviation_data[deviation_data['year'] == year]
        
        # Plot the deviation for the specific year
        ax.plot(yearly_deviation["period_id"], yearly_deviation['deviation_from_mean'], marker='o', linestyle='-', color='red', label=f'Deviation for Year {year}')
        ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Deviation from Mean')
        ax.set_title(f'Year {year}')
        ax.legend(loc='upper left')

    plt.suptitle('Deviation from Mean Cumulative Demand (2013-2023)')
    plt.show()

def full_cumulative_demand_pipeline(data_ships_path, freq='W'):
    """
    Full pipeline to calculate, analyze, and plot cumulative demand data.

    :param data_ships_path: Path to the Excel file containing the shipment data.
    :return: Tuple containing cumulative_demand_data, cumulative_stats, deviation_data.
    """
    # Load and process data
    df_discharge_country = load_shipment_data(data_ships_path, freq=freq)
    cumulative_demand_data = calculate_cumulative_demand(df_discharge_country, freq=freq)
    
    # Calculate statistics
    cumulative_stats = annually_average_cumulative_demand(cumulative_demand_data, freq=freq)
    
    # Compute deviation
    deviation_data = compute_deviation_from_mean(cumulative_demand_data, cumulative_stats,freq=freq)
    
    # Plot results
    plot_cumulative_demand_per_year(cumulative_demand_data, freq=freq)
    plot_cumulative_demand_statistics(cumulative_stats, freq=freq)
    plot_deviation_from_mean_grid(deviation_data, freq=freq)
    
    return cumulative_demand_data, cumulative_stats, deviation_data
