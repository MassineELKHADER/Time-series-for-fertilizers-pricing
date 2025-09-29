
import pandas as pd
import numpy as np


MAP_country_to_price_column = {
    'USA': ['MAP Granular Bulk FOB US New Orleans barge Spot', 'MAP Granular Bulk FOB US Twin Cities Spot', 'MAP Granular Bulk FOB US Tulsa Spot', 'MAP Granular Bulk FOB US Cincinnati Spot',
            'MAP Granular Bulk FOB US Midwest Spot', 'MAP Granular Bulk FOB US Southern Plains Spot', 'MAP Bulk FOB US Central Florida Spot', 'MAP Granular Bulk FOB US Gulf/Tampa Spot'],
    'Brazil': ['MAP Bulk FOB Brazil plant Spot', 'MAP Granular Bulk CFR Brazil Spot', 'MAP Granular Bulk CFR Brazil 11-44 Spot', 'MAP Bulk FOB Brazil Inland, Spot'],
    'Morocco': ['MAP Granular Bulk FOB Morocco Spot'],
    'China': ['MAP Granular Bulk FOB China 11-44 Spot', 'MAP Bagged EXW China 11-44-0 (excludes export sales) Spot', 'MAP Bagged EXW China 10-50-0 (excludes export sales) Spot'],
    'Saudi Arabia': ['MAP Granular Bulk FOB Saudi Arabia Spot'],
    'Mexico': ['MAP Granular Bulk FOB Mexico Spot/Contract'],
    'Australia': [],
    'Russia': ['MAP Granular Bulk FOB Baltic/Black Sea Spot'],
    'Israel': [],
    'Jordan': [],
    'Tunisia': [],
    'Lithuania': [],
    'Bulgaria': [],
    'Argentina' : ['MAP Granular Bulk CFR Argentina Spot'],
    'Canada' : ['MAP Granular Bulk DEL Western Canada Spot']
}


# Define the mapping between load_country and relevant price columns
DAP_country_to_price_column = {
    'USA': [
        'DAP Bulk FOB US Gulf/Tampa Spot', 'DAP Bulk FOB US Central Florida Spot',
        'DAP Bulk FOB US New Orleans barge Spot', 'DAP Bulk FOB US Midwest Spot',
        'DAP Bulk FOB US Midwest East Spot', 'DAP Bulk FOB US Midwest West Spot',
        'DAP Bulk FOB US Southern Plains Spot', 'DAP Bulk FOB US South Spot',
        'DAP Bulk FOB US Twin Cities Spot', 'DAP Bulk FOB US Tulsa Spot',
        'DAP Bulk FOB US Cincinnati Spot', 'DAP Bulk DEL US California Spot',
        'DAP Bulk DEL US Northwest Spot'
    ],
    'Mexico': ['DAP Bulk FOB Mexico Spot/Contract', 'DAP Bulk FOB NW Mexico Spot'],
    'Brazil': ['DAP Bulk CFR Argentina/Uruguay Spot'],
    'Argentina': ['DAP Bulk FOB Argentina Spot'],
    'India': ['DAP Bulk CFR India Spot'],
    'Pakistan': ['DAP Bulk CFR Pakistan Spot'],
    'China': [
        'DAP Bulk FOB China Spot', 'DAP Bulk CFR China Spot',
        'DAP Bagged CFR China Spot', 'DAP Bagged CPT China wholesale Spot',
        'DAP Bagged EXW China (excludes export sales) Spot'
    ],
    'Saudi Arabia': ['DAP Bulk FOB Saudi Arabia Spot'],
    'Tunisia': ['DAP Bulk FOB Tunisia Spot'],
    'Morocco': ['DAP Bulk FOB Morocco Spot'],
    'Jordan': ['DAP Bulk FOB Jordan Spot'],
    'North Africa': ['DAP Bulk FOB North Africa Spot'],
    'Australia': ['DAP Bulk FOB Australia Spot'],
    'Baltic/Black Sea': ['DAP Bulk FOB Baltic/Black Sea Spot'],
    'Terneuzen/Ghent': ['DAP Bulk FCA Terneuzen/Ghent Spot']
}


# Define the mapping between load_country and relevant price columns
NPK_country_to_price_column = {
    'Russia': [
        'NPKs Bulk FOB Baltic Sea 16-16-16 Spot',
        'NPKs Bulk FOB Baltic Sea 16-16-16 (non-SE Asia netback) Spot',
        'NPKs Bulk FOB Baltic Sea 15-15-15 Spot',
        'NPKs Bulk FOB Baltic Sea 15-15-15 (non-SE Asia netback) Spot',
        'NPKs Bulk FOB Baltic Sea/Black Sea 10-26-26 Spot'
    ],
    'France': ['NPKs Bulk CPT France 17-17-17 Spot'],
    'Italy': ['NPKs Bagged DEL Italy 8-24-24 Spot'],
    'Germany': ['NPKs Bulk CIF Germany 15-15-15 Spot'],
    'UK': ['NPKs Bagged CPT UK 20-10-10 Spot'],
    'Morocco': [
        'NPKs Bulk FOB Morocco 15-15-15 Spot', 'NPKs Bulk FOB Morocco 19-38-0-7 Spot',
        'NPKs Bulk FOB Morocco 12-46-0-7 Spot'
    ],
    'India': [
        'NPKs Bulk CFR India 20-20-0-13 Spot', 'NPKs Bulk CFR India 10-26-26 Spot'
    ],
    'West Africa': ['NPKs Bulk CFR West Africa 15-15-15 Spot'],
    'Brazil': ['NPKs Bulk CFR Brazil 12-46-0-7 Spot'],
    'China': [
        'NPKs Bulk CFR China 16-16-16 Spot',
        'NPKs Bagged EXW China 15-15-15-Cl (excludes export sales) Spot',
        'NPKs Bagged EXW China 15-15-15-S (excludes export sales) Spot'
    ],
    'Southeast Asia': ['NPKs Bulk CFR Southeast Asia 16-16-16 Spot']
}

def calculate_adjusted_weighted_price(price_data, quantity_data, commodity='MAP', freq='W'):
    """
    Calculate the adjusted weighted average price for a given commodity.
    
    :param price_data: DataFrame with price data.
    :param quantity_data: DataFrame with quantity data.
    :param commodity: String indicating the commodity type ('DAP', 'MAP', 'NPK').
    :param freq: String indicating the frequency ('W', 'M', 'Q', 'A').
    :return: DataFrame with 'period_start' and calculated 'adjusted_price'.
    """
    
    # Create 'period_start' column for quantity_data based on the frequency
    quantity_data['period_start'] = pd.to_datetime(quantity_data['period_start'])
    
    if freq == 'W':  # Weekly
        quantity_data['period_start'] = quantity_data['period_start'].dt.to_period('W').apply(lambda r: r.start_time)
    elif freq == 'M':  # Monthly
        quantity_data['period_start'] = quantity_data['period_start'].dt.to_period('M').apply(lambda r: r.start_time)
    elif freq == 'Q':  # Quarterly
        quantity_data['period_start'] = quantity_data['period_start'].dt.to_period('Q').apply(lambda r: r.start_time)
    elif freq == 'A':  # Annually
        quantity_data['period_start'] = quantity_data['period_start'].dt.to_period('A').apply(lambda r: r.start_time)
    else:
        raise ValueError(f"Unsupported frequency: {freq}")
    
    # Ensure there are no NaN values in Year or Quarter for quarterly data
    if freq == 'Q':
        price_data = price_data.dropna(subset=['Year', 'Quarter'])
        
    # Create 'PriceDate' column based on the frequency for price_data
    if freq == 'W':  # Weekly
        price_data['PriceDate'] = pd.to_datetime(price_data['PriceDate'])
    elif freq == 'M':  # Monthly
        price_data['PriceDate'] = pd.to_datetime(price_data[['Year', 'Month']].assign(DAY=1))
    elif freq == 'Q':  # Quarterly
        # Directly convert the 'Year' and 'Quarter' to datetime without using to_timestamp
        price_data['PriceDate'] = pd.PeriodIndex(year=price_data['Year'].astype(int), quarter=price_data['Quarter'].astype(int), freq='Q').to_timestamp()
    elif freq == 'A':  # Annually
        price_data['PriceDate'] = pd.to_datetime(price_data['Year'].astype(str) + '-01-01')
    else:
        raise ValueError(f"Unsupported frequency: {freq}")

    # Align the frequency of the PriceDate
    price_data['PriceDate'] = price_data['PriceDate'].dt.to_period(freq).apply(lambda r: r.start_time)

    adjusted_prices = pd.DataFrame(columns=['period_start', 'adjusted_price'])

    # Map the commodity to its corresponding price columns
    if commodity == 'MAP':
        country_to_price_column = MAP_country_to_price_column
    elif commodity == 'DAP':
        country_to_price_column = DAP_country_to_price_column
    elif commodity == 'NPK':
        country_to_price_column = NPK_country_to_price_column
    else:
        raise ValueError(f"Unsupported commodity: {commodity}")

    # Get unique periods from price_data
    unique_periods = price_data['PriceDate'].unique()
    
    for period_start in unique_periods:
        period_quantity_data = quantity_data[quantity_data['period_start'] == period_start]
        period_price_data = price_data[price_data['PriceDate'] == period_start]
    
        weighted_price_sum = 0
        total_quantity = 0
        
        for country, price_columns in country_to_price_column.items():
            valid_price_columns = [col for col in price_columns if col in period_price_data.columns]
            
            if not valid_price_columns:
                continue
            
            # Get the price data for the valid columns
            non_nan_prices = period_price_data[valid_price_columns].apply(pd.to_numeric, errors='coerce').dropna(axis=1, how='all')
    
            if non_nan_prices.empty:
                continue

            # Calculate the average price for the country in the period
            P_country = non_nan_prices.mean(axis=1, skipna=True).mean()
    
            # Get the quantity data for the country in the period
            country_quantity_data = period_quantity_data[period_quantity_data['load_country'] == country]
    
            if not country_quantity_data.empty:
                Q_country = country_quantity_data['voyage_intake_metric_ton'].sum()
                weighted_price_sum += P_country * Q_country
                total_quantity += Q_country
            else:
                # Estimate pseudo_quantity if no quantity data is available
                pseudo_quantity = (total_quantity / len(non_nan_prices.columns)) if total_quantity != 0 else 0
                weighted_price_sum += P_country * pseudo_quantity
                total_quantity += pseudo_quantity
    
        adjusted_price = weighted_price_sum / total_quantity if total_quantity != 0 else 0
        adjusted_prices = adjusted_prices._append({'period_start': period_start, 'adjusted_price': adjusted_price}, ignore_index=True)
    
    # Reindex the DataFrame to include all periods
    adjusted_prices = adjusted_prices.set_index('period_start').reindex(sorted(unique_periods), fill_value=0).reset_index()
    
    return adjusted_prices
