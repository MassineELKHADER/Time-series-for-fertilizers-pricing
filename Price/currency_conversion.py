# currency_conversion.py

import pandas as pd
import numpy as np

currency_mapping = {
    'mexican_peso_to_usd': 'MXN',
    'argentine_peso_to_usd': 'ARS',
    'chinese_yuan_to_usd': 'RMB',
    'brazilian_real_to_usd': 'BRL',
    'canadian_dollar_to_usd': 'CAD',
    'euro_to_usd': 'EUR',
    'uk_pound_to_usd': 'GBP',
    'us_dollar_to_usd': 'USD'
}

def convert_currency(df, exchange_rates, freq='W'):
    new_df = df.copy()

    # Filter out rows where Year is NaN before creating PriceDate
    new_df = new_df.dropna(subset=['Year'])

    # If 'PriceDate' does not exist or is NaN, create it using the 'Year', 'Month', and optionally 'Quarter'
    if 'PriceDate' not in new_df.columns or new_df['PriceDate'].isnull().all():
        if 'Month' in new_df.columns and freq == 'M' and not new_df['Month'].isna().all():
            # Use 'Year' and 'Month' to create 'PriceDate' for monthly data
            new_df['PriceDate'] = pd.to_datetime(new_df[['Year', 'Month']].assign(DAY=1))
        elif 'Quarter' in new_df.columns and freq == 'Q':
            # Create a PriceDate based on the Year and Quarter (assuming first month of each quarter)
            quarter_to_month = {1: 1, 2: 4, 3: 7, 4: 10}  # Mapping of quarter to month
            new_df['PriceDate'] = pd.to_datetime(new_df['Year'].astype(str) + '-' +
                                                 new_df['Quarter'].map(quarter_to_month).astype(str) + '-01')
        elif freq == 'A':
            # For annual data, set 'PriceDate' to January 1st of the given year
            new_df['PriceDate'] = pd.to_datetime(new_df['Year'].astype(str) + '-01-01')

    # Ensure both 'PriceDate' and exchange_rates index are in datetime64[ns] format
    new_df['PriceDate'] = pd.to_datetime(new_df['PriceDate'])
    exchange_rates.index = pd.to_datetime(exchange_rates.index)

    
    # Drop rows where 'PriceDate' is NaN (if any remain after defining it)
    new_df = new_df.dropna(subset=['PriceDate'])

    # Sort 'new_df' and 'exchange_rates' for merge_asof
    new_df = new_df.sort_values('PriceDate')
    exchange_rates = exchange_rates.sort_index()

    # Merge using merge_asof (after ensuring 'PriceDate' is now defined)
    new_df = pd.merge_asof(new_df, exchange_rates, left_on='PriceDate', right_index=True)

    # Check if new_df is empty before further processing
    if new_df.empty:
        raise ValueError("The merged DataFrame 'new_df' is empty. Check alignment between 'PriceDate' and 'exchange_rates'.")

    # Further processing based on the specific logic
    for col in new_df.columns:
        if new_df.iloc[0][col] != 'USD/t':
            if pd.notna(new_df.iloc[0][col]) and isinstance(new_df.iloc[0][col], str) and '/' in new_df.iloc[0][col]:
                unit_currency = new_df.iloc[0][col]
                currency, unit = unit_currency.split('/')
                currency = currency.strip()
                unit = unit.strip()

                if currency in currency_mapping.values():
                    new_df.iloc[0][col] = 'USD/t'

    # Conversion logic for subsequent rows
    for index, row in new_df[1:].iterrows():
        for col in df.columns:
            if 'DAP' in col or 'MAP' in col or 'NPK' in col:
                if pd.notna(row[col]) and isinstance(row[col], (int, float)):
                    if '/' in df.iloc[0][col]:
                        currency, unit = df.iloc[0][col].split('/')
                        currency = currency.strip()
                        unit = unit.strip()
                        rate = row[currency]

                        if currency == 'USD' and unit == 'st':
                            new_df.at[index, col] = (float(row[col]) / 0.907185)
                        if pd.notna(rate):
                            price = float(row[col])
                            if unit == 't':
                                new_df.at[index, col] = price * rate
                            elif unit == 'st':
                                new_df.at[index, col] = (price * rate) / 0.907185

    final_df = new_df[df.columns]

    return final_df


def preprocess_exchange_rates_and_convert(df, exchange_rates_path, ars_to_usd_path, cutoff_date_str, freq='W'):
    """
    Preprocess exchange rates, use convert_currency, and handle ARS data separately.
    
    :param df: DataFrame containing commodity prices
    :param exchange_rates_path: Path to the exchange rates Excel file
    :param ars_to_usd_path: Path to the ARS to USD CSV file
    :param cutoff_date_str: String representing the cutoff date (e.g., '2004-01-01')
    :param freq: Resampling frequency for exchange rates ('W' for weekly, 'M' for monthly, etc.)
    :return: DataFrame with converted commodity prices and processed exchange rates
    """
    # Load and preprocess exchange rates from Excel
    exchange_rates = pd.read_excel(exchange_rates_path)
    exchange_rates['date'] = pd.to_datetime(exchange_rates['date'])

    # Fill missing data
    exchange_rates = exchange_rates.fillna(method='ffill')
    exchange_rates.set_index('date', inplace=True)

    # Resample exchange rates based on the specified frequency
    resampled_exchange_rates = exchange_rates.resample(freq).mean()

    # Define currency mapping
    currency_mapping = {
        'mexican_peso_to_usd': 'MXN',
        'argentine_peso_to_usd': 'ARS',
        'chinese_yuan_to_usd': 'RMB',
        'brazilian_real_to_usd': 'BRL',
        'canadian_dollar_to_usd': 'CAD',
        'euro_to_usd': 'EUR',
        'uk_pound_to_usd': 'GBP',
        'us_dollar_to_usd': 'USD'
    }

    # Rename columns in exchange_rates DataFrame
    resampled_exchange_rates.rename(columns=currency_mapping, inplace=True)

    # Fill NaN values in exchange rates
    for col in currency_mapping.values():
        if col in resampled_exchange_rates:
            resampled_exchange_rates[col] = resampled_exchange_rates[col].fillna(method='ffill')

    # Handle ARS separately
    ars_to_usd = pd.read_csv(ars_to_usd_path)
    ars_to_usd['Date'] = pd.to_datetime(ars_to_usd['Date'])

    # Fill missing data
    ars_to_usd = ars_to_usd.fillna(method='ffill')

    # Apply cutoff date and resample ARS data based on the specified frequency
    cutoff_date = pd.to_datetime(cutoff_date_str)
    ars_to_usd = ars_to_usd[ars_to_usd['Date'] > cutoff_date]
    ars_to_usd.set_index('Date', inplace=True)
    resampled_ars_to_usd = ars_to_usd.resample(freq).mean()
    resampled_ars_to_usd = resampled_ars_to_usd[['Close']]
    resampled_ars_to_usd.rename(columns={'Close': 'ARS'}, inplace=True)

    # Merge ARS with other exchange rates
    combined_exchange_rates = resampled_exchange_rates.join(resampled_ars_to_usd['ARS'], how='left')

    # Rename columns in the combined exchange rates DataFrame
    combined_exchange_rates.columns = combined_exchange_rates.columns.map(lambda x: currency_mapping.get(x, x))

    # Check if all required currencies are present
    currencies_to_keep = ['MXN', 'ARS', 'RMB', 'BRL', 'CAD', 'EUR', 'GBP', 'USD']
    missing_currencies = [currency for currency in currencies_to_keep if currency not in combined_exchange_rates.columns]
    if missing_currencies:
        raise KeyError(f"The following currencies are missing: {missing_currencies}")

    # Keep only specified currencies
    combined_exchange_rates = combined_exchange_rates[currencies_to_keep]

    # Fill any remaining NaN values
    combined_exchange_rates = combined_exchange_rates.fillna(method='ffill')

    # Convert commodity prices using combined exchange rates
    converted_df = convert_currency(df, combined_exchange_rates, freq=freq)

    return converted_df
