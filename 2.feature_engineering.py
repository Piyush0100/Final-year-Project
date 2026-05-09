import pandas as pd

# 1. Load your cleaned dataset (if you saved it from the last step)
df_cleaned = pd.read_csv(r'C:\Users\piyus\OneDrive\Desktop\Final Project\cleaned_inventory_data.csv')
df_cleaned['date'] = pd.to_datetime(df_cleaned['date'])

# 2. Ensure data is perfectly sorted by medicine and date
df_cleaned = df_cleaned.sort_values(by=['medicine_id', 'date']).reset_index(drop=True)

# 3. Define the feature engineering function
def add_time_series_features(group):
    # --- LAG FEATURES ---
    # What was the demand exactly 1 day ago? 
    group['demand_lag_1'] = group['demand'].shift(1)
    
    # What was the demand exactly 1 week ago? (Captures weekly seasonality)
    group['demand_lag_7'] = group['demand'].shift(7)
    
    # --- ROLLING AVERAGES ---
    # What is the average demand over the last 7 days? (Smooths out daily spikes)
    group['demand_rolling_avg_7'] = group['demand'].rolling(window=7).mean()
    
    # What is the average demand over the last 14 days?
    group['demand_rolling_avg_14'] = group['demand'].rolling(window=14).mean()
    
    return group

# 4. Apply the function to each medicine independently
df_features = df_cleaned.groupby('medicine_id', group_keys=False).apply(add_time_series_features)

# 5. Handle the NaN (Not a Number) values
# Shifting data backward creates empty rows at the very beginning of each medicine's timeline.
# Machine learning models will crash if they see NaNs, so we drop the first 14 days of each group.
df_features = df_features.dropna().reset_index(drop=True)

# Let's peek at the new columns to ensure it worked
print(df_features[['date', 'medicine_id', 'demand', 'demand_lag_1', 'demand_rolling_avg_7']].head(10))

# Save the final, ML-ready dataset
df_features.to_csv(r'C:\Users\piyus\OneDrive\Desktop\Final Project\ml_ready_inventory_data.csv', index=False)