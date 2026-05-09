import pandas as pd
import numpy as np
from datetime import datetime

# Configuration
num_medicines = 15
start_date = "2024-01-01"
end_date = "2025-12-31"
file_name = "pharmacy_sales_data.csv"

# Setup
np.random.seed(42)
date_range = pd.date_range(start=start_date, end=end_date, freq='D')
medicines = [f"Med_{i:02d}" for i in range(1, num_medicines + 1)]
data_list = []

print(f"Generating data for {len(medicines)} medicines over {len(date_range)} days...")

for med in medicines:
    # Each medicine starts with a different initial stock level
    current_inventory = np.random.randint(40, 120)
    
    for date in date_range:
        # 1. Feature: is_outbreak (3% chance of a spike)
        is_outbreak = np.random.choice([True, False], p=[0.03, 0.97])
        
        # 2. Feature: demand (Higher on weekends and during outbreaks)
        is_weekend = 1 if date.dayofweek >= 5 else 0
        base_demand = np.random.randint(5, 25)
        
        multiplier = 1.0
        if is_outbreak: multiplier *= 4.5
        if is_weekend: multiplier *= 1.3
        
        demand = int(base_demand * multiplier)
        
        # 3. Feature: supply_received (Arrives roughly every 5-7 days)
        # Probability of delivery is ~15% on any given day
        supply_received = np.random.choice([0, 80, 150], p=[0.85, 0.10, 0.05])
        
        # 4. Inventory Calculations
        beginning_inventory = current_inventory + supply_received
        ending_inventory = beginning_inventory - demand
        
        # 5. Feature: stockout (Binary target)
        stockout = 1 if ending_inventory < 0 else 0
        
        data_list.append({
            'date': date.strftime('%Y-%m-%d'),
            'medicine_id': med,
            'demand': demand,
            'supply_received': supply_received,
            'beginning_inventory': beginning_inventory,
            'ending_inventory': ending_inventory,
            'stockout': stockout,
            'is_outbreak': is_outbreak,
            'day_of_week': date.dayofweek
        })
        
        # Carry over stock to next day (cannot be less than 0)
        current_inventory = max(0, ending_inventory)

# Create DataFrame and Save
df = pd.DataFrame(data_list)
df.to_csv(file_name, index=False)

print(f"Success! Created {len(df)} rows. Saved to: {file_name}")