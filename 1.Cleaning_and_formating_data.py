import pandas as pd

# 1. Load your dataset (replace with your actual file path)
df = pd.read_csv(r'C:\Users\piyus\OneDrive\Desktop\Final Project\senthatic data\pharmacy_sales_data.csv')

# 2. Ensure the date column is actually a datetime object so it sorts correctly
# Based on your image, the format looks like DD-MM-YYYY
df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')


# 3. Sort by medicine_id and date to ensure chronological order
df = df.sort_values(by=['medicine_id', 'date']).reset_index(drop=True)

# 4. Define a function to recalculate inventory logic for a single medicine
def fix_inventory_logic(group):
    beg_inv = []
    end_inv = []
    
    # Start with the very first beginning_inventory value for this medicine
    current_stock = group['beginning_inventory'].iloc[0]
    
    for index, row in group.iterrows():
        # The current stock is today's beginning inventory
        beg_inv.append(current_stock)
        
        # Calculate today's ending inventory: Beg + Supply - Demand
        new_stock = current_stock + row['supply_received'] - row['demand']
        
        # Cap the inventory at 0 (No negative physical stock)
        new_stock = max(0, new_stock)
        end_inv.append(new_stock)
        
        # Today's ending inventory becomes tomorrow's beginning inventory
        current_stock = new_stock
        
    # Assign the corrected lists back to the group
    group['beginning_inventory'] = beg_inv
    group['ending_inventory'] = end_inv
    
    return group

# 5. Apply the function to each medicine independently
df_cleaned = df.groupby('medicine_id', group_keys=False).apply(fix_inventory_logic)

# 6. Recalculate the 'stockout' column just to be absolutely sure it's accurate
# A stockout occurs if ending_inventory is 0 AND demand was greater than 0
df_cleaned['stockout'] = ((df_cleaned['ending_inventory'] == 0) & (df_cleaned['demand'] > 0)).astype(int)

# Optional: Check the first 20 rows of Med_01 to verify the fix
print(df_cleaned[df_cleaned['medicine_id'] == 'Med_01'].head(20))

# Save the cleaned dataset to a new CSV
df_cleaned.to_csv('cleaned_inventory_data.csv', index=False)