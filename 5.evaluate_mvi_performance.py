import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("Loading project files...")
try:
    df = pd.read_csv('ml_ready_inventory_data.csv')
    model = joblib.load('optimized_xgboost_model.pkl')
    encoder = joblib.load('medicine_encoder.pkl')
except FileNotFoundError as e:
    print(f"Error loading files: {e}")
    exit()

# ==========================================
# 1. PREPARE EXACT COLUMNS
# ==========================================
# Sort chronologically
if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by=['medicine_id', 'date']).reset_index(drop=True)

# XGBoost requires booleans to be integers (True/False -> 1/0)
df['is_outbreak'] = df['is_outbreak'].astype(int)

# Create the numeric medicine ID *BEFORE* we drop any rows
df['medicine_numeric'] = encoder.transform(df['medicine_id'])

# The EXACT 7 columns your XGBoost model expects, in order
feature_cols = [
    'medicine_numeric', 
    'is_outbreak', 
    'day_of_week', 
    'demand_lag_1', 
    'demand_lag_7', 
    'demand_rolling_avg_7', 
    'demand_rolling_avg_14'
]

# Drop empty rows and isolate features
df = df.dropna(subset=feature_cols)
X = df[feature_cols]

# A stockout occurred if ending_inventory was 0 or less
df['Actual_Stockout'] = np.where(df['ending_inventory'] <= 0, 1, 0)

# ==========================================
# 2. GENERATE XGBOOST PREDICTIONS
# ==========================================
print("Generating XGBoost demand predictions...")
df['Predicted_Demand'] = model.predict(X)
df['Predicted_Demand'] = df['Predicted_Demand'].clip(lower=0)

# ==========================================
# 3. APPLY MVI BUSINESS LOGIC
# ==========================================
print("Calculating Medicine Vulnerability Index (MVI)...")
def calculate_mvi_row(row):
    safety_buffer = 5 
    required_inventory = row['Predicted_Demand'] + safety_buffer
    
    # Calculate starting stock for the day
    current_stock = row['ending_inventory'] + row['demand'] 
    
    if current_stock <= 0:
        return 999.0 # Critical Alert
    return required_inventory / current_stock

df['MVI_Score'] = df.apply(calculate_mvi_row, axis=1)

# Threshold logic: MVI > 1.15 triggers a Critical Alert
critical_threshold = 1.15
df['Predicted_Critical_Alert'] = np.where(df['MVI_Score'] > critical_threshold, 1, 0)

# ==========================================
# 4. CALCULATE METRICS
# ==========================================
y_true = df['Actual_Stockout']
y_pred = df['Predicted_Critical_Alert']

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

print("\n" + "="*50)
print(" MVI OPERATIONAL PERFORMANCE METRICS ")
print("="*50)
print(f"Total Records Evaluated : {len(df)}")
print(f"Critical Threshold Used : MVI > {critical_threshold}\n")
print(f"Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision : {precision:.4f} ({precision*100:.2f}%)")
print(f"F1-Score  : {f1:.4f}\n")
print("-" * 50)
print(" CONFUSION MATRIX BREAKDOWN")
print("-" * 50)
print(f"True Positives  (TP) : {tp} (Successfully warned of a crisis)")
print(f"True Negatives  (TN) : {tn} (Correctly stayed silent when safe)")
print(f"False Positives (FP) : {fp} (Ordered early / False Alarm)")
print(f"False Negatives (FN) : {fn} (FAILED to warn / Patient Crisis)")
print("="*50)