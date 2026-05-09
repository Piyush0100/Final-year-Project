import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error , mean_absolute_percentage_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib

# 1. Load and sort your data (Assuming df is already loaded and engineered)
df = pd.read_csv("ml_ready_inventory_data.csv")

# Ensure date is a datetime object and sort chronologically
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(by=['medicine_id', 'date']).reset_index(drop=True)

# Convert booleans to integers (XGBoost prefers numbers)
df['is_outbreak'] = df['is_outbreak'].astype(int)

# Convert text IDs (like 'Med_01') into numbers (0, 1, 2...)
label_encoder = LabelEncoder()
df['medicine_numeric'] = label_encoder.fit_transform(df['medicine_id'])
# Save the encoder so the web app knows the mapping
import joblib
joblib.dump(label_encoder, 'medicine_encoder.pkl')

features = [
    'medicine_numeric',
    'is_outbreak',
    'day_of_week', 
    'demand_lag_1', 'demand_lag_7', 
    'demand_rolling_avg_7', 'demand_rolling_avg_14'
]
target = 'demand'

# 2. Chronological Split (80/20)
split_idx = int(len(df) * 0.8)
train_data = df.iloc[:split_idx]
test_data = df.iloc[split_idx:]

X_train = train_data[features]
y_train = train_data[target]
X_test = test_data[features]
y_test = test_data[target]

# 3. Set up the Time Series Cross-Validation
# This creates 3 chronological testing windows to validate the model safely
tscv = TimeSeriesSplit(n_splits=3)

# 4. Define the Hyperparameter Grid
# The model will test every single combination of these numbers
param_grid = {
    'n_estimators': [100, 200, 300],        # Number of trees
    'learning_rate': [0.01, 0.05, 0.1],     # How aggressively it corrects mistakes
    'max_depth': [3, 5, 7],                 # How deep the decision trees go
    'subsample': [0.8, 1.0]                 # Percentage of data used per tree (prevents overfitting)
}

# 5. Initialize the Base Model and the Grid Search
base_model = xgb.XGBRegressor(random_state=42)

grid_search = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    cv=tscv,
    scoring='neg_mean_absolute_error', # We want to minimize the MAE
    verbose=1,
    n_jobs=-1 # Uses all your CPU cores to speed up the process
)

print("Starting Hyperparameter Tuning... (This might take a minute or two)")
grid_search.fit(X_train, y_train)

# 6. Extract the Best Model
best_model = grid_search.best_estimator_

print("\n--- Tuning Complete! ---")
print(f"Best Parameters Found: {grid_search.best_params_}")

# 7. Make Predictions with the Optimized Model
optimized_predictions = best_model.predict(X_test)

# 8. Evaluate the New Performance
optimized_mae = mean_absolute_error(y_test, optimized_predictions)
optimized_rmse = np.sqrt(mean_squared_error(y_test, optimized_predictions))

print(f"\nOptimized Model Performance:")
print(f"Mean Absolute Error (MAE): {optimized_mae:.2f} units")
print(f"Root Mean Squared Error (RMSE): {optimized_rmse:.2f} units")

# Calculate MAPE for the optimized model
# We multiply by 100 to convert it into a percentage format (e.g., 8.5%)
optimized_mape = mean_absolute_percentage_error(y_test, optimized_predictions) * 100

print(f"Mean Absolute Percentage Error (MAPE): {optimized_mape:.2f}%")

joblib.dump(best_model, 'optimized_xgboost_model.pkl')
print("Model saved successfully as optimized_xgboost_model.pkl!")