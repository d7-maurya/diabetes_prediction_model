# train_model.py
# Train the diabetes progression prediction model and save it

import numpy as np
import pandas as pd
import pickle
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

print("="*60)
print("DIABETES PROGRESSION PREDICTION MODEL TRAINING")
print("="*60)

# Load the diabetes dataset
print("\nLoading Diabetes Dataset...")
diabetes = load_diabetes()
X, y = diabetes.data, diabetes.target

print(f"Number of samples: {X.shape[0]}")
print(f"Number of features: {X.shape[1]}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Train the model
print("\nTraining Linear Regression Model...")
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n" + "="*60)
print("MODEL PERFORMANCE")
print("="*60)
print(f"MSE:  {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAE:  {mae:.2f}")
print(f"R²:   {r2:.4f} ({r2*100:.2f}% variance explained)")
print("="*60)

# Save the model
with open('diabetes_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Save feature information
feature_info = {
    'feature_names': diabetes.feature_names,
    'coefficients': model.coef_.tolist(),
    'intercept': model.intercept_,
    'performance': {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }
}

with open('model_info.pkl', 'wb') as f:
    pickle.dump(feature_info, f)

print("\nModel saved successfully!")
print("Files created:")
print("  - diabetes_model.pkl")
print("  - model_info.pkl")
