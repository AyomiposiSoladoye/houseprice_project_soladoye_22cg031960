import ssl
ssl._create_default_https_context = ssl._create_unverified_context


import numpy as np
import pandas as pd
import pickle

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Ames Housing dataset from sklearn
ames = fetch_openml(name="house_prices", as_frame=True)
df = ames.frame

# Select allowed features
features = [
    "OverallQual",
    "GrLivArea",
    "TotalBsmtSF",
    "GarageCars",
    "FullBath",
    "YearBuilt",
    "SalePrice"
]

df = df[features]

# Convert target to numeric
df["SalePrice"] = pd.to_numeric(df["SalePrice"])

# Handle missing values
df.fillna(df.mean(), inplace=True)

# Split features and target
X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save model and scaler
with open("house_price_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
