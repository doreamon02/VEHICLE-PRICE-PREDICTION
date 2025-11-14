import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
import joblib

# Load dataset
file_path = r"D:\unified\Vehicle Price Prediction\dataset.csv"
df = pd.read_csv(file_path)

print("✅ Dataset loaded successfully!")
print("Rows:", df.shape[0], " Columns:", df.shape[1])
print(df.head(), "\n")

# Drop invalid price rows
df = df.dropna(subset=['price'])
df = df[df['price'] > 0]

# Separate target and features
target = 'price'
X = df.drop(columns=[target, "name", "description"], errors="ignore")
y = df[target]

# Identify numeric and categorical columns
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=200, random_state=42))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
print("⏳ Training model...")
model.fit(X_train, y_train)

# Evaluate model
from sklearn.metrics import mean_squared_error, r2_score
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n✅ Model Training Complete!")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.3f}")

# Save model
joblib.dump(model, r"D:\unified\Vehicle Price Prediction\vehicle_price_model.pkl")
print("\n💾 Model saved successfully at:")
print(r"D:\unified\Vehicle Price Prediction\vehicle_price_model.pkl")

# Verify model works
loaded_model = joblib.load(r"D:\unified\Vehicle Price Prediction\vehicle_price_model.pkl")
print("✅ Model verification successful — file is valid.")
