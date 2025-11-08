

import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
import matplotlib.pyplot as plt

# --------------------------
# 🌱 Randomize seed every run
# --------------------------
seed = random.randint(0, 9999)
print(f"🌱 Using random seed: {seed}\n")

# --------------------------
# 1️⃣ Load Dataset
# --------------------------
data = pd.read_csv("groundwater_data_fixed.csv")
print("✅ Dataset Loaded Successfully!")
print("Data Shape:", data.shape)
print(data.head(), "\n")

# --------------------------
# 2️⃣ Split Features & Target
# --------------------------
target = "Ground_Water_Level"
X = data.drop(columns=[target])
y = data[target]

categorical_cols = X.select_dtypes(include=["object"]).columns
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns

# --------------------------
# 3️⃣ Preprocessing Pipeline
# --------------------------
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# --------------------------
# 4️⃣ Train-Test Split (Random)
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=None
)

# --------------------------
# 5️⃣ Model Definition
# --------------------------
model = RandomForestRegressor()  # no random_state to allow variation

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', model)
])

# --------------------------
# 6️⃣ Hyperparameter Tuning (Randomized)
# --------------------------
param_grid = {
    'model__n_estimators': random.sample([50, 100, 150, 200, 250], 3),
    'model__max_depth': random.sample([10, 15, 20, 25, None], 3),
    'model__min_samples_split': random.sample([2, 3, 4, 5], 2),
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='r2',
    n_jobs=1
)

print("⏳ Training model... please wait")
grid_search.fit(X_train, y_train)
print("\n✅ Model Training Completed!")
print("Best Parameters:", grid_search.best_params_)

# --------------------------
# 7️⃣ Evaluate Model
# --------------------------
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n📊 Model Performance:")
print(f"MSE: {mse:.3f}")
print(f"R² Score: {r2:.3f}")

# --------------------------
# 8️⃣ Save Model
# --------------------------
os.makedirs("model", exist_ok=True)
model_path = f"model/groundwater_regressor_{seed}.pkl"
joblib.dump(best_model, model_path)
print(f"\n💾 Model saved as: {model_path}")




# --------------------------
# 🔍 Predict for Sample Input
# --------------------------
sample = X_test.sample(1)
predicted_level = best_model.predict(sample)

print("\n🔍 Sample Input:")
print(sample)
print(f"\n🌊 Predicted Ground Water Level: {predicted_level[0]:.2f} meters")
