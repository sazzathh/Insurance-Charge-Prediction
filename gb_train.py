import numpy as np
import pandas as pd
import pickle
import warnings

# Preprocessing
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

# Model
from sklearn.ensemble import GradientBoostingRegressor

# Metrics
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error



# =====================
# Load dataset
# =====================
df = pd.read_csv("insurance.csv")
print(df)

print("--- 1. DATA LOADING VERIFICATION ---")
print(f"Dataset Shape (Rows, Columns): {df.shape}\n")
print("First 5 Rows of the Dataset:")
print(df.head(), "\n")

# Target and features
X = df.drop(columns=["charges"])
y = df["charges"]

# =====================
# Column split
# =====================
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

# =====================
# Preprocessing
# =====================
num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", num_transformer, numerical_features),
    ("cat", cat_transformer, categorical_features)
])

# =====================
# Train-test split
# ====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================
# Base Gradient Boosting Model
# =====================
gb_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", GradientBoostingRegressor(n_estimators=100, random_state=42))
])

print("--- 5. BASE MODEL TRAINING ---")
gb_pipeline.fit(X_train, y_train)
print("Base model trained successfully.\n")

# =====================
# Cross-Validation (Base Model)
# =====================
print("--- 6. CROSS-VALIDATION METRICS ---")
cv_score = cross_val_score(
    gb_pipeline, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error"
)
print(f"RMSE per Fold: {-cv_score}")
print(f"Average RMSE: ${-cv_score.mean():.2f}")
print(f"Standard Deviation: ${cv_score.std():.2f}\n")

# =====================
# Hyperparameter Tuning
# =====================
print("--- 7. HYPERPARAMETER OPTIMIZATION ---")
param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 3, 5],
    "model__learning_rate": [0.01, 0.05, 0.1],
    "model__min_samples_split": [3, 5]
}

grid_search = GridSearchCV(
    estimator=gb_pipeline,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    verbose=1,
    scoring="neg_root_mean_squared_error"
)
grid_search.fit(X_train, y_train)

print(f"Grid search best score (RMSE): ${-grid_search.best_score_:.2f}")
print(f"Grid search best params: {grid_search.best_params_}\n")

# =====================
# Best Model Selection
# =====================
print("--- 8. BEST MODEL SELECTION COMPLETE ---")
best_pipeline = grid_search.best_estimator_
print(f"Optimized Hyperparameters: {best_pipeline.named_steps['model']}\n")

# =====================
# Evaluation (Test Set)
# =====================
print("--- 9. FINAL TEST SET EVALUATION ---")

y_test_pred = best_pipeline.predict(X_test)

print(f"R2 Score: {r2_score(y_test, y_test_pred):.4f}")
print(f"MAE:      ${mean_absolute_error(y_test, y_test_pred):.2f}")
print(f"RMSE:     ${root_mean_squared_error(y_test, y_test_pred):.2f}\n")

# =====================
# Save model (IMPORTANT)
# =====================

with open("Insurance_gb_model.pkl", "wb") as file:
    pickle.dump(best_pipeline, file)

print("✅ Gradient Boosting pipeline saved as Insurance_gb_model.pkl")
