import pandas as pd
import numpy as np
import scipy.stats as stats

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_squared_error


# ---------------------------
# Load data
# ---------------------------

df = pd.read_csv("data/processed/final_dataset_with_value.csv")

# ---------------------------
# Subset FWD
# ---------------------------

df_fwd = df[df["role"] == "FWD"].copy()

# Eliminar NaN en métricas clave
df_fwd = df_fwd.dropna(subset=["xg_per90", "xa_per90"])

print("FWD sample size:", len(df_fwd))


# ---------------------------
# Feature engineering
# ---------------------------

df_fwd["Age_squared"] = df_fwd["Age"] ** 2


features_numeric = [
    "Age",
    "Age_squared",
    "90s",
    "Goals_per90",
    "xg_per90",
    "xa_per90",
    "Shots_per90",
    "PasProg_per90",
    "CarProg_per90"
]

features_categorical = ["league"]

X = df_fwd[features_numeric + features_categorical]
y = df_fwd["log_value"]


# ---------------------------
# Train/test split
# ---------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# ---------------------------
# Preprocessing
# ---------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), features_numeric),
        ("cat", OneHotEncoder(drop="first"), features_categorical)
    ]
)


# ---------------------------
# Ridge with CV on alpha
# ---------------------------

alphas = np.logspace(-3, 3, 100)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("ridge", RidgeCV(alphas=alphas, cv=5))
])


# ---------------------------
# Fit
# ---------------------------

model.fit(X_train, y_train)


# ---------------------------
# Evaluation
# ---------------------------

y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

print("\nSelected alpha:", model.named_steps["ridge"].alpha_)

print("\nTrain R2:", r2_score(y_train, y_pred_train))
print("Test R2:", r2_score(y_test, y_pred_test))

print("\nTest RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_test)))


# ---------------------------
# Residuals (out-of-sample)
# ---------------------------

residuals = y_test - y_pred_test

print("\nResiduals summary:")
print(pd.Series(residuals).describe())


# ---------------------------
# Structural league analysis
# ---------------------------

results = X_test.copy()
results["real_log_value"] = y_test.values
results["pred_log_value"] = y_pred_test
results["residual"] = results["real_log_value"] - results["pred_log_value"]

print("\nMean residual by league:")
print(results.groupby("league")["residual"].mean())

print("\nResidual std by league:")
print(results.groupby("league")["residual"].std())

print("\nCount by league:")
print(results["league"].value_counts())

print("\nT-test Premier vs others:")

prem = results[results["league"] == "Premier League"]["residual"]
others = results[results["league"] != "Premier League"]["residual"]

t_stat, p_val = stats.ttest_ind(prem, others, equal_var=False)

print("t-stat:", t_stat)
print("p-value:", p_val)