import pandas as pd
import numpy as np

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_squared_error
import scipy.stats as stats


# ---------------------------
# Load data
# ---------------------------

df = pd.read_csv("data/processed/final_dataset_with_value.csv")


# ---------------------------
# Subset FWD
# ---------------------------

df = df[df["role"] == "FWD"].copy()
df = df.dropna(subset=["xg_per90", "xa_per90"]).copy()

# Remove unrealistic outliers
df = df[
    (df["xg_per90"] < 1.5) &
    (df["Goals_per90"] < 1.5)
].copy()

print("FWD sample size:", len(df))


# ---------------------------
# Feature engineering
# ---------------------------

df["Age_squared"] = df["Age"] ** 2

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

X = df[features_numeric + features_categorical]
y = df["log_value"]


# ---------------------------
# K-Fold setup
# ---------------------------

kf = KFold(n_splits=5, shuffle=True, random_state=42)

alphas = np.logspace(-3, 3, 100)

oof_preds = np.zeros(len(df))
oof_true = y.values.copy()

fold_r2 = []
fold_rmse = []


# ---------------------------
# Loop
# ---------------------------

for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
    print(f"\nFold {fold + 1}")

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), features_numeric),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), features_categorical)
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("ridge", RidgeCV(alphas=alphas, cv=5))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    oof_preds[test_idx] = y_pred

    # metrics
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    fold_r2.append(r2)
    fold_rmse.append(rmse)

    print("R2:", r2)
    print("RMSE:", rmse)


# ---------------------------
# SAVE METRICS (🔥 CLAVE)
# ---------------------------

df_metrics = pd.DataFrame({
    "fold": np.arange(1, 6),
    "r2": fold_r2,
    "rmse": fold_rmse
})

df_metrics.to_csv("data/processed/fwd_kfold_metrics.csv", index=False)


# ---------------------------
# Overall performance
# ---------------------------

print("\n=== Overall Performance ===")
print("Mean R2:", np.mean(fold_r2))
print("Std R2:", np.std(fold_r2))
print("Mean RMSE:", np.mean(fold_rmse))


# ---------------------------
# Residuals (OOF)
# ---------------------------

df_results = df.copy()
df_results["pred_log_value"] = oof_preds
df_results["residual"] = df_results["log_value"] - df_results["pred_log_value"]


# ---------------------------
# Structural analysis
# ---------------------------

print("\nResiduals summary:")
print(df_results["residual"].describe())

print("\nMean residual by league:")
print(df_results.groupby("league")["residual"].mean())

print("\nStd residual by league:")
print(df_results.groupby("league")["residual"].std())

print("\nCount by league:")
print(df_results["league"].value_counts())


# ---------------------------
# Statistical test
# ---------------------------

prem = df_results[df_results["league"] == "Premier League"]["residual"]
others = df_results[df_results["league"] != "Premier League"]["residual"]

t_stat, p_val = stats.ttest_ind(prem, others, equal_var=False)

print("\nT-test Premier vs others (OOF):")
print("t-stat:", t_stat)
print("p-value:", p_val)


# ---------------------------
# SAVE RESULTS
# ---------------------------

df_results.to_csv("data/processed/fwd_kfold_results.csv", index=False)