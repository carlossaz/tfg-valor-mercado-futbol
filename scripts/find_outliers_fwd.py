import pandas as pd
import numpy as np

# ---------------------------
# Load K-Fold results
# ---------------------------

df = pd.read_csv("data/processed/final_dataset_with_value.csv")

# ⚠️ IMPORTANTE:
# Necesitamos los residuos OOF que generaste antes
# así que asegúrate de guardar df_results en el script K-fold

# Si no lo hiciste, añade esto al final del script anterior:
# df_results.to_csv("data/processed/fwd_kfold_results.csv", index=False)

df = pd.read_csv("data/processed/fwd_kfold_results.csv")


# ---------------------------
# Summary
# ---------------------------

print("Total players:", len(df))


# ---------------------------
# Top undervalued (más negativos)
# ---------------------------

undervalued = df.sort_values("residual").head(15)

print("\n=== TOP 15 UNDERVALUED ===")
print(undervalued[[
    "Player", "league", "Age",
    "Goals_per90", "xg_per90",
    "value", "residual"
]])


# ---------------------------
# Top overvalued (más positivos)
# ---------------------------

overvalued = df.sort_values("residual", ascending=False).head(15)

print("\n=== TOP 15 OVERVALUED ===")
print(overvalued[[
    "Player", "league", "Age",
    "Goals_per90", "xg_per90",
    "value", "residual"
]])


# ---------------------------
# Threshold-based detection
# ---------------------------

std = df["residual"].std()

strong_under = df[df["residual"] < -1.5 * std]
strong_over = df[df["residual"] > 1.5 * std]

print("\nStrong undervalued:", len(strong_under))
print("Strong overvalued:", len(strong_over))