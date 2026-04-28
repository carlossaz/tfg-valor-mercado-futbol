import pandas as pd

# ---------------------------
# Load results
# ---------------------------

df = pd.read_csv("data/processed/mid_kfold_results.csv")

print("Total players:", len(df))


# ---------------------------
# Top undervalued
# ---------------------------

undervalued = df.sort_values("residual").head(15)

print("\n=== TOP 15 UNDERVALUED ===")
print(undervalued[[
    "Player", "league", "Age",
    "Goals_per90", "xg_per90",
    "PasProg_per90", "xa_per90",
    "value", "residual"
]])


# ---------------------------
# Top overvalued
# ---------------------------

overvalued = df.sort_values("residual", ascending=False).head(15)

print("\n=== TOP 15 OVERVALUED ===")
print(overvalued[[
    "Player", "league", "Age",
    "Goals_per90", "xg_per90",
    "PasProg_per90", "xa_per90",
    "value", "residual"
]])


# ---------------------------
# Threshold-based
# ---------------------------

std = df["residual"].std()

strong_under = df[df["residual"] < -1.5 * std]
strong_over = df[df["residual"] > 1.5 * std]

print("\nStrong undervalued:", len(strong_under))
print("Strong overvalued:", len(strong_over))