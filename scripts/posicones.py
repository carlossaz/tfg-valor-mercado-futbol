import pandas as pd

df = pd.read_csv(
    "data/raw/2022-2023 Football Player Stats.csv",
    sep=";",
    encoding="cp1252"
)

df.columns = df.columns.str.strip()

print(sorted(df["Pos"].dropna().unique()))
print("\nTotal posiciones distintas:", df["Pos"].nunique())