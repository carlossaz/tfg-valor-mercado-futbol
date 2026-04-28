import pandas as pd

df = pd.read_csv("data/processed/master_sports_dataset_v2.csv")

print("Missing values:\n", df.isnull().sum())
print("\nSummary 90s:\n", df["90s"].describe())
print("\nSummary Age:\n", df["Age"].describe())