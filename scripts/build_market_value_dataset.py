import pandas as pd
import numpy as np
import unicodedata


# ---------------------------
# Helper
# ---------------------------

def clean_name(name):
    name = str(name)
    name = name.split(" (")[0]  # quitar (ID)
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    name = name.lower().strip()
    name = " ".join(name.split())
    return name


# ---------------------------
# Load datasets
# ---------------------------

sports = pd.read_csv("data/processed/master_sports_dataset_v2.csv")
profiles = pd.read_csv("data/raw/player_profiles.csv", low_memory=False)
market = pd.read_csv("data/raw/player_market_value.csv")


# ---------------------------
# Clean profiles
# ---------------------------

profiles["player_clean"] = profiles["player_name"].apply(clean_name)

profiles["birth_year"] = pd.to_datetime(
    profiles["date_of_birth"],
    errors="coerce"
).dt.year


profiles_clean = profiles[[
    "player_id",
    "player_clean",
    "birth_year"
]].copy()


# ---------------------------
# Prepare sports dataset
# ---------------------------

sports["birth_year_est"] = 2023 - sports["Age"]


# ---------------------------
# Merge on name
# ---------------------------

merged = sports.merge(
    profiles_clean,
    on="player_clean",
    how="left"
)


# ---------------------------
# Filter by birth year tolerance
# ---------------------------

merged = merged[
    (merged["birth_year"].notna()) &
    (abs(merged["birth_year"] - merged["birth_year_est"]) <= 1)
].copy()


print("After matching with birth year filter:")
print("Rows:", len(merged))


# ---------------------------
# Prepare market values
# ---------------------------

market["date"] = pd.to_datetime(market["date_unix"], errors="coerce")

cutoff = pd.Timestamp("2023-06-30")

market = market[market["date"] <= cutoff].copy()

# ordenar por fecha
market = market.sort_values(["player_id", "date"])

# tomar último valor antes del cutoff
market_latest = market.groupby("player_id").tail(1)

market_latest = market_latest[[
    "player_id",
    "value"
]].copy()


# ---------------------------
# Merge final value
# ---------------------------

final = merged.merge(
    market_latest,
    on="player_id",
    how="left"
)


# ---------------------------
# Remove players without value
# ---------------------------

final = final[final["value"].notna()].copy()


# ---------------------------
# Log transform
# ---------------------------

final = final[final["value"] > 0].copy()
final["log_value"] = np.log(final["value"])

final = final.sort_values("value", ascending=False).drop_duplicates("player_clean")
# ---------------------------
# Save
# ---------------------------

final.to_csv(
    "data/processed/final_dataset_with_value.csv",
    index=False
)

print("\nFinal dataset with market value created.")
print("Rows:", len(final))
print("Columns:", len(final.columns))
print("\nMissing values:\n", final.isnull().sum())