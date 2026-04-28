import pandas as pd
import unicodedata


# ---------------------------
# Helper functions
# ---------------------------

def clean_name(name):
    name = str(name)
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    name = name.lower().strip()
    name = " ".join(name.split())
    return name


def map_role(pos):
    if pd.isna(pos):
        return None

    pos = pos.strip()

    if pos == "GK":
        return "GK"

    elif pos in ["DF", "DFFW", "DFMF"]:
        return "DEF"

    elif pos in ["MF", "MFDF", "MFFW"]:
        return "MID"

    elif pos in ["FW", "FWDF", "FWMF"]:
        return "FWD"

    else:
        return None


# ---------------------------
# Load datasets
# ---------------------------

df_124 = pd.read_csv(
    "data/raw/2022-2023 Football Player Stats.csv",
    sep=";",
    encoding="cp1252"
)

df_26 = pd.read_csv(
    "data/raw/player_stats.csv",
    encoding="latin1"
)

# Clean column names
df_124.columns = df_124.columns.str.strip()
df_26.columns = df_26.columns.str.strip()

# ---------------------------
# Clean 124 dataset
# ---------------------------

df_124["player_clean"] = df_124["Player"].apply(clean_name)
df_124["league"] = df_124["Comp"].str.strip()
df_124["team"] = df_124["Squad"].str.strip()
df_124["role"] = df_124["Pos"].apply(map_role)

# Keep only needed columns
cols_124 = [
    "player_clean",
    "Player",
    "Age",
    "Min",
    "90s",
    "Goals",
    "Assists",
    "Shots",
    "SoT",
    "PasTotCmp%",
    "PasProg",
    "Carries",
    "CarProg",
    "Tkl",
    "Int",
    "AerWon%",
    "league",
    "team",
    "role"
]

df_124 = df_124[cols_124].copy()

# ---------------------------
# Clean 26 dataset (xG/xA)
# ---------------------------

df_26["player_clean"] = df_26["Player name"].apply(clean_name)
df_26["league"] = df_26["Compition"].str.strip()
df_26["team"] = df_26["Squad"].str.strip()

cols_26 = [
    "player_clean",
    "Expected Goal",
    "Non-penalty Expected Goal",
    "Expected Assisted Goal",
    "league",
    "team"
]

df_26 = df_26[cols_26].copy()

df_26 = df_26.rename(columns={
    "Expected Goal": "xg",
    "Non-penalty Expected Goal": "npxg",
    "Expected Assisted Goal": "xa"
})

# ---------------------------
# Merge
# ---------------------------

df_master = df_124.merge(
    df_26,
    on=["player_clean", "league", "team"],
    how="inner"
)

# ---------------------------
# Filter minimum minutes
# ---------------------------

df_master = df_master[df_master["90s"] >= 5]

# ---------------------------
# Save
# ---------------------------

df_master.to_csv("data/processed/master_sports_dataset.csv", index=False)

print("Master dataset created.")
print("Rows:", len(df_master))
print("Columns:", len(df_master.columns))
print("Roles distribution:")
print(df_master["role"].value_counts())