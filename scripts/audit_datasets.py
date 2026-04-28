import pandas as pd
import unicodedata


def clean_name(name):
    name = str(name)
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    name = name.lower().strip()
    name = " ".join(name.split())
    return name


# Cargar datasets
df_124 = pd.read_csv("data/raw/2022-2023 Football Player Stats.csv", sep=";", encoding="ISO-8859-1")
df_26 = pd.read_csv("data/raw/player_stats.csv", encoding="Windows-1252")

# Limpiar nombres de columnas
df_124.columns = df_124.columns.str.strip()
df_26.columns = df_26.columns.str.strip()

print("Rows dataset 124:", len(df_124))
print("Rows dataset 26:", len(df_26))

print("\nColumns 124:")
print(df_124.columns.tolist())
print("\nColumns 26:")
print(df_26.columns.tolist())


# Normalizar nombres
df_124["player_clean"] = df_124["Player"].apply(clean_name)
df_26["player_clean"] = df_26["Player name"].apply(clean_name)

# Comparar jugadores únicos
players_124 = set(df_124["player_clean"])
players_26 = set(df_26["player_clean"])

print("\nUnique players 124:", len(players_124))
print("Unique players 26:", len(players_26))

common = players_124.intersection(players_26)
only_124 = players_124 - players_26
only_26 = players_26 - players_124

print("\nCommon players:", len(common))
print("Only in 124:", len(only_124))
print("Only in 26:", len(only_26))

print("\nSample only in 124:", list(only_124)[:10])
print("\nSample only in 26:", list(only_26)[:10])

print("\nComp 124:", df_124["Comp"].unique())
print("\nComp 26:", df_26["Compition"].unique())

dup = df_124.groupby("Player")["Squad"].nunique()
winter_transfers = dup[dup > 1]

print("Players with multiple teams:", len(winter_transfers))
print(winter_transfers.head(10))


