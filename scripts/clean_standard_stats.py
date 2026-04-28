import pandas as pd
import unicodedata
from pathlib import Path


RAW_PATH = Path("data/raw")
PROCESSED_PATH = Path("data/processed")
PROCESSED_PATH.mkdir(parents=True, exist_ok=True)


def normalize_columns(df):
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("+", "_plus_", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace(".", "", regex=False)
    )
    return df


def remove_accents(text):
    if isinstance(text, str):
        text = unicodedata.normalize("NFKD", text)
        text = "".join(c for c in text if not unicodedata.combining(c))
    return text


def clean_player_name(name):
    name = remove_accents(name)
    name = name.lower().strip()
    name = " ".join(name.split())
    return name


def clean_standard_csv(file_name, league_name):
    file_path = RAW_PATH / file_name

    print(f"Cleaning {file_name}...")

    df = pd.read_csv(file_path, sep=";", header=1)

    df = normalize_columns(df)

    # Eliminar columnas innecesarias
    drop_cols = ["born", "matches"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Limpiar columna min
    if "min" in df.columns:
        df["min"] = df["min"].astype(str).str.replace(",", "", regex=False)
        df["min"] = pd.to_numeric(df["min"], errors="coerce")

    # Renombrar columnas per90 (.1)
    rename_dict = {}
    for col in df.columns:
        if col.endswith("1"):
            rename_dict[col] = col[:-1] + "_per90"

    df = df.rename(columns=rename_dict)

    # Eliminar totales redundantes
    total_cols = ["gls", "ast", "g_plus_a", "g_pk", "pk", "pkatt"]
    df = df.drop(columns=[c for c in total_cols if c in df.columns])

    # Convertir numéricas
    for col in df.columns:
        if col not in ["player", "nation", "pos", "squad"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Crear player_clean
    df["player_clean"] = df["player"].apply(clean_player_name)

    # Añadir liga
    df["league"] = league_name

    df = df.reset_index(drop=True)

    return df


def main():
    df = clean_standard_csv("premier.csv", "EPL")

    output_file = PROCESSED_PATH / "premier_standard_clean.csv"
    df.to_csv(output_file, index=False)

    print(f"Saved to {output_file}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")


if __name__ == "__main__":
    main()
