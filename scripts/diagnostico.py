import chardet

file_path = "data/raw/player_stats.csv"

with open(file_path, "rb") as f:
    raw_data = f.read(100000)  # leer primeros 100kb

result = chardet.detect(raw_data)
print(result)
