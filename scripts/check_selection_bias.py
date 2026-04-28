import pandas as pd
from scipy import stats

# ---------------------------
# Load datasets
# ---------------------------

original = pd.read_csv("data/processed/master_sports_dataset_v2.csv")
final = pd.read_csv("data/processed/final_dataset_with_value.csv")

# ---------------------------
# Identify lost players
# ---------------------------

lost = original[~original["player_clean"].isin(final["player_clean"])].copy()

print("Original size:", len(original))
print("Final size:", len(final))
print("Lost players:", len(lost))

# ---------------------------
# Compare basic distributions
# ---------------------------

def compare_numeric(var):
    print(f"\n=== {var} ===")
    print("Original mean:", original[var].mean())
    print("Final mean:", final[var].mean())
    print("Lost mean:", lost[var].mean())
    
    t_stat, p_val = stats.ttest_ind(final[var], lost[var], equal_var=False)
    print("T-test final vs lost p-value:", p_val)


numeric_vars = ["Age", "90s", "Goals_per90", "xg_per90"]

for var in numeric_vars:
    compare_numeric(var)


# ---------------------------
# League distribution
# ---------------------------

print("\nLeague distribution (Original):")
print(original["league"].value_counts(normalize=True))

print("\nLeague distribution (Final):")
print(final["league"].value_counts(normalize=True))

print("\nLeague distribution (Lost):")
print(lost["league"].value_counts(normalize=True))


# ---------------------------
# Role distribution
# ---------------------------

print("\nRole distribution (Original):")
print(original["role"].value_counts(normalize=True))

print("\nRole distribution (Final):")
print(final["role"].value_counts(normalize=True))

print("\nRole distribution (Lost):")
print(lost["role"].value_counts(normalize=True))