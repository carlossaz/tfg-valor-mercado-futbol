# =========================================
# 1. IMPORTS Y CONFIGURACIÓN
# =========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score

sns.set_theme(style="whitegrid", context="notebook")

plt.rcParams["figure.figsize"] = (8,5)
plt.rcParams["font.size"] = 11


# =========================================
# 2. CARGA DE DATOS
# =========================================

# Resultados OOF
def_df = pd.read_csv("data/processed/def_kfold_results.csv")
mid_df = pd.read_csv("data/processed/mid_kfold_results.csv")
fwd_df = pd.read_csv("data/processed/fwd_kfold_results.csv")

# Métricas K-Fold
def_metrics = pd.read_csv("data/processed/def_kfold_metrics.csv")
mid_metrics = pd.read_csv("data/processed/mid_kfold_metrics.csv")
fwd_metrics = pd.read_csv("data/processed/fwd_kfold_metrics.csv")

# Añadir posición
def_df["Position"] = "DEF"
mid_df["Position"] = "MID"
fwd_df["Position"] = "FWD"

df = pd.concat([def_df, mid_df, fwd_df], ignore_index=True)


# =========================================
# 3. VALIDACIÓN DE COLUMNAS
# =========================================

required_cols = ["log_value", "pred_log_value", "residual", "league", "Age", "Player"]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Falta la columna: {col}")


# =========================================
# 4. PALETA DE COLORES
# =========================================

palette = {
    "DEF": "#2ca25f",
    "MID": "#3182bd",
    "FWD": "#de2d26"
}


# =========================================
# 5. DISTRIBUCIÓN DE LA MUESTRA
# =========================================

plt.figure()

ax = sns.countplot(
    data=df,
    x="Position",
    hue="Position",
    palette=palette,
    legend=False
)

plt.title(f"Distribución de la muestra por posición (n = {len(df)})", pad=15)
plt.xlabel("")
plt.ylabel("Número de jugadores")

for p in ax.patches:
    height = p.get_height()
    ax.annotate(
        f'{int(height)}',
        (p.get_x() + p.get_width() / 2, height),
        ha='center',
        va='bottom'
    )

ax.set_ylim(0, max([p.get_height() for p in ax.patches]) * 1.1)

sns.despine()
plt.tight_layout()
plt.savefig("fig_1_sample_distribution.png", dpi=300)
plt.show()


# =========================================
# 6. R² POR POSICIÓN
# =========================================

positions = ["DEF", "MID", "FWD"]

r2_means = [
    def_metrics["r2"].mean(),
    mid_metrics["r2"].mean(),
    fwd_metrics["r2"].mean()
]

r2_std = [
    def_metrics["r2"].std(),
    mid_metrics["r2"].std(),
    fwd_metrics["r2"].std()
]

colors = [palette[p] for p in positions]

plt.figure(figsize=(8,5))

plt.barh(
    positions,
    r2_means,
    xerr=r2_std,
    color=colors,
    alpha=0.9
)

plt.axvline(0.5, linestyle="--", color="orange", linewidth=1.5)

for i, mean in enumerate(r2_means):
    plt.text(mean + 0.015, i, f"{mean:.2f}", va="center")

plt.xlabel("R² (K-Fold 5 folds)")
plt.title("Capacidad predictiva del modelo por posición")

sns.despine()
plt.xlim(0, 1)

plt.tight_layout()
plt.savefig("fig_2_r2_by_position.png", dpi=300)
plt.show()


# =========================================
# 7. SCATTER REAL vs PREDICHO
# =========================================

plt.figure()

sns.scatterplot(
    data=df,
    x="log_value",
    y="pred_log_value",
    hue="Position",
    palette=palette,
    alpha=0.6
)

min_val = df["log_value"].min()
max_val = df["log_value"].max()

plt.plot([min_val, max_val], [min_val, max_val],
         linestyle="--", color="black")

plt.title("Valor real vs predicho (log)")
plt.xlabel("log(valor real)")
plt.ylabel("log(valor predicho)")

plt.tight_layout()
plt.savefig("fig_3_pred_vs_real.png", dpi=300)
plt.show()


# =========================================
# 8. DISTRIBUCIÓN DE RESIDUALES
# =========================================

plt.figure()

sns.histplot(
    data=df,
    x="residual",
    hue="Position",
    bins=30,
    kde=True,
    palette=palette
)

plt.title("Distribución de residuales")
plt.xlabel("Residual")

plt.tight_layout()
plt.savefig("fig_4_residual_distribution.png", dpi=300)
plt.show()


# =========================================
# 9. BOXPLOT RESIDUALES POR LIGA
# =========================================

plt.figure()

sns.boxplot(
    data=df,
    x="league",
    y="residual",
    hue="Position",
    palette=palette
)

plt.title("Residuales por liga")
plt.xlabel("Liga")
plt.ylabel("Residual")

plt.legend(title="Posición")
plt.tight_layout()
plt.savefig("fig_5_residuals_by_league.png", dpi=300)
plt.show()


# =========================================
# 10. RESIDUALES vs EDAD
# =========================================

plt.figure()

sns.scatterplot(
    data=df,
    x="Age",
    y="residual",
    hue="Position",
    palette=palette,
    alpha=0.6
)

plt.axhline(0, linestyle="--", color="black")
plt.title("Residual vs Edad")
plt.xlabel("Edad")
plt.ylabel("Residual")

plt.tight_layout()
plt.savefig("fig_6_residual_vs_age.png", dpi=300)
plt.show()


# =========================================
# 11. RESIDUALES vs VALOR
# =========================================

plt.figure()

sns.scatterplot(
    data=df,
    x="log_value",
    y="residual",
    hue="Position",
    palette=palette,
    alpha=0.6
)

plt.axhline(0, linestyle="--", color="black")
plt.title("Residual vs log(valor)")
plt.xlabel("log(valor)")
plt.ylabel("Residual")

plt.tight_layout()
plt.savefig("fig_7_residual_vs_value.png", dpi=300)
plt.show()


# =========================================
# 12. TOP OUTLIERS
# =========================================

top_under = df.nsmallest(10, "residual")
top_over = df.nlargest(10, "residual")

fig, ax = plt.subplots(1, 2, figsize=(14,5))

sns.barplot(
    data=top_under,
    x="residual",
    y="Player",
    hue="Position",
    palette=palette,
    ax=ax[0]
)
ax[0].set_title("Top infravalorados")

sns.barplot(
    data=top_over,
    x="residual",
    y="Player",
    hue="Position",
    palette=palette,
    ax=ax[1]
)
ax[1].set_title("Top sobrevalorados")

plt.tight_layout()
plt.savefig("fig_8_outliers.png", dpi=300)
plt.show()