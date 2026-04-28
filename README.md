# Detección de Jugadores Infravalorados mediante IA

### Análisis Estadístico y Modelado Predictivo del Valor de Mercado en el Fútbol Europeo

---

## Descripción

Este Trabajo de Fin de Grado (TFG) tiene como objetivo identificar jugadores de fútbol potencialmente infravalorados mediante técnicas de **Machine Learning** y análisis estadístico.

Se construye un modelo predictivo capaz de estimar el valor de mercado de los jugadores a partir de variables de rendimiento, edad, posición y contexto competitivo, comparando posteriormente estas estimaciones con el valor real de mercado para detectar ineficiencias.

---

## Objetivos

* Estimar el valor de mercado de jugadores de fútbol profesional
* Detectar jugadores infravalorados mediante residuos del modelo
* Analizar qué variables influyen en el valor de mercado
* Aplicar técnicas de regularización para mejorar la generalización

---

## Metodología

El enfoque del proyecto se basa en:

* Preprocesamiento y limpieza de datos
* Ingeniería de características (feature engineering)
* Modelado mediante regresión lineal regularizada
* Evaluación con métricas de error (MAE, RMSE, R²)

El modelo principal utilizado es:

* Regresión Ridge (regularización L2)

---

## Dataset

El dataset utilizado incluye información de jugadores de fútbol europeo, con variables como:

* Edad
* Posición
* Estadísticas de rendimiento
* Minutos jugados
* Competición

**Nota:**
Los datos no se incluyen en este repositorio por restricciones de uso.
Se recomienda utilizar fuentes públicas como Transfermarkt u otras bases de datos deportivas.

---

## Resultados

El modelo permite:

* Estimar valores de mercado con un error razonable
* Detectar jugadores con alto potencial infravalorado
* Analizar patrones en el mercado de fichajes

Ejemplos de jugadores detectados como infravalorados se incluyen en el análisis del proyecto.

---

## Estructura del proyecto

```
tfg/
│
├── memoria/           # Documento final del TFG
├── src/               # Código fuente
├── notebooks/         # Análisis exploratorio
├── data/              # (no incluido)
├── README.md
└── requirements.txt
```

---

## Tecnologías utilizadas

* Python
* pandas
* numpy
* scikit-learn
* matplotlib / seaborn

---

## Cómo ejecutar el proyecto

1. Clonar el repositorio:

```bash
git clone https://github.com/carlossaz/tfg-valor-mercado-futbol.git
```

2. Instalar dependencias:

```bash
pip install -r requirements.txt
```

3. Ejecutar notebooks o scripts en la carpeta `src/`

---

## Conclusiones

Este trabajo demuestra que es posible identificar ineficiencias en el mercado del fútbol mediante técnicas de análisis de datos, proporcionando una herramienta útil para scouting y toma de decisiones en clubes.

---

## Autor

Trabajo realizado por Carlos Sánchez como Trabajo de Fin de Grado.

---

## Licencia

Este proyecto se distribuye con fines académicos.
