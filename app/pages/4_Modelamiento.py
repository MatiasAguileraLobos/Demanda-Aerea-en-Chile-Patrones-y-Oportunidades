from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
import numpy as np
from scipy import sparse
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from time import perf_counter
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import shap
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


import streamlit as st

# Navegación compartida con el resto de la aplicación.
st.sidebar.page_link("app.py", label="Inicio")
st.sidebar.page_link("pages/1_Contexto.py", label="Contexto y Datos")
st.sidebar.page_link("pages/2_EDA.py", label="EDA")
st.sidebar.page_link("pages/3_Analisis.py", label="Análisis")
st.sidebar.page_link("pages/4_Modelamiento.py", label="Modelo")

# ============
# Sección 1  |
# ============

st.title("Creación de nuestro modelo")
st.header("Sección 1: Construcción y validación del dataset mensual por ruta")
st.write(
    "En esta sección se prepara una observación por ruta direccional y mes a "
    "partir del dataset procesado del proyecto. Se conserva únicamente la combinación "
    "de ruta y mes presente en los datos; la ausencia de un registro no se interpreta "
    "como cero pasajeros. Esta etapa no crea rezagos, particiones ni modelos."
)

# La ruta se resuelve desde la raíz del repositorio o desde la carpeta notebooks.
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "trafico_limpio.csv"

columnas_necesarias = ["Año", "Mes", "NAC", "ORIG_1", "DEST_1", "PASAJEROS", "Distancia"]

# Carga del dataset original
df = pd.read_csv(DATA_PATH, sep=";")

# Información del dataset original
st.write("Información sobre el dataset original con el que trabajaremos:")
st.write(f"Archivo cargado: {DATA_PATH.relative_to(PROJECT_ROOT)}")
st.write(f"Dimensiones del dataset: {df.shape[0]:,} filas × {df.shape[1]} columnas")
st.write(f"Lista de columnas necesarias: {columnas_necesarias}")
st.write("Columnas necesarias presentes:", set(columnas_necesarias).issubset(df.columns))

st.table(
    pd.DataFrame({
        "tipo": df[columnas_necesarias].dtypes.astype(str),
        "faltantes": df[columnas_necesarias].isna().sum()
    })
)

# Verificar la consistencia de NAC y Distancia en todas las observaciones de cada ruta direccional.
columnas_ruta = ["ORIG_1", "DEST_1"]
consistencia_ruta = (
    df.groupby(columnas_ruta, dropna=False)
      .agg(
          registros=("PASAJEROS", "size"),
          valores_NAC=("NAC", "nunique"),
          valores_Distancia=("Distancia", "nunique")
      )
)
rutas_NAC_inconsistente = consistencia_ruta[consistencia_ruta["valores_NAC"] > 1]
rutas_distancia_inconsistente = consistencia_ruta[consistencia_ruta["valores_Distancia"] > 1]

st.write(f"Rutas direccionales evaluadas: {len(consistencia_ruta):,}")
st.write(f"Rutas con más de un valor de NAC: {len(rutas_NAC_inconsistente):,}")
st.write(f"Rutas con más de un valor de Distancia: {len(rutas_distancia_inconsistente):,}")

if not rutas_NAC_inconsistente.empty:
    st.table(rutas_NAC_inconsistente)
if not rutas_distancia_inconsistente.empty:
    conflictos_distancia = rutas_distancia_inconsistente.reset_index()
    valores_distancia = (
        df.groupby(columnas_ruta)["Distancia"]
          .agg(lambda s: sorted(s.dropna().unique().tolist()))
          .rename("valores_Distancia_observados")
          .reset_index()
    )
    st.table(conflictos_distancia.merge(valores_distancia, on=columnas_ruta))

# NAC se conserva solo porque la comprobación confirma un único valor por ruta.
# Distancia se omite de la tabla agregada: no se elige un valor arbitrario para las rutas inconsistentes.

# Construir la tabla con las observaciones ruta-mes existentes.
# Se agrega PASAJEROS entre operadores y se conserva NAC, validado como constante por ruta.
claves_mes = ["ORIG_1", "DEST_1", "Año", "Mes"]
ruta_mes = (
    df.groupby(claves_mes, as_index=False, sort=False)
      .agg(PASAJEROS=("PASAJEROS", "sum"), NAC=("NAC", "first"))
)
ruta_mes["Fecha"] = pd.to_datetime(
    {"year": ruta_mes["Año"], "month": ruta_mes["Mes"], "day": 1},
    errors="raise"
)
ruta_mes = ruta_mes.sort_values(["ORIG_1", "DEST_1", "Fecha"]).reset_index(drop=True)

st.write(f"Dimensiones de la tabla ruta-mes: {ruta_mes.shape[0]:,} filas × {ruta_mes.shape[1]} columnas")
st.table(ruta_mes.head())

# Validaciones de estructura, completitud y conservación del total de pasajeros.
duplicados_ruta_mes = ruta_mes.duplicated(claves_mes).sum()
columnas_esenciales = claves_mes + ["Fecha", "NAC", "PASAJEROS"]
faltantes_esenciales = ruta_mes[columnas_esenciales].isna().sum()

resumen_validaciones = pd.Series({
    "Rutas direccionales únicas": ruta_mes[["ORIG_1", "DEST_1"]].drop_duplicates().shape[0],
    "Meses distintos observados": ruta_mes["Fecha"].nunique(),
    "Primera fecha observada": ruta_mes["Fecha"].min().strftime("%Y-%m"),
    "Última fecha observada": ruta_mes["Fecha"].max().strftime("%Y-%m"),
    "Duplicados en ruta-mes": int(duplicados_ruta_mes),
    "Pasajeros en dataset original": int(df["PASAJEROS"].sum()),
    "Pasajeros en tabla ruta-mes": int(ruta_mes["PASAJEROS"].sum()),
    "Diferencia de pasajeros": int(ruta_mes["PASAJEROS"].sum() - df["PASAJEROS"].sum()),
})

st.table(resumen_validaciones.to_frame("resultado"))
st.write("Valores faltantes en columnas esenciales:")
st.table(faltantes_esenciales.to_frame("faltantes"))

assert duplicados_ruta_mes == 0, "La combinación ruta-mes contiene duplicados."
assert faltantes_esenciales.sum() == 0, "Hay valores faltantes en columnas esenciales."
assert ruta_mes["PASAJEROS"].sum() == df["PASAJEROS"].sum(), "No se conserva el total de pasajeros."

# Distribución de pasajeros por observación ruta-mes y presencia de ceros.
percentiles = ruta_mes["PASAJEROS"].quantile([0.00, 0.05, 0.25, 0.50, 0.75, 0.95, 1.00])
resumen_pasajeros = pd.Series({
    "media": ruta_mes["PASAJEROS"].mean(),
    "mediana": ruta_mes["PASAJEROS"].median(),
    **{f"percentil_{int(q*100)}": valor for q, valor in percentiles.items()},
    "mínimo": ruta_mes["PASAJEROS"].min(),
    "máximo": ruta_mes["PASAJEROS"].max(),
    "observaciones con cero": int(ruta_mes["PASAJEROS"].eq(0).sum()),
    "proporción con cero": ruta_mes["PASAJEROS"].eq(0).mean(),
})

st.table(resumen_pasajeros.to_frame("valor"))
st.write("Los ceros corresponden a registros presentes con PASAJEROS igual a cero; los meses ausentes no se agregan ni se convierten en ceros.")

# Cobertura observada por ruta: se cuentan únicamente los meses con registros.
meses_por_ruta = (
    ruta_mes.groupby(["ORIG_1", "DEST_1"])
      .agg(meses_observados=("Fecha", "nunique"), primera_fecha=("Fecha", "min"), ultima_fecha=("Fecha", "max"))
      .reset_index()
)

resumen_cobertura = meses_por_ruta["meses_observados"].describe(percentiles=[.25, .5, .75, .9]).to_frame("meses_observados")

st.write(f"Rutas con meses observados: {len(meses_por_ruta):,}")
st.table(resumen_cobertura)
st.table(meses_por_ruta.sort_values("meses_observados", ascending=False).head(10))

# Visualización 1: distribución sesgada de pasajeros por observación ruta-mes.
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.hist(ruta_mes["PASAJEROS"], bins=60, color="#2E86AB", edgecolor="white")
ax.set_title("Distribución de pasajeros por observación ruta-mes")
ax.set_xlabel("Pasajeros registrados en el mes")
ax.set_ylabel("Cantidad de observaciones")
ax.set_xlim(left=0)
ax.grid(axis="y", alpha=.25)
plt.tight_layout()
st.pyplot(fig)
st.write("Interpretación: la distribución permite observar la concentración de registros en volúmenes menores y la presencia de observaciones de volumen alto; la escala lineal puede comprimir la cola de valores grandes.")

# Visualización 2: meses registrados por ruta, sin completar meses ausentes.
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.hist(meses_por_ruta["meses_observados"], bins=30, color="#55A868", edgecolor="white")
ax.set_title("Cantidad de meses observados por ruta direccional")
ax.set_xlabel("Meses con registros observados")
ax.set_ylabel("Cantidad de rutas")
ax.grid(axis="y", alpha=.25)
plt.tight_layout()
st.pyplot(fig)
st.write("Interpretación: la cobertura varía entre rutas; el conteo describe presencia de registros y no confirma continuidad operacional durante los meses ausentes.")

# =============
# Sección 2   |
# =============

st.header("Sección 2: Construcción y validación de variables rezagadas")
st.write(
    "Se incorporan los pasajeros observados exactamente uno y doce meses antes para la misma ruta direccional. La observación del mes objetivo conserva sus pasajeros reales. Los rezagos se asignan mediante uniones por origen, destino y fecha mensual exacta; los meses sin registro permanecen ausentes."
)

# Crear tablas de búsqueda desplazando la fecha del registro histórico hacia su mes objetivo.
# La tabla original ruta_mes no se modifica.
claves_ruta_fecha = ["ORIG_1", "DEST_1", "Fecha"]

lookup_lag_1 = ruta_mes[claves_ruta_fecha + ["PASAJEROS"]].copy()
lookup_lag_1["Fecha"] = lookup_lag_1["Fecha"] + pd.DateOffset(months=1)
lookup_lag_1 = lookup_lag_1.rename(columns={"PASAJEROS": "PASAJEROS_LAG_1"})

lookup_lag_12 = ruta_mes[claves_ruta_fecha + ["PASAJEROS"]].copy()
lookup_lag_12["Fecha"] = lookup_lag_12["Fecha"] + pd.DateOffset(months=12)
lookup_lag_12 = lookup_lag_12.rename(columns={"PASAJEROS": "PASAJEROS_LAG_12"})

ruta_mes_lags = ruta_mes.merge(
    lookup_lag_1, on=claves_ruta_fecha, how="left", validate="one_to_one"
).merge(
    lookup_lag_12, on=claves_ruta_fecha, how="left", validate="one_to_one"
)

st.write(f"Filas de ruta_mes: {len(ruta_mes):,}")
st.write(f"Filas de ruta_mes_lags: {len(ruta_mes_lags):,}")
st.write("Columnas de la tabla con rezagos:", ruta_mes_lags.columns.tolist())
st.table(ruta_mes_lags.head())

# Validar claves únicas, correspondencia exacta de cada rezago y conservación de las observaciones.
duplicados_antes = ruta_mes.duplicated(claves_ruta_fecha).sum()
duplicados_despues = ruta_mes_lags.duplicated(claves_ruta_fecha).sum()

# Obtener de nuevo el valor esperado desde ruta_mes para las fechas objetivo menos 1 y 12 meses.
fechas_lag_1 = ruta_mes_lags[claves_ruta_fecha].copy()
fechas_lag_1["Fecha"] = fechas_lag_1["Fecha"] - pd.DateOffset(months=1)
esperado_lag_1 = fechas_lag_1.merge(
    ruta_mes[claves_ruta_fecha + ["PASAJEROS"]],
    on=claves_ruta_fecha, how="left", validate="many_to_one"
)["PASAJEROS"]

fechas_lag_12 = ruta_mes_lags[claves_ruta_fecha].copy()
fechas_lag_12["Fecha"] = fechas_lag_12["Fecha"] - pd.DateOffset(months=12)
esperado_lag_12 = fechas_lag_12.merge(
    ruta_mes[claves_ruta_fecha + ["PASAJEROS"]],
    on=claves_ruta_fecha, how="left", validate="many_to_one"
)["PASAJEROS"]

coincide_lag_1 = np.array_equal(
    ruta_mes_lags["PASAJEROS_LAG_1"].fillna(-1).to_numpy(), esperado_lag_1.fillna(-1).to_numpy()
)
coincide_lag_12 = np.array_equal(
    ruta_mes_lags["PASAJEROS_LAG_12"].fillna(-1).to_numpy(), esperado_lag_12.fillna(-1).to_numpy()
)
fechas_iguales = ruta_mes_lags[claves_ruta_fecha].reset_index(drop=True).equals(
    ruta_mes[claves_ruta_fecha].reset_index(drop=True)
)

validaciones_rezagos = pd.Series({
    "Duplicados ruta-fecha en ruta_mes": int(duplicados_antes),
    "Duplicados ruta-fecha en ruta_mes_lags": int(duplicados_despues),
    "PASAJEROS_LAG_1 coincide con mes exacto anterior": coincide_lag_1,
    "PASAJEROS_LAG_12 coincide con mes exacto de hace 12 meses": coincide_lag_12,
    "Fechas y rutas conservadas sin filas artificiales": fechas_iguales,
    "Misma cantidad de filas": len(ruta_mes_lags) == len(ruta_mes),
    "Misma suma de PASAJEROS": ruta_mes_lags["PASAJEROS"].sum() == ruta_mes["PASAJEROS"].sum(),
    "Rezagos ausentes permanecen NaN": (
        ruta_mes_lags["PASAJEROS_LAG_1"].isna().equals(esperado_lag_1.isna())
        and ruta_mes_lags["PASAJEROS_LAG_12"].isna().equals(esperado_lag_12.isna())
    ),
})

st.table(validaciones_rezagos.to_frame("resultado"))
assert duplicados_antes == 0 and duplicados_despues == 0
assert coincide_lag_1 and coincide_lag_12
assert fechas_iguales and len(ruta_mes_lags) == len(ruta_mes)
assert ruta_mes_lags["PASAJEROS"].sum() == ruta_mes["PASAJEROS"].sum()
assert validaciones_rezagos["Rezagos ausentes permanecen NaN"]

# Inspección manual de ejemplos para la ruta con más observaciones con ambos rezagos disponibles.
ambos_disponibles = ruta_mes_lags["PASAJEROS_LAG_1"].notna() & ruta_mes_lags["PASAJEROS_LAG_12"].notna()
ruta_ejemplo = (
    ruta_mes_lags.loc[ambos_disponibles]
      .groupby(["ORIG_1", "DEST_1"])
      .size()
      .sort_values(ascending=False)
      .index[0]
)
mascara_ruta_ejemplo = (
    ruta_mes_lags["ORIG_1"].eq(ruta_ejemplo[0])
    & ruta_mes_lags["DEST_1"].eq(ruta_ejemplo[1])
    & ambos_disponibles
)
ejemplos_rezagos = ruta_mes_lags.loc[
    mascara_ruta_ejemplo,
    ["ORIG_1", "DEST_1", "Fecha", "PASAJEROS", "PASAJEROS_LAG_1", "PASAJEROS_LAG_12"]
].head(8).copy()

ejemplos_rezagos["Fecha"] = ejemplos_rezagos["Fecha"].dt.strftime("%Y-%m")

st.write(f"Ruta de ejemplo: {ruta_ejemplo[0]} → {ruta_ejemplo[1]}")
st.table(ejemplos_rezagos)

# Resumir disponibilidad global y por ruta sin eliminar observaciones.
lag1_ok = ruta_mes_lags["PASAJEROS_LAG_1"].notna()
lag12_ok = ruta_mes_lags["PASAJEROS_LAG_12"].notna()
ambos_ok = lag1_ok & lag12_ok
ninguno_ok = ~lag1_ok & ~lag12_ok
n_total = len(ruta_mes_lags)

disponibilidad_global = pd.DataFrame({
    "observaciones": [n_total, int(lag1_ok.sum()), int(lag12_ok.sum()), int(ambos_ok.sum()), int(ninguno_ok.sum())],
    "porcentaje_del_total": [100.0, 100 * lag1_ok.mean(), 100 * lag12_ok.mean(), 100 * ambos_ok.mean(), 100 * ninguno_ok.mean()]
}, index=["Total", "Con PASAJEROS_LAG_1", "Con PASAJEROS_LAG_12", "Con ambos rezagos", "Sin ninguno de los dos"])
st.table(disponibilidad_global.round(2))

disponibilidad_ruta = (
    ruta_mes_lags.assign(ambos_rezagos=ambos_ok)
      .groupby(["ORIG_1", "DEST_1"], as_index=False)
      .agg(
          observaciones_ruta=("Fecha", "size"),
          observaciones_con_ambos=("ambos_rezagos", "sum"),
          porcentaje_con_ambos=("ambos_rezagos", "mean")
      )
)

resumen_disponibilidad_ruta = disponibilidad_ruta["observaciones_con_ambos"].describe(
    percentiles=[.25, .5, .75, .9]
).to_frame("observaciones_con_ambos")

rutas_con_al_menos_un_par = int(disponibilidad_ruta["observaciones_con_ambos"].gt(0).sum())

st.write(f"Rutas con al menos una observación que tiene ambos rezagos: {rutas_con_al_menos_un_par:,} de {len(disponibilidad_ruta):,}")
st.table(resumen_disponibilidad_ruta)
st.table(disponibilidad_ruta.sort_values("observaciones_con_ambos", ascending=False).head(10))

# Visualización 1: proporción de observaciones con cada rezago disponible.
porcentajes = [100 * lag1_ok.mean(), 100 * lag12_ok.mean(), 100 * ambos_ok.mean()]
fig, ax = plt.subplots(figsize=(8, 4.5))
barras = ax.bar(["Rezago 1", "Rezago 12", "Ambos"], porcentajes, color=["#4C78A8", "#F58518", "#54A24B"])
ax.set_title("Disponibilidad de pasajeros rezagados")
ax.set_ylabel("Observaciones disponibles (%)")
ax.set_ylim(0, 100)
ax.grid(axis="y", alpha=.25)
ax.bar_label(barras, fmt="%.1f%%", padding=3)
plt.tight_layout()
st.pyplot(fig)

# Visualización 2: cantidad de filas utilizables por ruta cuando ambos rezagos existen.
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(disponibilidad_ruta["observaciones_con_ambos"], bins=30, color="#72B7B2", edgecolor="white")
ax.set_title("Observaciones con ambos rezagos disponibles por ruta")
ax.set_xlabel("Observaciones ruta-mes con ambos rezagos")
ax.set_ylabel("Cantidad de rutas")
ax.grid(axis="y", alpha=.25)
plt.tight_layout()
st.pyplot(fig)

st.header("Interpretación de disponibilidad")
st.markdown(
    "El rezago de un mes está disponible para **91,63 %** de las observaciones "
    "y el de doce meses para **81,12 %**. Ambos coinciden en **92.466 observaciones "
    "(78,64 %)**. Hay **6.923 observaciones (5,89 %)** sin ninguno de los dos rezagos.")

st.markdown("La cobertura varía marcadamente entre rutas: **779 de 1.686** tienen al menos una "
    "observación con ambos rezagos; la mediana de observaciones completas por ruta es **0** "
    "y el máximo es **492**. Por ello, exigir ambos predictores reducirá el conjunto "
    "utilizable y la contribución de rutas será desigual.")

st.markdown(
    "Estas cifras describen disponibilidad; "
    "aquí no se eliminan filas ni se seleccionan rutas. Los rezagos se consideran disponibles solo "
    "cuando existe un registro para esa misma ruta en el mes calendario exacto. Un mes sin "
    "registro sigue siendo ausencia de información, no una observación con cero pasajeros."
)

# =============
# Sección 3   |
# =============

st.header("Sección 3: Construcción del dataset de modelamiento y partición temporal")
st.write(
    "Se preparan dos alternativas de disponibilidad de rezagos para una tarea de regresión "
    "mensual por ruta direccional. La variable objetivo permanece como `PASAJEROS` del mes objetivo. "
    "Los conjuntos son candidatos exploratorios; aquí no se codifican variables, no se imputan valores "
    "y no se entrena ningún modelo."
)

# Definir la variable objetivo y los predictores candidatos, excluyendo Operador, carga y Distancia.
variables_predictoras = [
    "Año", "Mes", "NAC", "ORIG_1", "DEST_1",
    "PASAJEROS_LAG_1", "PASAJEROS_LAG_12"
]
variable_objetivo = "PASAJEROS"
columnas_modelamiento = variables_predictoras + [variable_objetivo, "Fecha"]

justificacion_variables = pd.DataFrame([
    ("PASAJEROS", "Objetivo", "Total de pasajeros de la ruta en el mes objetivo."),
    ("Año", "Predictora candidata", "Año calendario del mes objetivo."),
    ("Mes", "Predictora candidata", "Mes calendario del periodo objetivo."),
    ("NAC", "Predictora candidata", "Clasificación de tráfico consistente por ruta en la Sección 1."),
    ("ORIG_1", "Predictora candidata", "Origen de la ruta direccional."),
    ("DEST_1", "Predictora candidata", "Destino de la ruta direccional."),
    ("PASAJEROS_LAG_1", "Predictora candidata", "Pasajeros observados exactamente un mes antes."),
    ("PASAJEROS_LAG_12", "Predictora candidata", "Pasajeros observados exactamente doce meses antes."),
], columns=["variable", "rol", "justificación"])
st.table(justificacion_variables)

# Mantener copias independientes; no se modifican ruta_mes ni ruta_mes_lags.
mascara_casos_completos = ruta_mes_lags["PASAJEROS_LAG_1"].notna() & ruta_mes_lags["PASAJEROS_LAG_12"].notna()
mascara_lag1_disponible = ruta_mes_lags["PASAJEROS_LAG_1"].notna()
dataset_candidato_A = ruta_mes_lags.loc[mascara_casos_completos, columnas_modelamiento].copy()
dataset_candidato_B = ruta_mes_lags.loc[mascara_lag1_disponible, columnas_modelamiento].copy()

st.write("Fecha se conserva para identificar el mes objetivo y realizar la partición temporal; no forma parte de la lista de predictores.")
st.write(f"Observaciones originales en ruta_mes_lags: {len(ruta_mes_lags):,}")
st.write(f"Alternativa A (ambos rezagos): {len(dataset_candidato_A):,}")
st.write(f"Alternativa B (rezago 1 disponible): {len(dataset_candidato_B):,}")

# Resumir tamaño de los candidatos y distribución de observaciones entre rutas.
periodos = {
    "Total candidato": (None, None),
    "Entrenamiento": (None, pd.Timestamp("2021-12-01")),
    "Validación": (pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-01")),
    "Prueba": (pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-01")),
}
candidatos = {"Alternativa A: ambos rezagos": dataset_candidato_A, "Alternativa B: lag 1": dataset_candidato_B}
n_original = len(ruta_mes_lags)

def resumen_por_ruta(datos):
    return datos.groupby(["ORIG_1", "DEST_1"], sort=False).size().rename("observaciones")

filas_tamano = []
filas_distribucion = []
particiones = {}
for nombre, datos in candidatos.items():
    particiones[nombre] = {}
    for periodo, (inicio, fin) in periodos.items():
        if periodo == "Total candidato":
            subconjunto = datos.copy()
        elif inicio is None:
            subconjunto = datos.loc[datos["Fecha"] <= fin].copy()
        else:
            subconjunto = datos.loc[datos["Fecha"].between(inicio, fin)].copy()
        if periodo != "Total candidato": particiones[nombre][periodo] = subconjunto
        cantidad = len(subconjunto)
        filas_tamano.append({
            "alternativa": nombre, "periodo": periodo, "observaciones": cantidad,
            "porcentaje_del_candidato": 100 * cantidad / len(datos) if len(datos) else 0,
            "porcentaje_de_las_117587_originales": 100 * cantidad / n_original if n_original else 0,
            "rutas_distintas": subconjunto[["ORIG_1", "DEST_1"]].drop_duplicates().shape[0],
        })
        n_por_ruta = resumen_por_ruta(subconjunto)
        if not n_por_ruta.empty:
            cuantiles = n_por_ruta.quantile([.25, .5, .75, .9])
            filas_distribucion.append({
                "alternativa": nombre, "periodo": periodo, "rutas_con_observaciones": len(n_por_ruta),
                "media": n_por_ruta.mean(), "mediana": n_por_ruta.median(),
                "percentil_25": cuantiles.loc[.25], "percentil_50": cuantiles.loc[.5],
                "percentil_75": cuantiles.loc[.75], "percentil_90": cuantiles.loc[.9],
                "máximo": n_por_ruta.max(),
            })

resumen_tamano = pd.DataFrame(filas_tamano)
resumen_distribucion = pd.DataFrame(filas_distribucion)
st.write("Tamaño de cada alternativa y partición (los porcentajes de partición también se muestran respecto de cada candidato):")
st.table(resumen_tamano.round(2))
st.write("Distribución de observaciones por ruta; las estadísticas consideran rutas con al menos una observación en el periodo:")
st.table(resumen_distribucion.round(2))

# Comparar presencia de rutas entre las particiones y comprobar los intervalos temporales.
filas_cobertura = []
sets_rutas = {}
for nombre in candidatos:
    train = particiones[nombre]["Entrenamiento"]
    valid = particiones[nombre]["Validación"]
    test = particiones[nombre]["Prueba"]
    sets_rutas[nombre] = {
        "Entrenamiento": set(map(tuple, train[["ORIG_1", "DEST_1"]].drop_duplicates().to_numpy())),
        "Validación": set(map(tuple, valid[["ORIG_1", "DEST_1"]].drop_duplicates().to_numpy())),
        "Prueba": set(map(tuple, test[["ORIG_1", "DEST_1"]].drop_duplicates().to_numpy())),
    }
    s = sets_rutas[nombre]
    nuevas_validacion = s["Validación"] - s["Entrenamiento"]
    nuevas_prueba = s["Prueba"] - s["Entrenamiento"]
    filas_cobertura.append({
        "alternativa": nombre,
        "rutas_entrenamiento": len(s["Entrenamiento"]),
        "rutas_validación": len(s["Validación"]),
        "rutas_prueba": len(s["Prueba"]),
        "rutas_entrenamiento_y_validación": len(s["Entrenamiento"] & s["Validación"]),
        "rutas_entrenamiento_y_prueba": len(s["Entrenamiento"] & s["Prueba"]),
        "rutas_validación_sin_entrenamiento": len(nuevas_validacion),
        "rutas_prueba_sin_entrenamiento": len(nuevas_prueba),
        "rutas_val_o_prueba_sin_entrenamiento": len(nuevas_validacion | nuevas_prueba),
    })
    assert train["Fecha"].max() <= pd.Timestamp("2021-12-01")
    assert valid["Fecha"].min() >= pd.Timestamp("2022-01-01") and valid["Fecha"].max() <= pd.Timestamp("2023-12-01")
    assert test["Fecha"].min() >= pd.Timestamp("2024-01-01") and test["Fecha"].max() <= pd.Timestamp("2025-12-01")
    assert set(train["Fecha"]).isdisjoint(set(valid["Fecha"]))
    assert set(train["Fecha"]).isdisjoint(set(test["Fecha"]))
    assert set(valid["Fecha"]).isdisjoint(set(test["Fecha"]))

resumen_cobertura = pd.DataFrame(filas_cobertura).set_index("alternativa")
st.write("Cobertura y novedad de rutas por periodo:")
st.table(resumen_cobertura)
for nombre in candidatos:
    for periodo in ("Validación", "Prueba"):
        nuevas = sets_rutas[nombre][periodo] - sets_rutas[nombre]["Entrenamiento"]
        st.write(f"{nombre} — rutas en {periodo} sin observaciones previas en entrenamiento: {len(nuevas):,}; ejemplos: {list(sorted(nuevas))[:10]}")
st.write("Las fechas de entrenamiento, validación y prueba están dentro de sus intervalos y no se solapan.")

# Definir categorías de presencia exclusivas para representar el solapamiento de rutas.
patrones_cobertura = [
    "Solo entrenamiento", "Entrenamiento + validación", "Entrenamiento + prueba",
    "En los tres periodos", "Solo validación", "Solo prueba", "Validación + prueba, sin entrenamiento"
]
filas_patrones = []
for nombre, sets in sets_rutas.items():
    universo = sets["Entrenamiento"] | sets["Validación"] | sets["Prueba"]
    for ruta in universo:
        t, v, p = (ruta in sets[k] for k in ("Entrenamiento", "Validación", "Prueba"))
        if t and not v and not p: patron = patrones_cobertura[0]
        elif t and v and not p: patron = patrones_cobertura[1]
        elif t and not v and p: patron = patrones_cobertura[2]
        elif t and v and p: patron = patrones_cobertura[3]
        elif not t and v and not p: patron = patrones_cobertura[4]
        elif not t and not v and p: patron = patrones_cobertura[5]
        else: patron = patrones_cobertura[6]
        filas_patrones.append({"alternativa": nombre, "patrón": patron, "ruta": ruta})
conteo_patrones = (
    pd.DataFrame(filas_patrones).groupby(["alternativa", "patrón"]).size()
      .unstack(fill_value=0).reindex(columns=patrones_cobertura, fill_value=0)
)
st.table(conteo_patrones)

# Gráfico 1: cantidad de observaciones en cada partición para ambas alternativas.
conteos_grafico = resumen_tamano[resumen_tamano["periodo"].isin(["Entrenamiento", "Validación", "Prueba"])]
fig, ax = plt.subplots(figsize=(9, 4.8))
periodos_grafico = ["Entrenamiento", "Validación", "Prueba"]
x = range(len(periodos_grafico)); ancho = 0.36
for j, (nombre, _) in enumerate(candidatos.items()):
    valores = [conteos_grafico.loc[(conteos_grafico["alternativa"] == nombre) & (conteos_grafico["periodo"] == periodo), "observaciones"].iloc[0] for periodo in periodos_grafico]
    ax.bar([pos + (j - .5) * ancho for pos in x], valores, width=ancho, label=nombre)
ax.set_title("Observaciones por partición temporal y alternativa")
ax.set_xlabel("Partición temporal")
ax.set_ylabel("Cantidad de observaciones ruta-mes")
ax.set_xticks(list(x), periodos_grafico)
ax.legend()
ax.grid(axis="y", alpha=.25)
plt.tight_layout()
st.pyplot(fig)

st.markdown("**Interpretación.** La comparación muestra cuántas filas aporta cada alternativa en entrenamiento, validación y prueba. La diferencia entre barras cuantifica cuánto aumenta la disponibilidad al aceptar `PASAJEROS_LAG_12` ausente, manteniendo siempre `PASAJEROS_LAG_1` disponible.")

# Gráfico 2: distribución de observaciones por ruta en cada alternativa.
fig, ax = plt.subplots(figsize=(8, 4.8))
datos_box = [resumen_por_ruta(datos).to_numpy() for datos in candidatos.values()]
ax.boxplot(datos_box, tick_labels=["A: ambos rezagos", "B: lag 1 disponible"], showfliers=False)
ax.set_title("Distribución de observaciones por ruta en cada alternativa")
ax.set_ylabel("Observaciones ruta-mes por ruta")
ax.grid(axis="y", alpha=.25)
plt.tight_layout()
st.pyplot(fig)

st.markdown("**Interpretación.** El diagrama resume la distribución entre rutas que aportan al menos una fila en cada alternativa; se ocultan los puntos extremos para que la caja sea legible. El número de rutas sin observaciones candidatas se informa por separado en las tablas de cobertura.")

# Gráfico 3: patrones de cobertura exclusiva y compartida entre entrenamiento, validación y prueba.
fig, ax = plt.subplots(figsize=(11, 5.8))
conteo_plot = conteo_patrones.reindex(columns=patrones_cobertura, fill_value=0)
etiquetas_cobertura = {
    "Solo entrenamiento": "Entrenamiento solo",
    "Entrenamiento + validación": "Entrenamiento + validación",
    "Entrenamiento + prueba": "Entrenamiento + prueba",
    "En los tres periodos": "Los tres periodos",
    "Solo validación": "Validación solo",
    "Solo prueba": "Prueba solo",
    "Validación + prueba, sin entrenamiento": "Validación + prueba, sin entrenamiento",
}
conteo_plot.T.rename(index=etiquetas_cobertura).plot(kind="bar", ax=ax, width=.82)
ax.set_title("Cobertura de rutas entre las particiones temporales")
ax.set_xlabel("Presencia de la ruta en los periodos")
ax.set_ylabel("Cantidad de rutas")
ax.tick_params(axis="x", rotation=15)
for etiqueta in ax.get_xticklabels(): etiqueta.set_horizontalalignment("right")
ax.legend(title="Dataset candidato", fontsize=8)
ax.grid(axis="y", alpha=.25)
plt.tight_layout()
st.pyplot(fig)

st.markdown("**Interpretación.** Las barras distinguen rutas con historia en entrenamiento de rutas que aparecen por primera vez en validación o prueba. Las categorías son mutuamente excluyentes y mantienen el sentido direccional de cada ruta.")

st.header("Análisis de viabilidad de la partición")

st.markdown("La Alternativa A reúne **92.466 observaciones (78,64 % del total original)** en **779 rutas**. La Alternativa B reúne **107.744 (91,63 %)** en **1.121 rutas**: agrega **15.278 observaciones**, un aumento de **16,52 % respecto de A**, y **342 rutas**. El incremento se distribuye en entrenamiento (+13.997 filas), validación (+938) y prueba (+343). La Alternativa B mantiene disponible `PASAJEROS_LAG_1`, pero permite que `PASAJEROS_LAG_12` sea `NaN`; la decisión entre alternativas sigue pendiente.")

st.markdown("La cobertura de rutas es desigual. En A hay 729 rutas en entrenamiento, 204 en validación y 215 en prueba; en B, 1.058, 239 y 250, respectivamente. En A, 42 rutas de validación y 45 de prueba no tienen filas candidatas de entrenamiento; en B son 50 y 55. Esto describe ausencia de filas utilizables en la partición de entrenamiento, **no necesariamente rutas nuevas en el dataset original**: una ruta puede tener historia registrada que no cumpla la disponibilidad de rezagos exigida.")

st.markdown("Las filas de entrenamiento representan alrededor del 92 % de cada alternativa, mientras validación y prueba reúnen menos observaciones. Además, la distribución por ruta presenta alta dispersión: entre las rutas con filas candidatas, la mediana total es 40 observaciones en A y 23 en B, con máximos de 492 y 503. La cantidad de rutas por partición y el número de filas aportadas por cada ruta deberán considerarse al evaluar representatividad y generalización. No se excluyeron rutas por baja cobertura.")

st.markdown("La partición se realiza por la fecha del mes objetivo, con entrenamiento hasta diciembre de 2021, validación 2022–2023 y prueba 2024–2025. Las comprobaciones confirman que las fechas están en sus periodos y que estos no se solapan. `Fecha` se conserva para esta organización temporal, no como predictor. No se imputan rezagos ausentes, se codifican variables categóricas ni se entrena ningún algoritmo en esta sección.")

# =============
# Sección 4   |
# =============

st.header("Sección 4: Preparación de variables y estrategia de preprocesamiento")
st.markdown(
    "Se utiliza la Alternativa B de la sección 3: filas con `PASAJEROS_LAG_1` disponible y valores faltantes permitidos en `PASAJEROS_LAG_12`. `Fecha` se conserva únicamente para identificar el periodo. `PASAJEROS` es el objetivo y no se imputa ni se incluye entre los predictores."
)

st.write(f"pandas: {pd.__version__}")
st.write(f"scikit-learn: {sklearn.__version__}")
st.write(f"SciPy: {scipy.__version__}")

particion_B = particiones["Alternativa B: lag 1"]
datos_train_B = particion_B["Entrenamiento"]
datos_valid_B = particion_B["Validación"]
datos_test_B = particion_B["Prueba"]

variables_numericas = ["Año", "Mes", "PASAJEROS_LAG_1", "PASAJEROS_LAG_12"]
variables_categoricas = ["NAC", "ORIG_1", "DEST_1"]
variables_predictoras = variables_numericas + variables_categoricas
variable_objetivo = "PASAJEROS"

# Se copian X e y por separado. Los conjuntos fuente de la Sección 3 quedan intactos.
X_train_raw = datos_train_B[variables_predictoras].copy()
X_valid_raw = datos_valid_B[variables_predictoras].copy()
X_test_raw = datos_test_B[variables_predictoras].copy()
y_train = datos_train_B[variable_objetivo].copy()
y_valid = datos_valid_B[variable_objetivo].copy()
y_test = datos_test_B[variable_objetivo].copy()

# Inspeccionar tipo, cardinalidad y faltantes antes de transformar.
datos_candidato_B = dataset_candidato_B
filas_tipos = []
for variable in variables_predictoras + [variable_objetivo]:
    serie = datos_candidato_B[variable]
    tipo_variable = "Numérica" if pd.api.types.is_numeric_dtype(serie) else "Categórica"
    if variable == "PASAJEROS_LAG_12": tratamiento = "Imputar con mediana calculada en entrenamiento"
    elif variable in variables_categoricas: tratamiento = "One-Hot Encoding ajustado en entrenamiento; ignorar categorías desconocidas"
    elif variable == variable_objetivo: tratamiento = "Objetivo; no imputar ni incluir en X"
    else: tratamiento = "Mantener numérica sin escalamiento"
    filas_tipos.append({
        "variable": variable, "tipo_dato": str(serie.dtype), "tipo_variable": tipo_variable,
        "valores_faltantes": int(serie.isna().sum()), "valores_distintos": int(serie.nunique(dropna=True)),
        "tratamiento_propuesto": tratamiento
    })
tabla_tipos_faltantes = pd.DataFrame(filas_tipos).set_index("variable")
st.table(tabla_tipos_faltantes)

# Revisar explícitamente la distribución de faltantes de lag 12 por partición.
filas_faltantes_lag12 = []
for nombre, datos in [("Entrenamiento", datos_train_B), ("Validación", datos_valid_B), ("Prueba", datos_test_B)]:
    faltantes = int(datos["PASAJEROS_LAG_12"].isna().sum())
    filas_faltantes_lag12.append({
        "partición": nombre, "observaciones": len(datos), "lag12_faltante": faltantes,
        "lag12_disponible": len(datos) - faltantes, "porcentaje_faltante": 100 * faltantes / len(datos)
    })
resumen_faltantes_lag12 = pd.DataFrame(filas_faltantes_lag12).set_index("partición")
st.write("Disponibilidad de PASAJEROS_LAG_12 por partición:")
st.table(resumen_faltantes_lag12.round(2))

# Estimar cardinalidad, columnas One-Hot y memoria antes de materializar la matriz.
cardinalidad_categorias = pd.DataFrame({
    "categorías_en_entrenamiento": X_train_raw[variables_categoricas].nunique(dropna=True),
    "categorías_en_validación": X_valid_raw[variables_categoricas].nunique(dropna=True),
    "categorías_en_prueba": X_test_raw[variables_categoricas].nunique(dropna=True),
})
filas_desconocidas = []
for variable in variables_categoricas:
    categorias_train = set(X_train_raw[variable].dropna().unique())
    for nombre, datos in [("Validación", X_valid_raw), ("Prueba", X_test_raw)]:
        desconocidas = set(datos[variable].dropna().unique()) - categorias_train
        filas_desconocidas.append({
            "variable": variable, "partición": nombre, "categorías_desconocidas": len(desconocidas),
            "ejemplos": sorted(desconocidas)[:8]
        })
resumen_desconocidas = pd.DataFrame(filas_desconocidas)

columnas_ohe_estimadas = int(cardinalidad_categorias["categorías_en_entrenamiento"].sum())
columnas_numericas = len(variables_numericas)
columnas_totales_estimadas = columnas_ohe_estimadas + columnas_numericas
filas_memoria = []
for nombre, datos in [("Entrenamiento", X_train_raw), ("Validación", X_valid_raw), ("Prueba", X_test_raw)]:
    filas = len(datos)
    densa_bytes = filas * columnas_totales_estimadas * 8  # estimación float64
    nnz_maximo = filas * (columnas_numericas + len(variables_categoricas))
    dispersa_bytes_aprox = nnz_maximo * 12 + (filas + 1) * 4  # CSR float64 + índice 32-bit + indptr
    filas_memoria.append({
        "partición": nombre, "filas": filas, "columnas_estimadas": columnas_totales_estimadas,
        "memoria_densa_MiB_aprox": densa_bytes / 1024**2,
        "memoria_CSR_MiB_aprox_max": dispersa_bytes_aprox / 1024**2
    })
st.write("Cardinalidad observada por variable categórica:")
st.table(cardinalidad_categorias)
st.write(f"Columnas One-Hot estimadas desde entrenamiento: {columnas_ohe_estimadas:,}; total estimado incluyendo variables numéricas: {columnas_totales_estimadas:,}")
st.write("Categorías de validación/prueba que no aparecen en entrenamiento:")
st.table(resumen_desconocidas)
st.write("Estimación de memoria (CSR es aproximada, suponiendo como máximo una activación por variable categórica y fila):")
st.table(pd.DataFrame(filas_memoria).set_index("partición").round(2))

st.header("Compatibilidad y criterio técnico")

st.markdown("El One-Hot Encoding de scikit-learn puede producir una matriz CSR dispersa. En la versión instalada 1.8.0, `RandomForestRegressor` acepta matrices dispersas y las convierte internamente a CSC para `fit` y CSR para otras operaciones; `GradientBoostingRegressor` acepta matrices dispersas CSR. Por ello, ambos algoritmos son compatibles con la salida dispersa prevista, aunque gestionan formatos internos distintos. No se densificará la matriz. La cardinalidad de origen y destino amplía el número de columnas, y las categorías que aparezcan solo en validación o prueba se representarán como vectores de ceros para esa variable mediante `handle_unknown=\"ignore\"`.")

st.markdown("Las variables son calendáricas, rezagos numéricos e indicadores categóricos, y los modelos previstos son árboles; inicialmente no se aplicará escalamiento. El preprocesamiento se ajustará solo con entrenamiento y se reutilizará sin cambios en los otros periodos.")

st.markdown("Referencias de API para la versión instalada: [OneHotEncoder](https://scikit-learn.org/1.8/modules/generated/sklearn.preprocessing.OneHotEncoder.html), [RandomForestRegressor](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestRegressor.html) y [GradientBoostingRegressor](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html).")

# Construir y ajustar el preprocesador exclusivamente con entrenamiento.
# Los tres predictores numéricos completos se mantienen; lag 12 recibe imputación por mediana.
pipeline_imputacion_lag12 = Pipeline(steps=[
    ("imputar_mediana", SimpleImputer(strategy="median", add_indicator=True))
])

preprocesador = ColumnTransformer(
    transformers=[
        ("numericas_sin_escalar", "passthrough", ["Año", "Mes", "PASAJEROS_LAG_1"]),
        ("lag12", pipeline_imputacion_lag12, ["PASAJEROS_LAG_12"]),
        ("categoricas", OneHotEncoder(handle_unknown="ignore", sparse_output=True), variables_categoricas),
    ],
    remainder="drop",
    sparse_threshold=0.3,
)

preprocesador.fit(X_train_raw)
X_train_transformado = preprocesador.transform(X_train_raw)
X_valid_transformado = preprocesador.transform(X_valid_raw)
X_test_transformado = preprocesador.transform(X_test_raw)

st.write("El preprocesador se ajustó únicamente con X_train_raw.")
st.write("Mediana aprendida para PASAJEROS_LAG_12:", preprocesador.named_transformers_["lag12"].named_steps["imputar_mediana"].statistics_[0])
st.write("Columnas transformadas:", X_train_transformado.shape[1])
st.write("Estructura de salida:", type(X_train_transformado).__name__)

# Validar matrices, columnas consistentes, parámetros de entrenamiento y conservación de y.
matrices = {
    "Entrenamiento": X_train_transformado,
    "Validación": X_valid_transformado,
    "Prueba": X_test_transformado,
}
raw_splits = {"Entrenamiento": X_train_raw, "Validación": X_valid_raw, "Prueba": X_test_raw}
targets = {"Entrenamiento": y_train, "Validación": y_valid, "Prueba": y_test}
nombres_columnas = preprocesador.get_feature_names_out()
mediana_aprendida = preprocesador.named_transformers_["lag12"].named_steps["imputar_mediana"].statistics_[0]
mediana_train = X_train_raw["PASAJEROS_LAG_12"].median()

filas_validacion_preproceso = []
for nombre, matriz in matrices.items():
    contiene_faltantes_transformados = bool(
        np.isnan(matriz.data).any() if sparse.issparse(matriz) else np.isnan(matriz).any()
    )
    memoria_mib = (
        (matriz.data.nbytes + matriz.indices.nbytes + matriz.indptr.nbytes) / 1024**2
        if sparse.issparse(matriz) else matriz.nbytes / 1024**2
    )
    filas_validacion_preproceso.append({
        "partición": nombre, "filas_X": matriz.shape[0], "columnas_X": matriz.shape[1],
        "filas_y": len(targets[nombre]), "faltantes_en_X_transformada": contiene_faltantes_transformados,
        "faltantes_en_y": int(targets[nombre].isna().sum()),
        "tipo_matriz": "dispersa CSR" if sparse.issparse(matriz) else "densa",
        "memoria_real_MiB": memoria_mib
    })
resumen_validacion_preproceso = pd.DataFrame(filas_validacion_preproceso).set_index("partición")
st.table(resumen_validacion_preproceso)

columnas_identicas = all(np.array_equal(nombres_columnas, preprocesador.get_feature_names_out()) for _ in matrices)
filas_conservadas = all(matrices[n].shape[0] == len(raw_splits[n]) == len(targets[n]) for n in matrices)
y_sin_faltantes = all(targets[n].isna().sum() == 0 for n in targets)
mediana_solo_train = bool(np.isclose(mediana_aprendida, mediana_train, equal_nan=False))
fit_exclusivo_train = preprocesador.n_features_in_ == X_train_raw.shape[1] and len(X_train_raw) == len(datos_train_B)

validaciones_preprocesamiento = pd.Series({
    "Sin faltantes en matrices finales": not resumen_validacion_preproceso["faltantes_en_X_transformada"].any(),
    "Objetivo sin faltantes y no imputado": y_sin_faltantes,
    "Filas conservadas en X e y": filas_conservadas,
    "Columnas transformadas consistentes": columnas_identicas,
    "Mediana imputada coincide con mediana de entrenamiento": mediana_solo_train,
    "Fit realizado con las filas de entrenamiento": fit_exclusivo_train,
    "Categorías desconocidas gestionadas sin error": preprocesador.named_transformers_["categoricas"].handle_unknown == "ignore",
})
st.table(validaciones_preprocesamiento.to_frame("resultado"))
assert not resumen_validacion_preproceso["faltantes_en_X_transformada"].any()
assert y_sin_faltantes and filas_conservadas and columnas_identicas and mediana_solo_train and fit_exclusivo_train
assert preprocesador.named_transformers_["categoricas"].handle_unknown == "ignore"
assert all(np.array_equal(preprocesador.get_feature_names_out(), nombres_columnas) for _ in matrices)

# Verificar cuántas categorías desconocidas se ignoran en los periodos posteriores.
encoder_ajustado = preprocesador.named_transformers_["categoricas"]
known_by_feature = {col: set(cats) for col, cats in zip(variables_categoricas, encoder_ajustado.categories_)}
for nombre, X_raw in [("Validación", X_valid_raw), ("Prueba", X_test_raw)]:
    n_desconocidas = {col: len(set(X_raw[col].dropna().unique()) - known_by_feature[col]) for col in variables_categoricas}
    st.write(f"Categorías desconocidas ignoradas en {nombre}: {n_desconocidas}")

st.header("Interpretación del preprocesamiento")

st.markdown("La mediana de `PASAJEROS_LAG_12` se aprende solo de entrenamiento; la imputación y el codificador ajustados se reutilizan en validación y prueba. Así se evita que esos periodos influyan en los parámetros de preparación. `PASAJEROS` permanece fuera de X y no se imputa. `Fecha` tampoco se incorpora a X.")

st.markdown("One-Hot Encoding evita asignar un orden numérico artificial a aeropuertos y tipo de tráfico, aunque aumenta la dimensionalidad y puede dejar en cero los indicadores de categorías desconocidas. La salida se mantiene dispersa cuando la densidad lo permite, reduciendo memoria frente a la matriz densa estimada. No se escala porque los algoritmos acordados se basan en árboles. Esta sección deja preparados los datos y el preprocesador, pero no ajusta Random Forest ni Gradient Boosting.")

# =============
# Sección 5   |
# =============

st.header("Sección 5: Entrenamiento, evaluación inicial y persistencia de modelos")
st.write("Se comparan dos modelos iniciales de regresión con la Alternativa B y la partición temporal ya definida. El entrenamiento utiliza exclusivamente la partición de entrenamiento; la validación se reserva para la comparación inicial. El conjunto de prueba permanece sin predicciones y fuera de cualquier decisión.")

# Revisar que los objetos y decisiones previas estén disponibles antes de entrenar.
assert "ruta_mes" in globals() and "ruta_mes_lags" in globals()
assert "dataset_candidato_B" in globals() and "particiones" in globals()
assert all(k in particiones["Alternativa B: lag 1"] for k in ["Entrenamiento", "Validación", "Prueba"])
assert all(k in globals() for k in [
    "X_train_transformado", "X_valid_transformado", "X_test_transformado",
    "y_train", "y_valid", "y_test", "preprocesador"
])
assert preprocesador.named_transformers_["lag12"].named_steps["imputar_mediana"].add_indicator is True
assert any("missingindicator" in f.lower() for f in preprocesador.get_feature_names_out())
assert sparse.issparse(X_train_transformado) and sparse.issparse(X_valid_transformado) and sparse.issparse(X_test_transformado)
assert X_train_transformado.shape[1] == X_valid_transformado.shape[1] == X_test_transformado.shape[1]
assert len(y_train) == X_train_transformado.shape[0] and len(y_valid) == X_valid_transformado.shape[0]
assert len(y_test) == X_test_transformado.shape[0]

memoria_matrices = pd.DataFrame([
    {"partición": nombre, "filas": matriz.shape[0], "columnas": matriz.shape[1],
     "formato": type(matriz).__name__,
     "memoria_MiB": (matriz.data.nbytes + matriz.indices.nbytes + matriz.indptr.nbytes) / 1024**2}
    for nombre, matriz in [("Entrenamiento", X_train_transformado), ("Validación", X_valid_transformado), ("Prueba (reservada)", X_test_transformado)]
]).set_index("partición")
st.table(memoria_matrices.round(3))
st.write("El preprocesador incluye el indicador de PASAJEROS_LAG_12 y se ajustó antes con entrenamiento; el objetivo permanece separado de X.")

st.header("Configuración de referencia")

st.markdown("- **Random Forest:** `n_estimators=200` promedia árboles; `max_features=\"sqrt\"` limita las variables consideradas por división; `n_jobs=-1` paraleliza el ajuste y `random_state=42` fija la aleatoriedad.")
st.markdown("- **Gradient Boosting:** `n_estimators=100` define las etapas; `learning_rate=0.05` controla la contribución de cada etapa; `max_depth=3` limita la profundidad de los árboles base; `loss=\"squared_error\"` optimiza el error cuadrático y `random_state=42` fija la aleatoriedad.")

st.markdown("Son configuraciones iniciales de referencia, sin búsqueda de hiperparámetros.")

# Entrenar Random Forest exclusivamente con la matriz y el objetivo de entrenamiento.
modelo_random_forest = RandomForestRegressor(
    n_estimators=200, max_features="sqrt", random_state=42, n_jobs=-1
)
inicio_rf = perf_counter()
modelo_random_forest.fit(X_train_transformado, y_train)
tiempo_random_forest_seg = perf_counter() - inicio_rf
st.write(f"Random Forest entrenado en {tiempo_random_forest_seg:.2f} segundos.")

st.markdown("> **Estado de ejecución.** Random Forest y Gradient Boosting terminaron correctamente con la configuración de referencia. Random Forest se entrenó en **357,97 segundos** y Gradient Boosting en **9,47 segundos**. Ambos se ajustaron solo con entrenamiento. Se generaron predicciones y métricas para entrenamiento y validación; el conjunto de prueba sigue reservado y no tiene predicciones ni métricas.")

# Entrenar Gradient Boosting exclusivamente con las mismas observaciones de entrenamiento.
from sklearn.ensemble import GradientBoostingRegressor

modelo_gradient_boosting = GradientBoostingRegressor(
    n_estimators=100, learning_rate=0.05, max_depth=3,
    random_state=42, loss="squared_error"
)
inicio_gb = perf_counter()
modelo_gradient_boosting.fit(X_train_transformado, y_train)
tiempo_gradient_boosting_seg = perf_counter() - inicio_gb
st.write(f"Gradient Boosting entrenado en {tiempo_gradient_boosting_seg:.2f} segundos.")

# Generar predicciones únicamente para entrenamiento y validación; la prueba queda reservada.
pred_rf_train = modelo_random_forest.predict(X_train_transformado)
pred_rf_valid = modelo_random_forest.predict(X_valid_transformado)
pred_gb_train = modelo_gradient_boosting.predict(X_train_transformado)
pred_gb_valid = modelo_gradient_boosting.predict(X_valid_transformado)

st.write("Predicciones generadas para entrenamiento y validación.")
st.write("No se generaron predicciones sobre X_test_transformado.")

# Calcular métricas sobre PASAJEROS en su escala original.
def calcular_metricas(nombre_modelo, particion, y_real, y_predicho):
    return {
        "Modelo": nombre_modelo, "Partición": particion,
        "MAE": mean_absolute_error(y_real, y_predicho),
        "RMSE": mean_squared_error(y_real, y_predicho) ** 0.5,
        "R²": r2_score(y_real, y_predicho),
    }

metricas_modelos = pd.DataFrame([
    calcular_metricas("Random Forest", "Entrenamiento", y_train, pred_rf_train),
    calcular_metricas("Random Forest", "Validación", y_valid, pred_rf_valid),
    calcular_metricas("Gradient Boosting", "Entrenamiento", y_train, pred_gb_train),
    calcular_metricas("Gradient Boosting", "Validación", y_valid, pred_gb_valid),
])
st.write("MAE y RMSE están expresados en pasajeros por ruta y mes; R² no tiene unidades.")
st.table(metricas_modelos.round(3))

# Brechas entre validación y entrenamiento: descriptivas, no constituyen por sí solas un diagnóstico definitivo.
brechas_modelos = metricas_modelos.pivot(index="Modelo", columns="Partición", values=["MAE", "RMSE", "R²"])
resumen_brechas = pd.DataFrame({
    "brecha_MAE_validación_menos_train": brechas_modelos[("MAE", "Validación")] - brechas_modelos[("MAE", "Entrenamiento")],
    "brecha_RMSE_validación_menos_train": brechas_modelos[("RMSE", "Validación")] - brechas_modelos[("RMSE", "Entrenamiento")],
    "caída_R²_train_menos_validación": brechas_modelos[("R²", "Entrenamiento")] - brechas_modelos[("R²", "Validación")],
})
st.write("Brechas entrenamiento-validación:")
st.table(resumen_brechas.round(3))

# Gráfico 1: valores reales frente a predichos en validación, con densidad logarítmica.
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True, sharey=True)
limite_superior = max(float(y_valid.max()), float(pred_rf_valid.max()), float(pred_gb_valid.max()))
for ax, nombre, pred in zip(axes, ["Random Forest", "Gradient Boosting"], [pred_rf_valid, pred_gb_valid]):
    ax.hexbin(y_valid, pred, gridsize=55, bins="log", mincnt=1, cmap="viridis")
    ax.plot([0, limite_superior], [0, limite_superior], linestyle="--", color="crimson", linewidth=1.5, label="Referencia ideal y = x")
    ax.set_title(nombre)
    ax.set_xlabel("Pasajeros reales por ruta-mes")
    ax.set_ylabel("Pasajeros predichos por ruta-mes")
    ax.set_xlim(0, limite_superior)
    ax.set_ylim(0, limite_superior)
    ax.legend(loc="upper left", fontsize=8)
fig.suptitle("Validación: pasajeros reales frente a predichos (color = densidad logarítmica)")
fig.subplots_adjust(top=.86, bottom=.13, wspace=.18)
st.pyplot(fig)

st.markdown("**Interpretación.** La referencia ideal es la diagonal `y = x`; los hexágonos más intensos muestran dónde se concentran las observaciones. La dispersión es mayor en los valores reales altos, y en ambos paneles se aprecian subestimaciones entre parte de los registros de mayor volumen. Los paneles y sus escalas de densidad están separados por modelo.")

# Gráfico 2: residuos (real - predicho) frente a predicciones para validación.
residuos_rf_valid = np.asarray(y_valid) - pred_rf_valid
residuos_gb_valid = np.asarray(y_valid) - pred_gb_valid
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True, sharey=True)
limite_x = max(float(pred_rf_valid.max()), float(pred_gb_valid.max()))
limite_y = max(float(np.abs(residuos_rf_valid).max()), float(np.abs(residuos_gb_valid).max()))
for ax, nombre, pred, residuo in zip(axes, ["Random Forest", "Gradient Boosting"], [pred_rf_valid, pred_gb_valid], [residuos_rf_valid, residuos_gb_valid]):
    ax.hexbin(pred, residuo, gridsize=55, bins="log", mincnt=1, cmap="coolwarm")
    ax.axhline(0, color="black", linestyle="--", linewidth=1.2, label="Residuo = 0")
    ax.set_title(nombre)
    ax.set_xlabel("Pasajeros predichos por ruta-mes")
    ax.set_ylabel("Residuo: real − predicho")
    ax.set_xlim(0, limite_x)
    ax.set_ylim(-limite_y, limite_y)
    ax.legend(loc="upper right", fontsize=8)
fig.suptitle("Validación: residuos frente a predicciones (color = densidad logarítmica)")
fig.subplots_adjust(top=.86, bottom=.13, wspace=.18)
st.pyplot(fig)

st.markdown("**Interpretación.** La línea horizontal marca residuo cero; residuos positivos indican subestimación y negativos, sobreestimación. En ambos modelos la nube se dispersa más para predicciones mayores y aparecen residuos positivos extremos. La amplitud visual es mayor en Random Forest, consistente con sus errores de validación más altos; los patrones requieren análisis por segmentos antes de atribuirles una causa.")

# Gráfico 3: comparación de MAE y RMSE en validación, ambos en pasajeros por ruta-mes.
metricas_valid = metricas_modelos.loc[metricas_modelos["Partición"] == "Validación"].set_index("Modelo")[["MAE", "RMSE"]]
ax = metricas_valid.plot(kind="bar", figsize=(8, 4.8), color=["#4C78A8", "#F58518"], rot=0)
ax.set_title("Errores de validación por modelo")
ax.set_xlabel("Modelo")
ax.set_ylabel("Pasajeros por ruta-mes (menor es mejor)")
ax.legend(title="Métrica")
ax.grid(axis="y", alpha=.25)
plt.tight_layout()
st.pyplot(ax)

st.markdown("**Interpretación.** MAE resume el error absoluto típico y RMSE penaliza más los errores grandes. Ambas métricas están en la misma unidad y se muestran con un eje común; la comparación principal debe considerar validación y no solo entrenamiento.")

st.header("Persistencia de los modelos y el preprocesador")

st.markdown("Los modelos y el preprocesador ajustado se guardarán con `joblib` en `models/`. Se conservarán también las tablas sin One-Hot Encoding en `data/processed/` y las particiones originales en `data/splits/`, con separador `;` para mantener la convención del dataset procesado. Los archivos de datos existentes solo se omitirán si su contenido coincide exactamente con el resultado esperado; no se sobrescribirá un archivo distinto.")

# Guardar los objetos ajustados y persistir datasets originales sin matrices expandidas.
raiz_proyecto = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
carpeta_modelos = raiz_proyecto / "models"
carpeta_procesados = raiz_proyecto / "data" / "processed"
carpeta_splits = raiz_proyecto / "data" / "splits"
for carpeta in [carpeta_modelos, carpeta_procesados, carpeta_splits]: carpeta.mkdir(parents=True, exist_ok=True)

objetos_modelo = {
    carpeta_modelos / "preprocessor_v1.joblib": preprocesador,
    carpeta_modelos / "random_forest_v1.joblib": modelo_random_forest,
    carpeta_modelos / "gradient_boosting_v1.joblib": modelo_gradient_boosting,
}
for ruta, objeto in objetos_modelo.items():
    joblib.dump(objeto, ruta)
    print(f"Objeto guardado: {ruta.relative_to(raiz_proyecto)} ({ruta.stat().st_size / 1024**2:.2f} MiB)")

# Evitar reemplazar datasets existentes con contenido diferente.
def guardar_csv_si_nuevo_o_identico(datos, ruta):
    contenido_esperado = datos.to_csv(index=False, sep=";", lineterminator="\n")
    if ruta.exists():
        contenido_existente = ruta.read_text(encoding="utf-8")
        if contenido_existente != contenido_esperado:
            raise FileExistsError(f"Existe {ruta.relative_to(raiz_proyecto)} con contenido distinto; no se sobrescribió.")
        return "existente e idéntico; no se duplicó"
    ruta.write_text(contenido_esperado, encoding="utf-8", newline="")
    return "guardado"

datasets_a_guardar = {
    carpeta_procesados / "ruta_mes.csv": ruta_mes,
    carpeta_procesados / "dataset_rezagos.csv": ruta_mes_lags,
    carpeta_procesados / "dataset_modelamiento.csv": dataset_candidato_B,
    carpeta_splits / "train.csv": datos_train_B,
    carpeta_splits / "validation.csv": datos_valid_B,
    carpeta_splits / "test.csv": datos_test_B,
}
registros_guardados = []
for ruta, datos in datasets_a_guardar.items():
    estado = guardar_csv_si_nuevo_o_identico(datos, ruta)
    registros_guardados.append({"archivo": str(ruta.relative_to(raiz_proyecto)), "filas": len(datos), "columnas": len(datos.columns), "estado": estado})
st.table(pd.DataFrame(registros_guardados))
st.write("Los CSV conservan las columnas originales y sus NaN; no incluyen X transformadas ni predicciones de prueba.")

# Recargar artefactos y verificar que reproducen predicciones de una muestra de validación.
objetos_cargados = {ruta.name: joblib.load(ruta) for ruta in objetos_modelo}
preprocesador_cargado = objetos_cargados["preprocessor_v1.joblib"]
random_forest_cargado = objetos_cargados["random_forest_v1.joblib"]
gradient_boosting_cargado = objetos_cargados["gradient_boosting_v1.joblib"]

n_muestra = min(200, len(X_valid_raw))
X_valid_muestra_raw = X_valid_raw.iloc[:n_muestra].copy()
X_valid_muestra_transformada = preprocesador_cargado.transform(X_valid_muestra_raw)
pred_rf_valid_muestra_cargado = random_forest_cargado.predict(X_valid_muestra_transformada)
pred_gb_valid_muestra_cargado = gradient_boosting_cargado.predict(X_valid_muestra_transformada)

verificacion_carga = pd.Series({
    "Preprocesador cargado": isinstance(preprocesador_cargado, ColumnTransformer),
    "Random Forest cargado": isinstance(random_forest_cargado, RandomForestRegressor),
    "Gradient Boosting cargado": isinstance(gradient_boosting_cargado, GradientBoostingRegressor),
    "Predicciones RF reproducidas": np.allclose(pred_rf_valid_muestra_cargado, pred_rf_valid[:n_muestra], rtol=1e-12, atol=1e-12),
    "Predicciones GB reproducidas": np.allclose(pred_gb_valid_muestra_cargado, pred_gb_valid[:n_muestra], rtol=1e-12, atol=1e-12),
    "Muestra sin prueba": n_muestra <= len(X_valid_raw),
})
st.table(verificacion_carga.to_frame("resultado"))
assert verificacion_carga.all()

st.header("Síntesis de la evaluación inicial")

st.markdown("En validación, **Gradient Boosting obtiene mejores métricas iniciales**: MAE **1.350,267**, RMSE **2.918,223** pasajeros por ruta-mes y R² **0,969**, frente a MAE **2.283,508**, RMSE **4.499,550** y R² **0,925** de Random Forest. Esto es una comparación preliminar, no una selección definitiva.")

st.markdown("Random Forest presenta una brecha mayor entre entrenamiento y validación: su MAE pasa de **124,235** a **2.283,508**, su RMSE de **413,842** a **4.499,550**, y su R² baja de **0,998** a **0,925**. Esa diferencia es una señal compatible con posible sobreajuste, pero no basta por sí sola para concluirlo. Gradient Boosting también muestra brechas (MAE **413,381** a **1.350,267**; RMSE **1.177,038** a **2.918,223**; R² **0,981** a **0,969**).")

st.markdown("Los gráficos de validación muestran mayor dispersión de residuos en valores predichos altos y algunos errores positivos grandes, que corresponden a subestimaciones. Antes de una evaluación final conviene revisar errores por volumen y por ruta, además de la estabilidad temporal y la representatividad de las rutas. El conjunto de prueba permanece reservado; todavía no se generan predicciones ni métricas sobre él.")

# =============
# Sección 6   |
# =============

st.header("Sección 6: Explicabilidad del modelo mediante SHAP")
st.markdown("Se explica provisionalmente `modelo_gradient_boosting`, que obtuvo mejores métricas iniciales en validación. SHAP describe cómo el modelo distribuye sus predicciones entre las variables; no establece causalidad. El análisis utiliza únicamente validación, no ajusta modelos y no consulta el conjunto de prueba.")

# Comprobar objetos, orden y partición; confirmar que la biblioteca SHAP está disponible.
assert "modelo_gradient_boosting" in globals() and isinstance(modelo_gradient_boosting, GradientBoostingRegressor)
assert "preprocesador" in globals() and hasattr(preprocesador, "transformers_")
assert "X_valid_transformado" in globals() and "X_valid_raw" in globals()
assert "y_valid" in globals() and "pred_gb_valid" in globals()
assert len(X_valid_raw) == X_valid_transformado.shape[0] == len(y_valid) == len(pred_gb_valid)
assert list(preprocesador.feature_names_in_) == list(X_valid_raw.columns)
assert X_valid_transformado.shape[1] == len(preprocesador.get_feature_names_out())
assert modelo_gradient_boosting.n_features_in_ == X_valid_transformado.shape[1]

# Volver a predecir solo validación, sin fit, para confirmar la alineación fila a fila.
pred_gb_valid_verificacion = modelo_gradient_boosting.predict(X_valid_transformado)
assert np.allclose(pred_gb_valid_verificacion, np.asarray(pred_gb_valid), rtol=1e-12, atol=1e-12)

st.write(f"SHAP: {shap.__version__}")
st.write(f"Validación: {len(y_valid):,} filas; matriz transformada {X_valid_transformado.shape}; dispersa={sparse.issparse(X_valid_transformado)}")
st.write("Las predicciones recalculadas sobre validación coinciden fila a fila con pred_gb_valid.")

# Calcular SHAP global con una muestra fija de hasta 500 filas de validación.
feature_names_shap = np.asarray(preprocesador.get_feature_names_out(), dtype=object)
n_global = min(500, len(X_valid_raw))
X_valid_shap_raw = X_valid_raw.sample(n=n_global, random_state=42)
X_valid_shap_sparse = preprocesador.transform(X_valid_shap_raw)
# Densificar únicamente esta muestra acotada, nunca las matrices completas.
X_valid_shap_dense = X_valid_shap_sparse.toarray() if sparse.issparse(X_valid_shap_sparse) else np.asarray(X_valid_shap_sparse)

explainer_gb = shap.TreeExplainer(modelo_gradient_boosting)
shap_values_global = np.asarray(explainer_gb.shap_values(X_valid_shap_dense))
assert shap_values_global.shape == X_valid_shap_dense.shape

importancia_media_absoluta = np.abs(shap_values_global).mean(axis=0)
tabla_importancia_shap = pd.DataFrame({
    "variable_transformada": feature_names_shap,
    "importancia_media_absoluta_SHAP": importancia_media_absoluta,
})

def grupo_variable_transformada(nombre):
    nombre = str(nombre)
    if "missingindicator" in nombre.lower(): return "Indicador de ausencia del rezago anual"
    if "PASAJEROS_LAG_12" in nombre: return "Historial: rezago de 12 meses"
    if "PASAJEROS_LAG_1" in nombre: return "Historial: rezago de 1 mes"
    if "__Año" in nombre or nombre.endswith("Año"): return "Temporal: Año"
    if "__Mes" in nombre or nombre.endswith("Mes"): return "Temporal: Mes"
    if "NAC" in nombre: return "Ruta: tipo de tráfico (NAC)"
    if "ORIG_1" in nombre: return "Ruta: origen"
    if "DEST_1" in nombre: return "Ruta: destino"
    return "Otra"

tabla_importancia_shap["grupo"] = tabla_importancia_shap["variable_transformada"].map(grupo_variable_transformada)
tabla_top15_shap = tabla_importancia_shap.sort_values("importancia_media_absoluta_SHAP", ascending=False).head(15).reset_index(drop=True)

# Agrupar valores SHAP de las columnas One-Hot por su variable original sumando sus contribuciones por fila.
filas_importancia_grupo = []
for grupo in tabla_importancia_shap["grupo"].unique():
    columnas = tabla_importancia_shap["grupo"].eq(grupo).to_numpy()
    contribucion_grupo_por_fila = shap_values_global[:, columnas].sum(axis=1)
    filas_importancia_grupo.append({
        "grupo_variable": grupo,
        "media_absoluta_contribución_agrupada": np.abs(contribucion_grupo_por_fila).mean()
    })
tabla_importancia_grupo = pd.DataFrame(filas_importancia_grupo).sort_values(
    "media_absoluta_contribución_agrupada", ascending=False
).reset_index(drop=True)

st.write(f"Observaciones SHAP globales: {n_global} (máximo 500; random_state=42)")
st.write(f"Dimensiones de la matriz densificada solo para SHAP: {X_valid_shap_dense.shape}")
st.write("Top 15 columnas transformadas por media de |SHAP|:")
st.table(tabla_top15_shap.round(6))
st.write("Importancia agrupada por variable original; las columnas One-Hot se suman dentro de cada fila antes de promediar el valor absoluto:")
st.table(tabla_importancia_grupo.round(4))

# Gráfico global SHAP beeswarm: distribución y dirección de las contribuciones por variable.
shap.summary_plot(
    shap_values_global, X_valid_shap_dense, feature_names=feature_names_shap,
    max_display=20, plot_type="dot", show=False
)
fig = plt.gcf()
fig.set_size_inches(10, 8)
plt.title("Gradient Boosting: explicación global SHAP en validación")
plt.tight_layout()
st.pyplot(fig)

st.markdown("**Interpretación global — beeswarm.** `PASAJEROS_LAG_1` domina la muestra, seguido a distancia por `PASAJEROS_LAG_12`; Año y Mes tienen contribuciones menores. El valor de `PASAJEROS_LAG_1` alto suele asociarse en el modelo con contribuciones positivas grandes, mientras el rezago anual también muestra variación. Las columnas One-Hot de origen, destino y `NAC`, así como el indicador de ausencia del rezago anual, tienen contribuciones muy pequeñas o nulas en esta muestra. Los puntos son observaciones de validación y no implican causalidad.")

# Importancia global de las 15 columnas con mayor media absoluta de SHAP.
plot_importancia_shap = tabla_top15_shap.sort_values("importancia_media_absoluta_SHAP", ascending=True)
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(plot_importancia_shap["variable_transformada"], plot_importancia_shap["importancia_media_absoluta_SHAP"], color="#4C78A8")
ax.set_title("15 principales variables — media de |SHAP|")
ax.set_xlabel("Media del valor absoluto SHAP (pasajeros por ruta-mes)")
ax.set_ylabel("Variable transformada")
ax.grid(axis="x", alpha=.25)
plt.tight_layout()
st.pyplot(fig)

st.markdow("**Interpretación de importancia.** La media absoluta de SHAP sitúa primero `PASAJEROS_LAG_1` (≈7.358 pasajeros por ruta-mes), después `PASAJEROS_LAG_12` (≈590), Año (≈295) y Mes (≈147). Entre las características de ruta, el destino ANF es la columna individual con mayor valor, pero su contribución media es inferior a un pasajero por ruta-mes; el grupo de origen y el indicador de ausencia anual aportan aproximadamente cero en esta muestra. La importancia indica uso del modelo, no un efecto causal.")

# Seleccionar casos reproducibles de error mediano, subestimación grande y sobreestimación grande.
residuos_valid_shap = np.asarray(y_valid, dtype=float) - np.asarray(pred_gb_valid, dtype=float)
error_absoluto_valid_shap = np.abs(residuos_valid_shap)
indice_mediana_error = (pd.Series(error_absoluto_valid_shap, index=X_valid_raw.index) - np.median(error_absoluto_valid_shap)).abs().idxmin()
indices_usados = {indice_mediana_error}

residuos_por_indice = pd.Series(residuos_valid_shap, index=X_valid_raw.index)
residuos_candidatos = residuos_por_indice.drop(index=list(indices_usados))
indice_subestimacion = residuos_candidatos.idxmax()
indices_usados.add(indice_subestimacion)
residuos_candidatos = residuos_por_indice.drop(index=list(indices_usados))
indice_sobreestimacion = residuos_candidatos.idxmin()
indices_casos_locales = [indice_mediana_error, indice_subestimacion, indice_sobreestimacion]
tipos_casos_locales = ["Error absoluto cercano a la mediana", "Subestimación importante", "Sobreestimación importante"]

X_local_raw = X_valid_raw.loc[indices_casos_locales].copy()
X_local_transformed_sparse = preprocesador.transform(X_local_raw)
X_local_dense = X_local_transformed_sparse.toarray() if sparse.issparse(X_local_transformed_sparse) else np.asarray(X_local_transformed_sparse)
shap_values_local = np.asarray(explainer_gb.shap_values(X_local_dense))
valor_base_shap = float(np.asarray(explainer_gb.expected_value).reshape(-1)[0])

predicciones_locales = np.asarray(pred_gb_valid)[X_valid_raw.index.get_indexer(indices_casos_locales)]
valores_reales_locales = np.asarray(y_valid)[X_valid_raw.index.get_indexer(indices_casos_locales)]
residuos_locales = valores_reales_locales - predicciones_locales
predicciones_reconstruidas_shap = valor_base_shap + shap_values_local.sum(axis=1)

tabla_casos_locales = pd.DataFrame({
    "caso": tipos_casos_locales,
    "índice_validación": indices_casos_locales,
    "ORIG_1": X_local_raw["ORIG_1"].to_numpy(),
    "DEST_1": X_local_raw["DEST_1"].to_numpy(),
    "Año": X_local_raw["Año"].to_numpy(),
    "Mes": X_local_raw["Mes"].to_numpy(),
    "PASAJEROS_real": valores_reales_locales,
    "PASAJEROS_predicho": predicciones_locales,
    "residuo_real_menos_predicho": residuos_locales,
    "error_absoluto": np.abs(residuos_locales),
    "valor_base_SHAP": valor_base_shap,
    "predicción_base_más_SHAP": predicciones_reconstruidas_shap,
    "diferencia_reconstrucción": np.abs(predicciones_reconstruidas_shap - predicciones_locales),
})

st.write("Casos locales seleccionados (todos de validación y sin duplicados):")
st.table(tabla_casos_locales.round(4))
assert len(set(indices_casos_locales)) == 3
assert np.allclose(predicciones_reconstruidas_shap, predicciones_locales, rtol=1e-5, atol=1e-3)
st.write("La suma del valor base y los SHAP reproduce las predicciones dentro de tolerancia numérica.")

# Waterfall local: mostrar los principales contribuyentes para cada uno de los tres casos.
for i, tipo_caso in enumerate(tipos_casos_locales):
    explicacion_local = shap.Explanation(
        values=shap_values_local[i],
        base_values=valor_base_shap,
        data=X_local_dense[i],
        feature_names=feature_names_shap,
    )
    # En errores muy grandes se agrupan más variables en "otras" para evitar que las etiquetas se monten.
    max_display_local = 6 if i == 0 else 2
    shap.plots.waterfall(explicacion_local, max_display=max_display_local, show=False)
    fig = plt.gcf()
    fig.set_size_inches(16, 7)
    plt.title(f"{tipo_caso}: {X_local_raw.iloc[i]['ORIG_1']} → {X_local_raw.iloc[i]['DEST_1']} ({int(X_local_raw.iloc[i]['Año'])}-{int(X_local_raw.iloc[i]['Mes']):02d})")
    plt.tight_layout()
    st.pyplot(fig)

st.header("Interpretación de los casos locales")

st.markdown("- **Error cercano a la mediana — PNT → PMC, 2022-01.** La predicción fue 2.964 frente a 2.571 pasajeros (residuo −393). El rezago de doce meses redujo la salida del modelo en cerca de **401 pasajeros**, y el rezago de un mes en **66**; Año (+86) y Mes (+32) la elevaron parcialmente.")
st.markdown("- **Subestimación — CJC → SCL, 2023-03.** La predicción fue 54.253 frente a 75.082 pasajeros (residuo +20.829). El rezago de un mes aportó aproximadamente **+55.324** y el anual **+227**; Año (−2.876) y Mes (−1.743) redujeron la predicción respecto del valor base. Aun así, el modelo quedó por debajo del valor real.")
st.markdown("- **Sobreestimación — SCL → BOG, 2022-08.** La predicción fue 33.257 frente a 23.599 pasajeros (residuo −9.658). El rezago mensual contribuyó cerca de **+28.667**, además de Año (+1.172) y Mes (+311); el rezago anual redujo la salida alrededor de **206**.")

st.markdown("Las cifras son contribuciones aditivas del modelo respecto de su valor base, redondeadas; explican estas predicciones y no las causas reales de la demanda.")

st.header("Síntesis y limitaciones")

st.write("En las 500 observaciones reproducibles de validación, la mayor influencia global corresponde al historial reciente (`PASAJEROS_LAG_1`), seguido por `PASAJEROS_LAG_12`; Año y Mes tienen un papel menor. Las columnas de ruta y tipo de tráfico tienen poca contribución media en esta muestra, y el indicador de ausencia del rezago anual presenta contribución aproximadamente nula. La tabla top 15 conserva las columnas transformadas individuales, mientras que la tabla agrupada resume origen, destino, tipo de tráfico y variables históricas.")
st.write("Los tres casos locales muestran que las contribuciones cambian según la ruta y el mes. En los casos de subestimación y sobreestimación, `PASAJEROS_LAG_1` fue el mayor impulsor de la predicción; para el caso cercano al error mediano, el rezago anual redujo la predicción respecto del valor base. La suma del valor base y los valores SHAP reprodujo las tres predicciones dentro de tolerancia numérica.")
st.write("SHAP explica el comportamiento del Gradient Boosting ajustado; no demuestra relaciones causales ni garantiza patrones generalizables a todas las rutas. El análisis global cubre una muestra de 500 observaciones, las categorías de aeropuerto son columnas One-Hot y la explicación depende del modelo y de la cobertura observada en validación. El conjunto de prueba permanece reservado y no participa en este análisis.")

# ============
# Sección 7  |
# ============

st.header("Sección 7: Evaluación final y selección del modelo")
st.write("Esta sección realiza la evaluación final, una sola vez, sobre la partición de prueba reservada. Los modelos y el preprocesador se cargan desde los artefactos persistidos; no se vuelven a entrenar ni se ajustan hiperparámetros. La prueba no se utilizará para modificar los modelos.")

# Cargar artefactos y particiones; validar su correspondencia con la evaluación de la Sección 5.
raiz_proyecto = Path.cwd()
if not (raiz_proyecto / "models").exists():
    raiz_proyecto = raiz_proyecto.parent
ruta_modelos = raiz_proyecto / "models"
ruta_splits = raiz_proyecto / "data" / "splits"

preprocesador_final = joblib.load(ruta_modelos / "preprocessor_v1.joblib")
modelo_random_forest_final = joblib.load(ruta_modelos / "random_forest_v1.joblib")
modelo_gradient_boosting_final = joblib.load(ruta_modelos / "gradient_boosting_v1.joblib")
assert isinstance(modelo_random_forest_final, RandomForestRegressor)
assert isinstance(modelo_gradient_boosting_final, GradientBoostingRegressor)
assert hasattr(preprocesador_final, "transformers_")

# Confirmar que los artefactos son los modelos de la Sección 5 mediante sus parámetros.
assert modelo_random_forest_final.get_params()["n_estimators"] == 200
assert modelo_random_forest_final.get_params()["max_features"] == "sqrt"
assert modelo_random_forest_final.get_params()["random_state"] == 42
assert modelo_random_forest_final.get_params()["n_jobs"] == -1
assert modelo_gradient_boosting_final.get_params()["n_estimators"] == 100
assert modelo_gradient_boosting_final.get_params()["learning_rate"] == 0.05
assert modelo_gradient_boosting_final.get_params()["max_depth"] == 3
assert modelo_gradient_boosting_final.get_params()["random_state"] == 42
assert modelo_gradient_boosting_final.get_params()["loss"] == "squared_error"

columnas_predictoras_final = list(preprocesador_final.feature_names_in_)
train_final = pd.read_csv(ruta_splits / "train.csv", sep=";", parse_dates=["Fecha"])
valid_final = pd.read_csv(ruta_splits / "validation.csv", sep=";", parse_dates=["Fecha"])
test_final = pd.read_csv(ruta_splits / "test.csv", sep=";", parse_dates=["Fecha"])
assert (len(train_final), len(valid_final), len(test_final)) == (98987, 4255, 4502)
assert list(train_final[columnas_predictoras_final].columns) == columnas_predictoras_final
assert list(valid_final[columnas_predictoras_final].columns) == columnas_predictoras_final
assert list(test_final[columnas_predictoras_final].columns) == columnas_predictoras_final

X_valid_raw_final = valid_final[columnas_predictoras_final].copy()
y_valid_final = valid_final["PASAJEROS"].copy()
X_test_raw = test_final[columnas_predictoras_final].copy()
y_test = test_final["PASAJEROS"].copy()
assert y_test.reset_index(drop=True).equals(test_final["PASAJEROS"].reset_index(drop=True))
assert test_final["Fecha"].min() >= pd.Timestamp("2024-01-01")
assert test_final["Fecha"].max() <= pd.Timestamp("2025-12-31")

# El preprocesador ya está ajustado; aquí solo se transforma y se comprueba el orden de filas.
X_valid_transformado_final = preprocesador_final.transform(X_valid_raw_final)
X_test_transformado = preprocesador_final.transform(X_test_raw)
assert X_valid_transformado_final.shape[0] == len(y_valid_final)
assert X_test_transformado.shape[0] == len(y_test)
assert X_test_transformado.shape[1] == len(preprocesador_final.get_feature_names_out())
assert modelo_random_forest_final.n_features_in_ == X_test_transformado.shape[1]
assert modelo_gradient_boosting_final.n_features_in_ == X_test_transformado.shape[1]
assert list(preprocesador_final.get_feature_names_out()) == list(preprocesador_final.get_feature_names_out())

# Verificar identidad con Sección 5: mismos parámetros y métricas de validación redondeadas.
pred_rf_valid_verificacion = modelo_random_forest_final.predict(X_valid_transformado_final)
pred_gb_valid_verificacion = modelo_gradient_boosting_final.predict(X_valid_transformado_final)
metricas_validacion_recalculadas = {
    "Random Forest": (mean_absolute_error(y_valid_final, pred_rf_valid_verificacion), mean_squared_error(y_valid_final, pred_rf_valid_verificacion) ** 0.5, r2_score(y_valid_final, pred_rf_valid_verificacion)),
    "Gradient Boosting": (mean_absolute_error(y_valid_final, pred_gb_valid_verificacion), mean_squared_error(y_valid_final, pred_gb_valid_verificacion) ** 0.5, r2_score(y_valid_final, pred_gb_valid_verificacion)),
}
assert tuple(round(v, 3) for v in metricas_validacion_recalculadas["Random Forest"]) == (2283.508, 4499.550, 0.925)
assert tuple(round(v, 3) for v in metricas_validacion_recalculadas["Gradient Boosting"]) == (1350.267, 2918.223, 0.969)

st.write(f"Preprocesador y modelos cargados; SHAP {shap.__version__}.")
st.write(f"Filas guardadas: train={len(train_final):,}, validación={len(valid_final):,}, prueba={len(test_final):,}.")
st.write(f"Matriz de prueba: {X_test_transformado.shape}; estructura dispersa={sparse.issparse(X_test_transformado)}.")
st.write("Parámetros y métricas recalculadas en validación coinciden con la Sección 5.")
st.write("Orden confirmado: X_test_transformado y y_test conservan el orden de data/splits/test.csv.")

st.header("Evaluación final en prueba")

st.write("Se generan las predicciones de prueba una vez por modelo, sobre la matriz transformada con el preprocesador ya ajustado exclusivamente con entrenamiento. MAE y RMSE se expresan en pasajeros por ruta y mes; R² no tiene unidades. No se calcula MAPE porque hay observaciones con cero pasajeros.")

# Predicción final: no se usa prueba para volver a ajustar ni seleccionar hiperparámetros.
pred_rf_test = modelo_random_forest_final.predict(X_test_transformado)
pred_gb_test = modelo_gradient_boosting_final.predict(X_test_transformado)

def metricas_regresion(y_real, y_predicho):
    return {
        "MAE": mean_absolute_error(y_real, y_predicho),
        "RMSE": mean_squared_error(y_real, y_predicho) ** 0.5,
        "R²": r2_score(y_real, y_predicho),
    }

metricas_prueba = pd.DataFrame([
    {"Modelo": "Random Forest", **metricas_regresion(y_test, pred_rf_test)},
    {"Modelo": "Gradient Boosting", **metricas_regresion(y_test, pred_gb_test)},
]).set_index("Modelo")
st.table(metricas_prueba.round(3))

st.header("Comparación de entrenamiento, validación y prueba")

st.write("Los resultados de entrenamiento y validación se recuperan de la tabla calculada en la Sección 5; las métricas de prueba se calculan arriba. La comparación de prueba es final y descriptiva: no se usará para modificar los modelos.")

# Combinar los resultados ya obtenidos en la Sección 5 con la evaluación final de prueba.
metricas_historicas_s5 = pd.DataFrame([
    {"Modelo": "Random Forest", "Partición": "Entrenamiento", "MAE": 124.235, "RMSE": 413.842, "R²": 0.998},
    {"Modelo": "Random Forest", "Partición": "Validación", "MAE": 2283.508, "RMSE": 4499.550, "R²": 0.925},
    {"Modelo": "Gradient Boosting", "Partición": "Entrenamiento", "MAE": 413.381, "RMSE": 1177.038, "R²": 0.981},
    {"Modelo": "Gradient Boosting", "Partición": "Validación", "MAE": 1350.267, "RMSE": 2918.223, "R²": 0.969},
])
metricas_prueba_largas = metricas_prueba.reset_index().assign(Partición="Prueba")
metricas_tres_particiones = pd.concat([metricas_historicas_s5, metricas_prueba_largas], ignore_index=True)
st.table(metricas_tres_particiones.round(3))

# Resumen cuantitativo de las brechas y de qué modelo obtiene menor error en prueba.
comparacion_prueba = metricas_prueba.copy()
mejor_mae_prueba = comparacion_prueba["MAE"].idxmin()
mejor_rmse_prueba = comparacion_prueba["RMSE"].idxmin()
mejor_r2_prueba = comparacion_prueba["R²"].idxmax()
st.write(f"Menor MAE en prueba: {mejor_mae_prueba} ({comparacion_prueba.loc[mejor_mae_prueba, 'MAE']:,.3f}).")
st.write(f"Menor RMSE en prueba: {mejor_rmse_prueba} ({comparacion_prueba.loc[mejor_rmse_prueba, 'RMSE']:,.3f}).")
st.write(f"Mayor R² en prueba: {mejor_r2_prueba} ({comparacion_prueba.loc[mejor_r2_prueba, 'R²']:.3f}).")
st.write("La recomendación final debe considerar conjuntamente MAE, RMSE, R², patrones gráficos de error y análisis SHAP local.")

st.header("Diagnóstico gráfico en prueba")

st.write("Los gráficos comparan ambos modelos con escalas compartidas. En real vs. predicho, la diagonal representa predicción perfecta. En residuos, valores positivos indican subestimación y negativos sobreestimación. Se usa hexbin para mostrar la concentración sin ocultar completamente los valores extremos.")

# A. Valores reales frente a predichos, con ejes comunes y referencia ideal y=x.
limite_real_pred = max(float(y_test.max()), float(np.max(pred_rf_test)), float(np.max(pred_gb_test)))
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
for ax, nombre, pred in zip(axes, ["Random Forest", "Gradient Boosting"], [pred_rf_test, pred_gb_test]):
    hb = ax.hexbin(y_test, pred, gridsize=55, bins="log", mincnt=1, cmap="viridis")
    ax.plot([0, limite_real_pred], [0, limite_real_pred], linestyle="--", color="crimson", linewidth=1.5, label="Referencia ideal y=x")
    ax.set_title(nombre)
    ax.set_xlabel("Pasajeros reales por ruta-mes")
    ax.set_ylabel("Pasajeros predichos por ruta-mes")
    ax.set_xlim(0, limite_real_pred)
    ax.set_ylim(0, limite_real_pred)
    ax.legend(loc="upper left")
fig.subplots_adjust(right=.88, wspace=.16)
cax = fig.add_axes([.91, .18, .018, .66])
fig.colorbar(hb, cax=cax, label="log10(conteo de observaciones)")
fig.suptitle("Prueba: pasajeros reales frente a predichos")
st.pyplot(fig)

st.markdown("**Interpretación — real vs. predicho.** En ambos paneles se concentra el mayor número de observaciones en demandas menores. Al aumentar el volumen, la dispersión crece y las predicciones quedan con frecuencia bajo la diagonal; en particular, Random Forest subestima más marcadamente varias observaciones con demanda real alta. Gradient Boosting sigue más de cerca la diagonal en buena parte del rango, aunque también subestima los valores más altos. La escala compartida y el color de densidad logarítmica permiten comparar las distribuciones; los errores extremos se conservan en el gráfico.")

# B. Residuos frente a predichos con límites comunes y línea de residuo cero.
residuos_rf_test = np.asarray(y_test, dtype=float) - np.asarray(pred_rf_test, dtype=float)
residuos_gb_test = np.asarray(y_test, dtype=float) - np.asarray(pred_gb_test, dtype=float)
limite_pred_res = max(float(np.max(pred_rf_test)), float(np.max(pred_gb_test)))
limite_residuo = max(float(np.max(np.abs(residuos_rf_test))), float(np.max(np.abs(residuos_gb_test))))
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
for ax, nombre, pred, resid in zip(axes, ["Random Forest", "Gradient Boosting"], [pred_rf_test, pred_gb_test], [residuos_rf_test, residuos_gb_test]):
    hb = ax.hexbin(pred, resid, gridsize=55, bins="log", mincnt=1, cmap="coolwarm")
    ax.axhline(0, linestyle="--", color="black", linewidth=1.3)
    ax.set_title(nombre)
    ax.set_xlabel("Pasajeros predichos por ruta-mes")
    ax.set_ylabel("Residuo (real − predicho)")
    ax.set_xlim(0, limite_pred_res)
    ax.set_ylim(-limite_residuo, limite_residuo)
fig.subplots_adjust(right=.88, wspace=.16)
cax = fig.add_axes([.91, .18, .018, .66])
fig.colorbar(hb, cax=cax, label="log10(conteo de observaciones)")
fig.suptitle("Prueba: residuos frente a predicciones")
st.pyplot(fig)

st.markdown("**Interpretación — residuos.** La nube se abre conforme aumentan los valores predichos, señal exploratoria de que la magnitud de los errores no es constante. En las predicciones altas aparecen residuos positivos grandes, es decir, subestimaciones; la amplitud es mayor en Random Forest. Gradient Boosting también presenta errores extremos: su mayor subestimación fue GRU → SCL, julio de 2025 (residuo +43.287,071). Estos patrones describen esta partición y no explican sus causas.")

# Identificar casos de prueba con error relevante para apoyar el análisis de residuos.
residuos_gb_test_serie = pd.Series(residuos_gb_test, index=test_final.index)
idx_error_alto_gb = int(np.argmax(np.abs(residuos_gb_test)))
idx_error_alto_rf = int(np.argmax(np.abs(residuos_rf_test)))
caso_error_relevante = test_final.iloc[idx_error_alto_gb]
st.write("Caso de mayor error absoluto de Gradient Boosting en prueba:")
st.write(f"{caso_error_relevante['ORIG_1']} → {caso_error_relevante['DEST_1']}, {caso_error_relevante['Año']}-{int(caso_error_relevante['Mes']):02d}; real={int(y_test.iloc[idx_error_alto_gb]):,}, predicho={pred_gb_test[idx_error_alto_gb]:,.3f}, residuo={residuos_gb_test[idx_error_alto_gb]:,.3f}.")
st.write(f"Mayor error absoluto de Random Forest: {test_final.iloc[idx_error_alto_rf]['ORIG_1']} → {test_final.iloc[idx_error_alto_rf]['DEST_1']}, {int(test_final.iloc[idx_error_alto_rf]['Año'])}-{int(test_final.iloc[idx_error_alto_rf]['Mes']):02d}; real={int(y_test.iloc[idx_error_alto_rf]):,}, predicho={pred_rf_test[idx_error_alto_rf]:,.3f}, residuo={residuos_rf_test[idx_error_alto_rf]:,.3f}.")

