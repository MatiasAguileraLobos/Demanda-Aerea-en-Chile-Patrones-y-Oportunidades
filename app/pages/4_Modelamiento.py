from __future__ import annotations

from datetime import date

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_loader import (
    load_modeling_splits,
    load_route_month,
    load_saved_model_assets,
)


st.set_page_config(
    page_title="Modelo y pronóstico · Demanda Aérea",
    page_icon="✈️",
    layout="wide",
)


def fmt_num(value: float, decimals: int = 0) -> str:
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def get_metrics(y_true: np.ndarray, y_pred: np.ndarray, mape_mask: np.ndarray) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R²": r2_score(y_true, y_pred),
        "MAPE (%)": float(np.mean(np.abs((y_true[mape_mask] - y_pred[mape_mask]) / y_true[mape_mask])) * 100)
        if mape_mask.any() else np.nan,
    }


def exact_lag(history: pd.Series, origin: str, destination: str, target_date: pd.Timestamp, months: int):
    observed_date = target_date - pd.DateOffset(months=months)
    key = (origin, destination, observed_date)
    try:
        return float(history.loc[key]), observed_date
    except KeyError:
        return None, observed_date


def make_prediction_plot(y_true: np.ndarray, predictions: dict[str, np.ndarray]) -> go.Figure:
    lower = float(min(0.0, *(np.min(values) for values in predictions.values())))
    upper = float(max(np.max(y_true), *(np.max(values) for values in predictions.values())))
    colors = {"Gradient Boosting": "#003B5C", "Media de entrenamiento": "#C49A45", "Regresión lineal (lag 1)": "#4F8A8B"}
    figure = make_subplots(rows=1, cols=len(predictions), subplot_titles=list(predictions))
    for column, (name, values) in enumerate(predictions.items(), start=1):
        figure.add_trace(go.Scatter(
            x=y_true, y=values, mode="markers", name=name,
            marker={"size": 6, "opacity": 0.35, "color": colors[name]},
            showlegend=False,
            hovertemplate="Real: %{x:,.0f}<br>Predicción: %{y:,.1f}<extra></extra>",
        ), row=1, col=column)
        figure.add_trace(go.Scatter(x=[lower, upper], y=[lower, upper], mode="lines", name="Referencia ideal",
                                    line={"color": "#B44444", "dash": "dash", "width": 2}, showlegend=column == 1,
                                    hoverinfo="skip"), row=1, col=column)
        figure.update_xaxes(title_text="Pasajeros reales", range=[lower, upper], row=1, col=column)
        figure.update_yaxes(title_text="Pasajeros predichos", range=[lower, upper], row=1, col=column)
    figure.update_layout(title="Prueba · pasajeros reales frente a predichos", height=520,
                         legend_title="Referencia", margin={"t": 85, "b": 45, "l": 45, "r": 25})
    return figure


def make_residual_plot(predictions: dict[str, np.ndarray], residuals: dict[str, np.ndarray]) -> go.Figure:
    colors = {"Gradient Boosting": "#003B5C", "Media de entrenamiento": "#C49A45", "Regresión lineal (lag 1)": "#4F8A8B"}
    x_lower = float(min(np.min(values) for values in predictions.values()))
    x_upper = float(max(np.max(values) for values in predictions.values()))
    y_limit = float(max(np.max(np.abs(values)) for values in residuals.values()))
    figure = make_subplots(rows=1, cols=len(predictions), subplot_titles=list(predictions))
    for column, (name, values) in enumerate(predictions.items(), start=1):
        figure.add_trace(go.Scatter(
            x=values, y=residuals[name], mode="markers", name=name,
            marker={"size": 6, "opacity": 0.35, "color": colors[name]}, showlegend=False,
            hovertemplate="Predicción: %{x:,.1f}<br>Residuo: %{y:,.1f}<extra></extra>",
        ), row=1, col=column)
        figure.add_hline(y=0, line_dash="dash", line_color="#B44444", row=1, col=column)
        figure.update_xaxes(title_text="Pasajeros predichos", range=[x_lower, x_upper], row=1, col=column)
        figure.update_yaxes(title_text="Residuo (real − predicho)", range=[-y_limit, y_limit], row=1, col=column)
    figure.update_layout(title="Prueba · residuos frente a predicción", height=520,
                         margin={"t": 85, "b": 45, "l": 45, "r": 25})
    return figure


def make_metric_plot(metrics: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    colors = {"Gradient Boosting": "#003B5C", "Media de entrenamiento": "#C49A45", "Regresión lineal (lag 1)": "#4F8A8B"}
    for name in metrics.index:
        figure.add_trace(go.Bar(name=name, x=["MAE", "RMSE"], y=[metrics.loc[name, "MAE"], metrics.loc[name, "RMSE"]],
                                marker_color=colors[name], text=[fmt_num(metrics.loc[name, "MAE"]), fmt_num(metrics.loc[name, "RMSE"])],
                                textposition="auto"))
    figure.update_layout(title="Errores en la misma partición de prueba", yaxis_title="Pasajeros por ruta-mes",
                         barmode="group", height=400, legend_title="Método", margin={"t": 60, "b": 40})
    return figure


# La app usa rutas absolutas derivadas del proyecto; no depende del directorio de ejecución.
st.sidebar.page_link("app.py", label="Inicio")
st.sidebar.page_link("pages/1_Contexto.py", label="Contexto y Datos")
st.sidebar.page_link("pages/2_EDA.py", label="EDA")
st.sidebar.page_link("pages/3_Analisis.py", label="Análisis")
st.sidebar.page_link("pages/4_Modelamiento.py", label="Modelo y pronóstico")

st.title("Modelo y pronóstico de pasajeros")
st.markdown(
    "### De los patrones históricos a una estimación mensual por ruta\n"
    "El modelo global estima pasajeros de una ruta direccional en un mes objetivo, "
    "utilizando calendario, ruta e historia observada. La unidad del resultado es **pasajeros por ruta-mes**."
)
st.caption("Proyecto de Visualización · Universidad Técnica Federico Santa María · Fuente de datos: JAC")

with st.container(border=True):
    st.markdown("**Lectura metodológica importante**")
    st.write(
        "La prueba temporal ya se utilizó en la comparación de modelos del proyecto. "
        "La tabla de esta página amplía esa evaluación con dos referencias simples, "
        "pero debe leerse como una comparación retrospectiva; no es una nueva prueba ciega "
        "ni se usará para ajustar el modelo."
    )

try:
    train_df, test_df = load_modeling_splits()
    ruta_mes = load_route_month()
    preprocessor, gradient_boosting = load_saved_model_assets()
except Exception as exc:
    st.error(f"No se pudieron cargar los datos o artefactos del modelo: {exc}")
    st.info("Comprueba que existan los archivos de `data/splits/`, `data/processed/` y `models/` y que las versiones de scikit-learn coincidan con las del entrenamiento.")
    st.stop()

predictors = ["Año", "Mes", "NAC", "ORIG_1", "DEST_1", "PASAJEROS_LAG_1", "PASAJEROS_LAG_12"]
missing = set(predictors + ["PASAJEROS"]) - set(train_df.columns)
if missing or set(predictors + ["PASAJEROS"]) - set(test_df.columns):
    st.error(f"Las particiones no contienen las variables esperadas: {sorted(missing)}")
    st.stop()
if len(test_df) != 4502:
    st.warning(f"La prueba cargada contiene {len(test_df):,} observaciones; el proyecto documentó originalmente 4.502.")
if len(train_df) != 98987:
    st.warning(f"El entrenamiento cargado contiene {len(train_df):,} observaciones; el proyecto documentó originalmente 98.987.")

st.success("Artefactos cargados sin reentrenar Gradient Boosting. La transformación se aplica con el preprocesador ajustado en entrenamiento.")

# Comparación final y dos referencias; el baseline lineal y la media usan solo entrenamiento.
with st.spinner("Calculando las referencias y evaluando los métodos en los mismos casos…"):
    X_train = train_df[predictors].copy()
    y_train = train_df["PASAJEROS"].astype(float).to_numpy()
    X_test = test_df[predictors].copy()
    y_test = test_df["PASAJEROS"].astype(float).to_numpy()
    X_test_transformed = preprocessor.transform(X_test)
    pred_gb = np.asarray(gradient_boosting.predict(X_test_transformed), dtype=float)

    mean_value = float(np.mean(y_train))
    pred_mean = np.full(shape=len(y_test), fill_value=mean_value, dtype=float)

    baseline_linear = LinearRegression()
    baseline_linear.fit(X_train[["PASAJEROS_LAG_1"]], y_train)
    pred_linear = np.asarray(baseline_linear.predict(X_test[["PASAJEROS_LAG_1"]]), dtype=float)

if not (len(pred_gb) == len(pred_mean) == len(pred_linear) == len(y_test)):
    st.error("Las predicciones no conservan el mismo número de observaciones; se detuvo la comparación.")
    st.stop()

predictions = {
    "Gradient Boosting": pred_gb,
    "Media de entrenamiento": pred_mean,
    "Regresión lineal (lag 1)": pred_linear,
}
nonzero_mask = y_test != 0
metric_rows = {name: get_metrics(y_test, values, nonzero_mask) for name, values in predictions.items()}
metrics = pd.DataFrame.from_dict(metric_rows, orient="index")
residuals = {name: y_test - values for name, values in predictions.items()}

tab_compare, tab_live, tab_method = st.tabs(["Comparación en prueba", "Predicción en vivo", "Cómo leer el modelo"])

st.markdown(
    """
    <style>
    div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
        gap: 0.65rem;
        border-bottom: 0;
        padding: 0.35rem 0.15rem 0.7rem 0.15rem;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        height: 2.8rem;
        padding: 0.25rem 1.15rem;
        border: 1px solid #C9D6DF;
        border-bottom: 3px solid #C49A45;
        border-radius: 0.55rem;
        background: #EEF3F6;
        color: #003B5C;
        font-weight: 650;
        transition: background-color 120ms ease, color 120ms ease, transform 120ms ease;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
        background: #DCE8EF;
        transform: translateY(-1px);
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background: #003B5C;
        color: #FFFFFF;
        border-color: #003B5C;
        border-bottom: 3px solid #C49A45;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"]:focus-visible {
        outline: 3px solid #C49A45;
        outline-offset: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with tab_compare:
    st.header("Comparación con referencias simples")
    st.write(
        f"Los tres métodos se comparan sobre las mismas **{len(y_test):,} observaciones** de prueba. "
        "Las referencias se construyen únicamente con entrenamiento: media constante de `PASAJEROS` y "
        "regresión lineal univariable con `PASAJEROS_LAG_1`."
    )
    display_metrics = pd.DataFrame([
        {
            "Método": name,
            "N MAE/RMSE/R²": fmt_num(len(y_test)),
            "N MAPE (y > 0)": fmt_num(int(nonzero_mask.sum())),
            "MAE · pasajeros/ruta-mes": fmt_num(row["MAE"], 3),
            "RMSE · pasajeros/ruta-mes": fmt_num(row["RMSE"], 3),
            "R²": fmt_num(row["R²"], 4),
            "MAPE · % (solo no cero)": f"{fmt_num(row['MAPE (%)'], 2)} %",
        }
        for name, row in metrics.iterrows()
    ])
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)
    st.caption(
        f"MAE, RMSE y R² usan las {len(y_test):,} filas. El MAPE estándar no está definido cuando el valor real es cero; "
        f"por eso se calcula para todos los métodos sobre el mismo subconjunto con `PASAJEROS > 0` ({int(nonzero_mask.sum()):,} filas). "
        "Los registros con cero no se eliminan de las demás métricas."
    )
    gb_metrics = metrics.loc["Gradient Boosting"]
    linear_metrics = metrics.loc["Regresión lineal (lag 1)"]
    if (
        linear_metrics["MAE"] < gb_metrics["MAE"]
        and linear_metrics["RMSE"] < gb_metrics["RMSE"]
        and linear_metrics["R²"] > gb_metrics["R²"]
    ):
        st.warning(
            "**Hallazgo para la interpretación:** la regresión lineal con un solo predictor (`PASAJEROS_LAG_1`) "
            f"supera a Gradient Boosting en esta prueba: MAE {fmt_num(linear_metrics['MAE'], 3)} frente a "
            f"{fmt_num(gb_metrics['MAE'], 3)}, RMSE {fmt_num(linear_metrics['RMSE'], 3)} frente a "
            f"{fmt_num(gb_metrics['RMSE'], 3)} y R² {linear_metrics['R²']:.4f} frente a {gb_metrics['R²']:.4f}. "
            f"En el subconjunto no cero, su MAPE también es menor ({fmt_num(linear_metrics['MAPE (%)'], 2)} % frente a "
            f"{fmt_num(gb_metrics['MAPE (%)'], 2)} %; n={fmt_num(int(nonzero_mask.sum()))}). "
            "Gradient Boosting había sido preferido frente a Random Forest en validación, pero estos resultados no "
            "respaldan afirmar que sea superior a todas las referencias. La prueba ya fue usada en la evaluación "
            "del proyecto: reporta este contraste con transparencia y no ajustes modelos a partir de él."
        )
    st.plotly_chart(make_metric_plot(metrics), use_container_width=True)
    st.plotly_chart(make_prediction_plot(y_test, predictions), use_container_width=True)
    st.plotly_chart(make_residual_plot(predictions, residuals), use_container_width=True)

    row = test_df.reset_index(drop=True).copy()
    row["REAL"] = y_test
    row["PREDICCIÓN_GB"] = pred_gb
    row["RESIDUO_GB"] = y_test - pred_gb
    row["ERROR_ABS_GB"] = np.abs(row["RESIDUO_GB"])
    worst = row.loc[row["ERROR_ABS_GB"].idxmax()]
    st.markdown("#### Error relevante del modelo final")
    st.write(
        f"El mayor error absoluto de Gradient Boosting en esta prueba corresponde a **{worst['ORIG_1']} → {worst['DEST_1']}**, "
        f"{int(worst['Año'])}-{int(worst['Mes']):02d}: real **{fmt_num(worst['REAL'])}**, "
        f"predicción **{fmt_num(worst['PREDICCIÓN_GB'], 3)}**, residuo **{fmt_num(worst['RESIDUO_GB'], 3)}** pasajeros. "
        "Este caso ilustra que el error puede ser alto en observaciones particulares aunque las métricas agregadas sean favorables."
    )

with tab_live:
    st.header("Prueba una estimación mensual")
    st.write(
        "Selecciona una ruta direccional y un mes objetivo. La aplicación busca `PASAJEROS_LAG_1` y "
        "`PASAJEROS_LAG_12` en los meses calendario exactos de esa misma ruta. Si falta el rezago anual, "
        "se conserva como ausente y el preprocesador guardado aplica la mediana aprendida en entrenamiento junto con su indicador."
    )

    if "Fecha" not in ruta_mes:
        ruta_mes["Fecha"] = pd.to_datetime({"year": ruta_mes["Año"], "month": ruta_mes["Mes"], "day": 1})
    else:
        ruta_mes["Fecha"] = pd.to_datetime(ruta_mes["Fecha"])
    ruta_mes["PASAJEROS"] = pd.to_numeric(ruta_mes["PASAJEROS"], errors="coerce")
    history = ruta_mes.set_index(["ORIG_1", "DEST_1", "Fecha"])["PASAJEROS"]
    routes = ruta_mes[["ORIG_1", "DEST_1", "NAC"]].drop_duplicates().sort_values(["ORIG_1", "DEST_1"])
    route_labels = [f"{r.ORIG_1} → {r.DEST_1}" for r in routes.itertuples(index=False)]
    route_lookup = {f"{r.ORIG_1} → {r.DEST_1}": (r.ORIG_1, r.DEST_1, r.NAC) for r in routes.itertuples(index=False)}
    latest_observation = ruta_mes["Fecha"].max()
    next_month = latest_observation + pd.DateOffset(months=1)
    routes_at_latest_month = ruta_mes.loc[
        ruta_mes["Fecha"].eq(latest_observation), ["ORIG_1", "DEST_1"]
    ].sort_values(["ORIG_1", "DEST_1"])
    default_route = f"{routes_at_latest_month.iloc[0]['ORIG_1']} → {routes_at_latest_month.iloc[0]['DEST_1']}"

    selected_route = st.selectbox("Ruta direccional", route_labels, index=route_labels.index(default_route), key="live_route")
    target_date = st.date_input(
        "Mes objetivo",
        value=date(int(next_month.year), int(next_month.month), 1),
        min_value=date(1984, 1, 1), max_value=date(2035, 12, 1),
        help="El día se fija al primero del mes; el modelo utiliza Año y Mes.",
        key="live_target_date",
    )
    ultimo_año_entrenamiento = int(train_df["Año"].max())
    if target_date.year > ultimo_año_entrenamiento:
        st.warning(
            f"El modelo se ajustó con datos hasta {ultimo_año_entrenamiento}. "
            "El periodo seleccionado queda fuera del rango temporal de entrenamiento; "
            "interpreta la salida como una demostración de inferencia, no como una proyección operacional."
        )
    origin, destination, traffic_type = route_lookup[selected_route]
    target_timestamp = pd.Timestamp(target_date.year, target_date.month, 1)
    lag1_default, lag1_date = exact_lag(history, origin, destination, target_timestamp, 1)
    lag12_default, lag12_date = exact_lag(history, origin, destination, target_timestamp, 12)
    lag1_widget_key = f"live_lag1_{origin}_{destination}_{target_date.year}_{target_date.month}"
    lag12_widget_key = f"live_lag12_{origin}_{destination}_{target_date.year}_{target_date.month}"
    lag12_check_key = f"live_has_lag12_{origin}_{destination}_{target_date.year}_{target_date.month}"
    with st.form("live_prediction_form", border=True):
        lag_inputs, lag_context = st.columns([1, 1])
        with lag_context:
            st.markdown(f"**Tipo de tráfico de la ruta:** `{traffic_type}`")
            st.caption(f"Rezago 1 esperado: {lag1_date:%Y-%m} · rezago 12 esperado: {lag12_date:%Y-%m}")
            st.caption("Los rezagos se buscan por coincidencia de ruta y mes calendario exacto. Puedes editar los valores para probar un escenario.")
        with lag_inputs:
            label_lag1 = (
                f"PASAJEROS_LAG_1 · registro observado {lag1_date:%Y-%m}"
                if lag1_default is not None else
                f"PASAJEROS_LAG_1 · falta registro {lag1_date:%Y-%m}; ingresa un valor disponible"
            )
            lag1_value = st.number_input(
                label_lag1, min_value=0.0,
                value=float(lag1_default) if lag1_default is not None else None, step=100.0,
                help="Se precarga el total observado del mes calendario exacto anterior cuando existe. Si falta, solo ingresa un valor si cuentas con un dato disponible; la app no lo convierte en cero.",
                key=lag1_widget_key,
            )
            use_lag12 = st.checkbox(
                f"Usar el registro exacto de {lag12_date:%Y-%m} como lag 12" if lag12_default is not None else f"Sin registro para {lag12_date:%Y-%m} (lag 12)",
                value=lag12_default is not None, disabled=lag12_default is None,
                help="Si existe, puedes desmarcarlo para simular rezago ausente. Si no existe, se mantiene ausente; no se reemplaza por cero.",
                key=lag12_check_key,
            )
            lag12_value = None
            if use_lag12:
                lag12_value = st.number_input(
                    f"Pasajeros observados en {lag12_date:%Y-%m} (lag 12)", min_value=0.0,
                    value=float(lag12_default) if lag12_default is not None else None, step=100.0,
                    key=lag12_widget_key,
                )
        submitted = st.form_submit_button("Calcular predicción", type="primary", use_container_width=True)

    if submitted:
        if lag1_value is None:
            st.error("Para esta formulación se requiere el rezago exacto de un mes. Ingresa un valor disponible para la ruta y el periodo indicados.")
        else:
            live_row = pd.DataFrame([{
                "Año": int(target_date.year), "Mes": int(target_date.month), "NAC": traffic_type,
                "ORIG_1": origin, "DEST_1": destination,
                "PASAJEROS_LAG_1": float(lag1_value),
                "PASAJEROS_LAG_12": float(lag12_value) if use_lag12 and lag12_value is not None else np.nan,
            }], columns=predictors)
            transformed_live = preprocessor.transform(live_row)
            live_prediction = float(gradient_boosting.predict(transformed_live)[0])
            st.divider()
            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric("Pasajeros estimados", fmt_num(live_prediction, 1), help="Estimación para una ruta direccional durante el mes objetivo.")
            with c2:
                st.markdown(f"**{origin} → {destination} · {target_date.year}-{target_date.month:02d}**")
                st.write(
                    f"Gradient Boosting recibió lag 1 = **{fmt_num(float(lag1_value))}** pasajeros y "
                    + (f"lag 12 = **{fmt_num(float(lag12_value))}** pasajeros." if use_lag12 and lag12_value is not None else "lag 12 ausente; se aplicó el preprocesamiento ajustado con entrenamiento.")
                )
            st.info(
                "Es una estimación del modelo, no una garantía ni una medida causal. La predicción depende de los rezagos ingresados, "
                "la historia de las rutas disponibles y el periodo; para categorías o periodos poco representados, la incertidumbre puede ser mayor."
            )

with tab_method:
    st.header("Qué representa esta estimación")
    st.markdown(
        "**Objetivo:** `PASAJEROS`, agregado para una ruta direccional y un mes.\n\n"
        "**Predictores:** año, mes, tipo de tráfico (`NAC`), origen (`ORIG_1`), destino (`DEST_1`), "
        "pasajeros del mes anterior y pasajeros del mismo mes del año anterior.\n\n"
        "**Preparación:** rezagos asociados por fecha calendario exacta; meses ausentes permanecen ausentes; "
        "el rezago anual se imputa con mediana aprendida en entrenamiento e incluye un indicador de ausencia; "
        "las categorías se codifican con el preprocesador persistido."
    )
    st.warning(
        "La app no predice rutas nuevas con una historia equivalente garantizada. Los meses sin registro no se interpretan como cero pasajeros. "
        "El modelo no incluye operador, carga ni distancia; la unidad agrega operadores y esas variables no formaron parte del conjunto predictivo inicial."
    )
    st.markdown("#### Cómo leer las métricas")
    st.write(
        "MAE resume el error absoluto medio; RMSE penaliza más los errores grandes; R² describe la proporción de variabilidad explicada "
        "frente a una referencia basada en la media. Ninguna métrica por sí sola resume todos los riesgos de uso. "
        "El MAPE mostrado se calcula solo donde el valor real es distinto de cero, por su definición matemática."
    )
    st.markdown("#### Comparación justa y alcance")
    st.write(
        "Gradient Boosting y ambas referencias usan las mismas observaciones de prueba. La media y la regresión lineal se estiman con entrenamiento. "
        "Como la prueba ya apoyó la selección previa entre Random Forest y Gradient Boosting, esta comparación con baselines sirve para completar "
        "la pauta con transparencia, no para afirmar que la prueba fue una evaluación ciega independiente."
    )

st.divider()
st.caption("Demanda Aérea en Chile: Patrones y Oportunidades · Aplicación de apoyo académico, no herramienta operacional de planificación.")
