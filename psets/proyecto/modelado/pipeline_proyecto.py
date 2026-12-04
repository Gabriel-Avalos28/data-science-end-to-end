"""El modelo del proyecto: preparacion, modelos, metricas y la tabla semanal, en un solo lugar.

Lo importan el registro (servicio/registrar_modelo.py), el servicio (servicio/api.py) y el monitoreo
(monitoreo/): todos preparan los datos con este codigo, asi que el servicio no puede calcular las
features distinto a como se entreno.

Es el pipeline del PSet 3 del grupo (M5_forecast_pipeline, pset_3/src/pipeline.py y validacion.py),
sin cambios en la logica. Lo que se pronostica: la demanda de la semana (7 dias) de un producto en una
tienda, desde un origen (lunes de la rejilla), para fijar su punto de reorden.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from modelado import config_proyecto as config
from modelado.features_proyecto import (FEATURES, FEATURES_CATEGORICAS, FEATURES_NUMERICAS_OTRAS,
                                        FEATURES_NUMERICAS_SESGADAS, construir_tabla_semanal,
                                        origenes_rejilla)

# Lo que nunca debe llegar al modelo: el objetivo y las columnas de control (escala, peso, banderas de
# quiebre de la semana objetivo, que se calculan con las ventas de esa semana).
FUGAS = ["y", "_escala", "_peso", "_semanas_historia", "_dias_quiebre_cons", "_dias_quiebre_nb"]

# Las columnas diarias de la OBT que lee construir_tabla_semanal (el servicio carga solo estas).
COLUMNAS_DIARIAS = ["item_id", "store_id", "dept_id", "cat_id", "state_id", "d_num", "date", "units",
                    "sell_price", "revenue", "is_pre_launch", "is_event_day", "is_snap", "is_christmas_closed",
                    "event_type_1", "event_type_2", "month", "wm_week_of_year",
                    "is_suspected_stockout_conservative", "is_suspected_stockout_nb"]
DIA_1 = pd.Timestamp("2011-01-29")       # d_1 del calendario M5
ORIGENES = set(origenes_rejilla().tolist())  # d_1186, d_1193, ..., d_1935: los lunes de la rejilla

# ---------------------------------------------------------------------------------------------
# Los dos modelos de la decision del PSet 3 (docs/corridas.csv del grupo)
# ---------------------------------------------------------------------------------------------
# Champion: corrida 99727a2e225644c2a3c778adc6b1bfa4 (tuning_boosting), version 1 de m5-forecast-modelo.
HIPERPARAMETROS_CAMPEON = {
    "boosting_type": "gbdt", "objective": "poisson", "n_estimators": 975,
    "learning_rate": 0.04194157179091932, "num_leaves": 52, "max_depth": -1,
    "min_child_samples": 146, "min_child_weight": 0.001, "min_split_gain": 0.0,
    "reg_alpha": 0.0, "reg_lambda": 0.674230332675826,
    "subsample": 0.7886042854394295, "subsample_freq": 1, "subsample_for_bin": 200000,
    "colsample_bytree": 0.7258847665740165, "random_state": config.SEMILLA, "verbose": -1,
    "importance_type": "split",
}
# Challenger: corrida 2c5a97ee8bba4ee3a4637ff88534c2d6 (tuning_bagging), version 2.
HIPERPARAMETROS_RETADOR = {
    "n_estimators": 130, "max_depth": 22, "min_samples_leaf": 9, "min_samples_split": 2,
    "max_features": 0.8887497429616216, "max_samples": 0.5534814038035615, "bootstrap": True,
    "n_jobs": -1, "random_state": config.SEMILLA,
}


# ---------------------------------------------------------------------------------------------
# Preparacion y modelos
# ---------------------------------------------------------------------------------------------
def construir_preprocesador(log_features: bool = True) -> ColumnTransformer:
    """Imputa con la mediana (y marca los nulos), opcionalmente aplica log1p a las de cola larga y escala;
    codifica dept_id y store_id. `remainder="drop"`: las columnas de control nunca llegan al modelo."""
    pasos = [("imputar", SimpleImputer(strategy="median", add_indicator=True))]
    if log_features:
        pasos.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    sesgadas = Pipeline([*pasos, ("escalar", StandardScaler())])
    otras = Pipeline([("imputar", SimpleImputer(strategy="median", add_indicator=True)), ("escalar", StandardScaler())])
    return ColumnTransformer([
        ("sesgadas", sesgadas, FEATURES_NUMERICAS_SESGADAS),
        ("otras", otras, FEATURES_NUMERICAS_OTRAS),
        ("categoricas", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURES_CATEGORICAS),
    ], remainder="drop")


class RecorteNoNegativo(RegressorMixin, BaseEstimator):
    """Envuelve un regresor y recorta sus predicciones a >= 0: la demanda no puede ser negativa."""

    def __init__(self, regresor):
        self.regresor = regresor

    def fit(self, X, y):
        self.regresor_ = clone(self.regresor).fit(X, y)
        return self

    def predict(self, X):
        return np.maximum(self.regresor_.predict(X), 0.0)


def construir_modelo(estimador, log_objetivo: bool = False, log_features: bool = True) -> Pipeline:
    """Preprocesador + estimador (con recorte a >= 0)."""
    if log_objetivo:
        estimador = TransformedTargetRegressor(regressor=estimador, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", construir_preprocesador(log_features)), ("modelo", RecorteNoNegativo(estimador))])


class ReglaMediaMovil(RegressorMixin, BaseEstimator):
    """La regla de negocio actual: ventas de los ultimos 28 dias / 4. No aprende nada.
    Es el respaldo cuando el modelo se retira (docs/criterio_retirada.md)."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return X["ventas_28d"].to_numpy(float) / 4


def construir_regla() -> Pipeline:
    return Pipeline([("regla", ReglaMediaMovil())])


def modelo_final() -> Pipeline:
    """El champion del PSet 3: LightGBM con los hiperparametros de la corrida 99727a2e..., sin log."""
    return construir_modelo(LGBMRegressor(**HIPERPARAMETROS_CAMPEON), log_objetivo=False, log_features=False)


def modelo_retador() -> Pipeline:
    """El challenger del PSet 3: bosque aleatorio de la corrida 2c5a97ee..., sin log."""
    return construir_modelo(RandomForestRegressor(**HIPERPARAMETROS_RETADOR), log_objetivo=False, log_features=False)


# ---------------------------------------------------------------------------------------------
# Datos: la tabla semanal y su division
# ---------------------------------------------------------------------------------------------
def cargar_tabla() -> pd.DataFrame:
    """Muestra diaria (con su huella comprobada) -> tabla de modelado semanal."""
    from modelado.muestra_proyecto import cargar_muestra  # lee parquet: solo donde hay datos
    diario, _ = cargar_muestra(COLUMNAS_DIARIAS)
    return construir_tabla_semanal(diario)


def d_num_de_fecha(fecha) -> int:
    """Dia del calendario M5 (d_1 = 2011-01-29) de una fecha."""
    return int((pd.Timestamp(fecha) - DIA_1).days) + 1


def fecha_de_d_num(d_num: int) -> pd.Timestamp:
    return DIA_1 + pd.Timedelta(days=int(d_num) - 1)


def es_origen_valido(d_num: int) -> bool:
    """Un origen de la rejilla (lunes, de 7 en 7) con la semana objetivo dentro de los datos."""
    return d_num in ORIGENES


def features_de_lote(diario: pd.DataFrame, origen: int) -> pd.DataFrame:
    """Las features de las series de `diario` en el origen `origen`, con el mismo codigo del entrenamiento.

    `diario` tiene todos los dias de cada serie (esquema de la OBT). Una serie sin MIN_SEMANAS_HISTORIA
    semanas desde su lanzamiento no tiene fila: el modelo no se entreno con esos casos.
    """
    tabla = construir_tabla_semanal(diario)
    return tabla[tabla["origen"] == origen].reset_index(drop=True)


def dividir(tabla: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(desarrollo, prueba): la prueba son los 4 origenes desde D_PRUEBA_INI; nada de la prueba entrena."""
    desarrollo = tabla[tabla["origen"] < config.D_PRUEBA_INI]
    prueba = tabla[tabla["origen"] >= config.D_PRUEBA_INI]
    return desarrollo.reset_index(drop=True), prueba.reset_index(drop=True)


def entrenar(modelo, desarrollo: pd.DataFrame):
    """Ajusta el modelo con todas las filas de desarrollo, solo con las FEATURES."""
    return modelo.fit(desarrollo[FEATURES], desarrollo["y"])


# ---------------------------------------------------------------------------------------------
# Metricas (funciones puras)
# ---------------------------------------------------------------------------------------------
def wrmsse(y, pred, escala, peso, serie) -> float:
    """Suma de w_i * rmsse_i; rmsse_i = sqrt(media de (y - pred)^2 / escala) en las filas de la serie i.
    w_i es la parte del `peso` (ingreso) total que aporta la serie i."""
    codigos, _ = pd.factorize(np.asarray(serie))
    n = codigos.max() + 1
    error2 = (np.asarray(y, float) - np.asarray(pred, float)) ** 2 / np.asarray(escala, float)
    rmsse = np.sqrt(np.bincount(codigos, weights=error2, minlength=n) / np.bincount(codigos, minlength=n))
    w = np.bincount(codigos, weights=np.asarray(peso, float), minlength=n)
    w = w / w.sum() if w.sum() > 0 else np.full(n, 1 / n)
    return float((w * rmsse).sum())


def wape(y, pred) -> float:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return float(np.abs(y - pred).sum() / y.sum())


def sesgo(y, pred) -> float:
    """(suma pred - suma y) / suma y: positivo si el modelo pronostica de mas."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return float((pred.sum() - y.sum()) / y.sum())


def mae(y, pred) -> float:
    return float(np.abs(np.asarray(y, float) - np.asarray(pred, float)).mean())


def metricas(sub: pd.DataFrame, pred) -> dict:
    """wrmsse, wape, sesgo y mae de `pred` en las filas de `sub` (item_id, store_id, y, _escala, _peso)."""
    serie = sub["item_id"].astype(str) + "|" + sub["store_id"].astype(str)
    return {"wrmsse": wrmsse(sub["y"], pred, sub["_escala"], sub["_peso"], serie),
            "wape": wape(sub["y"], pred), "sesgo": sesgo(sub["y"], pred), "mae": mae(sub["y"], pred)}


def inventario(y, pred, escala, precio, segmento, nivel=config.NIVEL_SERVICIO, cuantiles=None) -> dict:
    """La metrica de negocio: punto de reorden con stock de seguridad por segmento, y su costo en dolares.

    z = (y - pred) / sqrt(escala); q_s es el cuantil `nivel` de z en el segmento s (calibrado con estos datos
    si no se pasan `cuantiles`); punto de reorden = pred + q_s * sqrt(escala). `exceso_usd` (dinero
    inmovilizado por encima de la demanda, por fila) es la metrica principal a igual nivel de servicio.
    """
    y, pred, escala, precio = (np.asarray(a, float) for a in (y, pred, escala, precio))
    segmento = np.asarray(segmento)
    sigma = np.sqrt(escala)
    z = (y - pred) / sigma
    nombres, codigos = np.unique(segmento, return_inverse=True)
    if cuantiles is None:
        q_seg = np.array([np.quantile(z[codigos == i], nivel) for i in range(len(nombres))])
    else:
        q_seg = np.array([cuantiles[s] for s in nombres])  # un segmento sin cuantil lanza KeyError
    q = q_seg[codigos]
    rop = pred + q * sigma
    return {
        "cuantiles": dict(zip(nombres.tolist(), q_seg.tolist())),
        "servicio": float((y <= rop).mean()),
        "exceso_usd": float((np.maximum(rop - y, 0) * precio).mean()),
        "faltante_usd": float((np.maximum(y - rop, 0) * precio).mean()),
    }


def punto_de_reorden(pred, escala, cuantil) -> np.ndarray:
    """Unidades a tener para cubrir la semana con el nivel de servicio: pred + cuantil * sqrt(escala)."""
    return np.asarray(pred, float) + np.asarray(cuantil, float) * np.sqrt(np.asarray(escala, float))


# ---------------------------------------------------------------------------------------------
# Validacion temporal (para calibrar los cuantiles del punto de reorden)
# ---------------------------------------------------------------------------------------------
class CortesTemporales:
    """5 cortes de ventana expansiva sobre los origenes de desarrollo: cada uno valida 4 origenes seguidos
    y entrena con todos los anteriores. Los indices son posicionales."""

    def split(self, X, y=None, groups=None):
        origen = X["origen"].to_numpy()
        unicos = np.unique(origen[origen < config.D_PRUEBA_INI])
        cortes = TimeSeriesSplit(n_splits=config.N_CORTES, test_size=config.ORIGENES_POR_CORTE)
        for ent, val in cortes.split(unicos):
            yield np.flatnonzero(np.isin(origen, unicos[ent])), np.flatnonzero(np.isin(origen, unicos[val]))

    def get_n_splits(self, X=None, y=None, groups=None):
        return config.N_CORTES


def fuera_de_muestra(modelo, desarrollo: pd.DataFrame) -> pd.DataFrame:
    """Predicciones de validacion de los 5 cortes: cada fila la predice un modelo que no la vio."""
    salidas = []
    for k, (ent, val) in enumerate(CortesTemporales().split(desarrollo)):
        m = clone(modelo).fit(desarrollo.iloc[ent][FEATURES], desarrollo.iloc[ent]["y"])
        v = desarrollo.iloc[val]
        salida = v[["item_id", "store_id", "origen", "y", "_escala", "_peso", "precio", "dept_id"]].copy()
        salida["corte"] = k
        salida["pred"] = m.predict(v[FEATURES])
        salidas.append(salida)
    return pd.concat(salidas, ignore_index=True)


def calibrar_cuantiles(oof: pd.DataFrame, nivel=config.NIVEL_SERVICIO) -> dict:
    """Cuantil de z por departamento, con las predicciones fuera de muestra de desarrollo."""
    return inventario(oof["y"], oof["pred"], oof["_escala"], oof["precio"], oof["dept_id"], nivel=nivel)["cuantiles"]
