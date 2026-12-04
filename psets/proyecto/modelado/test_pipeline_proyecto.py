"""Pruebas del modelo del proyecto. Se corren desde la raiz del fork con:

    pytest psets/proyecto -v

No leen datos: en GitHub Actions no hay muestra. Arman una tabla diaria pequena con el esquema de la
OBT (dos series, los 1,941 dias) y revisan con numeros hechos a mano las metricas, la regla, la
ausencia de fuga en las features y que el modelo final es el de la decision del PSet 3.
"""

import numpy as np
import pandas as pd
import pytest

from modelado import config_proyecto as config
from modelado.features_proyecto import FEATURES, construir_tabla_semanal
from modelado.muestra_proyecto import huella, huella_parquet, normalizar_tipos, seleccionar_muestra
from modelado.pipeline_proyecto import (DIA_1, FUGAS, HIPERPARAMETROS_CAMPEON, ReglaMediaMovil, d_num_de_fecha,
                                        dividir, es_origen_valido, features_de_lote, fecha_de_d_num, inventario,
                                        metricas, modelo_final, punto_de_reorden, sesgo, wape, wrmsse)

SERIES = [("FOODS_3_001", "CA_1"), ("HOBBIES_1_002", "TX_2")]


def diario_sintetico(semilla=0, lanzamiento=(1, 300)):
    """Dos series con todos los dias del M5, ventas al azar y la segunda lanzada en el dia 300."""
    rng = np.random.default_rng(semilla)
    filas = []
    for (item, tienda), lanza in zip(SERIES, lanzamiento):
        d = np.arange(1, config.D_FIN + 1)
        pre = d < lanza
        unidades = np.where(pre, 0, rng.poisson(3, len(d)))
        precio = np.where(pre, np.nan, 2.5)
        filas.append(pd.DataFrame({
            "item_id": item, "store_id": tienda, "dept_id": item.rsplit("_", 1)[0], "cat_id": item.split("_")[0],
            "state_id": tienda.split("_")[0], "d_num": d, "date": DIA_1 + pd.to_timedelta(d - 1, unit="D"),
            "units": unidades, "sell_price": precio, "revenue": unidades * precio, "is_pre_launch": pre,
            "is_event_day": d % 30 == 0, "is_snap": (d % 30) < 10, "is_christmas_closed": False,
            "event_type_1": np.where(d % 30 == 0, "National", None), "event_type_2": None,
            "month": (DIA_1 + pd.to_timedelta(d - 1, unit="D")).month,
            "wm_week_of_year": ((d - 1) // 7) % 52 + 1,
            "is_suspected_stockout_conservative": False, "is_suspected_stockout_nb": False,
        }))
    return pd.concat(filas, ignore_index=True)


# ---------- Metricas, con numeros a mano ----------
def test_wrmsse_wape_y_sesgo_a_mano():
    # Serie a: errores 1 y 1 con escala 1 -> rmsse 1. Serie b: errores 2 y 2 con escala 4 -> rmsse 1.
    # Con pesos 3 y 1, wrmsse = 0.75 * 1 + 0.25 * 1 = 1. Si la serie b no falla, wrmsse = 0.75.
    y = [1, 1, 4, 4]
    serie = ["a", "a", "b", "b"]
    assert wrmsse(y, [2, 0, 6, 2], [1, 1, 4, 4], [3, 0, 1, 0], serie) == pytest.approx(1.0)
    assert wrmsse(y, [2, 0, 4, 4], [1, 1, 4, 4], [3, 0, 1, 0], serie) == pytest.approx(0.75)
    assert wape([10, 10], [8, 13]) == pytest.approx(5 / 20)    # |2| + |3| sobre 20
    assert sesgo([10, 10], [8, 13]) == pytest.approx(1 / 20)   # pronostica 21 por 20: +5%


def test_punto_de_reorden_y_costo_del_inventario():
    # pred 10, escala 4 (sigma 2), cuantil 1.5 -> punto de reorden 13.
    assert punto_de_reorden([10], [4], [1.5])[0] == pytest.approx(13.0)
    r = inventario(y=[12, 15], pred=[10, 10], escala=[4, 4], precio=[2, 2], segmento=["X", "X"], cuantiles={"X": 1.5})
    assert r["servicio"] == pytest.approx(0.5)              # 12 <= 13 se cubre; 15 > 13 no
    assert r["exceso_usd"] == pytest.approx((1 * 2 + 0) / 2)    # sobra 1 unidad a 2 USD en la primera fila
    assert r["faltante_usd"] == pytest.approx((0 + 2 * 2) / 2)  # faltan 2 unidades a 2 USD en la segunda


def test_la_regla_es_las_ventas_de_28_dias_entre_4():
    X = pd.DataFrame({"ventas_28d": [0.0, 8.0, 30.0]})
    assert list(ReglaMediaMovil().fit(X).predict(X)) == [0.0, 2.0, 7.5]


# ---------- El modelo de la decision ----------
def test_modelo_final_es_el_de_la_decision():
    """Si alguien cambia un hiperparametro, el modelo servido deja de ser la corrida 99727a2e... del PSet 3."""
    lgbm = modelo_final().named_steps["modelo"].regresor
    assert lgbm.get_params()["objective"] == "poisson"
    assert lgbm.get_params()["n_estimators"] == 975
    assert lgbm.get_params()["num_leaves"] == 52
    assert lgbm.get_params()["min_child_samples"] == 146
    assert lgbm.get_params()["learning_rate"] == pytest.approx(0.04194157179091932)
    assert {k: lgbm.get_params()[k] for k in HIPERPARAMETROS_CAMPEON} == HIPERPARAMETROS_CAMPEON
    assert config.RUN_ID_DECISION == "99727a2e225644c2a3c778adc6b1bfa4"


def test_el_objetivo_y_las_columnas_de_control_no_llegan_al_modelo():
    assert not set(FUGAS) & set(FEATURES)
    tabla = construir_tabla_semanal(diario_sintetico())
    modelo = modelo_final().set_params(modelo__regresor__n_estimators=5)
    modelo.fit(tabla[FEATURES], tabla["y"])
    usadas = set(modelo.named_steps["prep"].feature_names_in_)
    assert usadas == set(FEATURES)
    assert (modelo.predict(tabla[FEATURES]) >= 0).all()  # la demanda nunca sale negativa


# ---------- Las features ----------
def test_las_features_no_miran_la_semana_que_pronostican():
    """Cambiar las ventas desde el origen en adelante cambia y, pero ninguna feature."""
    diario = diario_sintetico()
    origen = 1914
    futuro = diario.copy()
    futuro.loc[futuro["d_num"] >= origen, "units"] *= 10
    antes, despues = features_de_lote(diario, origen), features_de_lote(futuro, origen)
    pd.testing.assert_frame_equal(antes[FEATURES], despues[FEATURES])
    assert (despues["y"] > antes["y"]).all()


def test_una_serie_sin_8_semanas_de_historia_no_tiene_fila():
    # La segunda serie se lanza en el dia 1,900: en el origen 1,914 lleva 2 semanas.
    tabla = features_de_lote(diario_sintetico(lanzamiento=(1, 1900)), 1914)
    assert list(tabla["item_id"]) == ["FOODS_3_001"]


def test_la_prueba_son_los_4_origenes_finales_y_nada_de_ella_entrena():
    desarrollo, prueba = dividir(construir_tabla_semanal(diario_sintetico()))
    assert sorted(prueba["origen"].unique()) == [1914, 1921, 1928, 1935]
    assert desarrollo["origen"].max() < config.D_PRUEBA_INI


def test_fechas_y_origenes_de_la_rejilla():
    assert d_num_de_fecha("2016-04-25") == 1914
    assert fecha_de_d_num(1935) == pd.Timestamp("2016-05-16")
    assert es_origen_valido(1914) and es_origen_valido(1186)
    assert not es_origen_valido(1915)   # martes
    assert not es_origen_valido(1942)   # su semana no esta en los datos


# ---------- La muestra ----------
def test_la_huella_no_depende_del_orden_ni_del_momento_de_carga():
    diario = diario_sintetico().head(50)
    diario["wm_yr_wk"] = 11101
    otras = {c: 0 for c in ["date_key", "wm_fiscal_year", "week_seq", "wday", "day_of_month", "quarter",
                            "year", "n_events", "week_idx"]}
    obt = diario.assign(**otras, d="d_1", weekday="Monday", event_name_1=None, event_name_2=None,
                        is_weekend=False, is_store_closed=False, date_ly_364=diario["date"], date_key_ly_364=None, is_sales_spike=False,
                        _loaded_at=pd.Timestamp("2026-01-01"))
    a = normalizar_tipos(obt.copy())
    b = normalizar_tipos(obt.sample(frac=1, random_state=1).assign(_loaded_at=pd.Timestamp("2026-06-01")))
    assert huella(a) == huella(b)
    c = normalizar_tipos(obt.assign(units=obt["units"] + 1))
    assert huella(a) != huella(c)


def test_la_huella_del_parquet_leido_por_columnas_es_la_de_la_tabla(tmp_path):
    diario = diario_sintetico().head(50)
    otras = {c: 0 for c in ["date_key", "wm_yr_wk", "wm_fiscal_year", "week_seq", "wday", "day_of_month",
                            "quarter", "year", "n_events", "week_idx"]}
    obt = normalizar_tipos(diario.assign(**otras, d="d_1", weekday="Monday", event_name_1=None, event_name_2=None,
                                         is_weekend=False, is_store_closed=False, date_ly_364=diario["date"],
                                         date_key_ly_364=None, is_sales_spike=False,
                                         _loaded_at=pd.Timestamp("2026-01-01")))
    obt.to_parquet(tmp_path / "muestra.parquet", index=False)
    assert huella_parquet(tmp_path / "muestra.parquet") == huella(obt)


def test_la_muestra_respeta_los_estratos_de_tienda_y_categoria():
    ingresos = pd.DataFrame({"item_id": [f"FOODS_1_{i:03d}" for i in range(8)] + [f"HOBBIES_1_{i:03d}" for i in range(2)],
                             "store_id": "CA_1", "cat_id": ["FOODS"] * 8 + ["HOBBIES"] * 2,
                             "ingreso": [10.0] * 10})
    muestra = seleccionar_muestra(ingresos, n_series=5, semilla=42, umbral=1.0)
    assert len(muestra) == 5
    assert muestra["cat_id"].value_counts().to_dict() == {"FOODS": 4, "HOBBIES": 1}  # 80% y 20%, como la clase A
