"""Pruebas de monitoreo/desempeno.py, con pronosticos y ventas escritos a mano."""

import pandas as pd
import pytest

from monitoreo.desempeno import desempeno_por_semana, desempeno_total, indicadores_sin_verdad, unir_con_la_verdad


def predicciones_de_prueba():
    #---------dos series en la semana del 25 de abril (version 1) y una en la del 2 de mayo (version 2)
    return pd.DataFrame({
        "id_lote": ["a", "a", "b"], "version_modelo": ["1", "1", "2"],
        "fecha_origen": ["2016-04-25", "2016-04-25", "2016-05-02"],
        "item_id": ["FOODS_3_090", "HOBBIES_1_001", "FOODS_3_090"], "store_id": ["CA_1", "CA_1", "CA_1"],
        "unidades_semana": [10.0, 4.0, 12.0], "punto_de_reorden": [13.0, 5.0, 15.0],
        "_escala": [1.0, 1.0, 4.0], "_peso": [3.0, 1.0, 1.0], "precio": [2.0, 10.0, 2.0],
        "ventas_28d": [40.0, 16.0, 40.0], "dept_id": ["FOODS_3", "HOBBIES_1", "FOODS_3"],
    })


def ventas_de_prueba():
    #---------la verdad llega por (semana, producto, tienda); una venta de otra tienda no debe unirse
    return pd.DataFrame({
        "fecha_origen": ["2016-04-25", "2016-04-25", "2016-05-02", "2016-05-02"],
        "item_id": ["FOODS_3_090", "HOBBIES_1_001", "FOODS_3_090", "FOODS_3_090"],
        "store_id": ["CA_1", "CA_1", "CA_1", "TX_1"],
        "unidades": [12, 4, 16, 99],
    })


def test_une_cada_serie_con_las_ventas_de_su_semana():
    datos = unir_con_la_verdad(predicciones_de_prueba(), ventas_de_prueba())
    assert len(datos) == 3
    assert list(datos["unidades"]) == [12, 4, 16]


def test_metricas_por_semana_y_version_a_mano():
    tabla = desempeno_por_semana(unir_con_la_verdad(predicciones_de_prueba(), ventas_de_prueba()))
    s1 = tabla.loc[("2016-04-25", "1")]
    # FOODS: error 2 con escala 1 -> rmsse 2, peso 3/4; HOBBIES: error 0 -> rmsse 0, peso 1/4. wrmsse = 1.5
    assert s1["wrmsse"] == pytest.approx(1.5)
    assert s1["wape"] == pytest.approx(2 / 16)
    assert s1["servicio"] == 1.0                                   # 12 <= 13 y 4 <= 5
    assert s1["exceso_usd"] == pytest.approx((1 * 2 + 1 * 10) / 2)  # sobra 1 de FOODS (2 USD) y 1 de HOBBIES (10 USD)
    assert s1["wrmsse_regla"] == pytest.approx(0.75 * 2)            # la regla pronostica 10 y 4: igual que el modelo
    s2 = tabla.loc[("2016-05-02", "2")]
    assert s2["servicio"] == 0.0                                   # 16 > 15: la semana no se cubre
    assert s2["wrmsse"] == pytest.approx(4 / 2)                    # error 4 con escala 4 -> sqrt(16 / 4) = 2


def test_total_por_version_e_indicadores_sin_verdad():
    datos = unir_con_la_verdad(predicciones_de_prueba(), ventas_de_prueba())
    assert desempeno_total(datos).loc["1", "wape"] == pytest.approx(2 / 16)
    tabla = indicadores_sin_verdad(predicciones_de_prueba())
    assert tabla.loc[("2016-04-25", "1"), "series"] == 2
    assert tabla.loc[("2016-04-25", "1"), "promedio_estimado"] == 7.0
