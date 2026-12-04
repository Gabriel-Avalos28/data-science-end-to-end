"""Pruebas de monitoreo/criterio_retirada.py, con semanas y series escritas a mano."""

import pandas as pd

from monitoreo import criterio_retirada as c

REF = c.REFERENCIA


def semanas(wrmsse, regla=None, sesgo=None):
    n = len(wrmsse)
    return pd.DataFrame({"wrmsse": wrmsse, "wrmsse_regla": regla or [9.0] * n, "sesgo": sesgo or [0.0] * n},
                        index=[f"s{i}" for i in range(1, n + 1)])


def test_una_semana_mala_solo_se_revisa_y_dos_seguidas_se_ajustan():
    #---------s2 pasa 1.25 veces la referencia una vez; s4 y s5 seguidas
    tabla = c.con_decision(semanas([REF, 1.3 * REF, REF, 1.3 * REF, 1.3 * REF]))
    assert list(tabla["decision"]) == ["mantener", "revisar", "mantener", "revisar", "ajustar"]


def test_se_retira_con_dos_semanas_sobre_uno_y_medio():
    tabla = c.con_decision(semanas([1.6 * REF, REF, 1.6 * REF, 1.6 * REF]))
    assert list(tabla["decision"]) == ["revisar", "mantener", "revisar", "retirar"]


def test_se_retira_si_pierde_con_la_regla_cuatro_semanas_seguidas():
    #---------el modelo es peor que la regla desde s2: la cuarta semana seguida es s5
    tabla = c.con_decision(semanas([REF] * 5, regla=[9.0, 0.5, 0.5, 0.5, 0.5]))
    assert list(tabla["retirar"]) == [False, False, False, False, True]


def test_un_sesgo_de_mas_de_10_por_ciento_dos_semanas_se_ajusta():
    tabla = c.con_decision(semanas([REF] * 3, sesgo=[-0.15, -0.15, 0.0]))
    assert list(tabla["decision"]) == ["revisar", "ajustar", "mantener"]


def test_el_grupo_es_la_comida_de_las_semanas_snap_de_su_estado():
    datos = pd.DataFrame({
        "store_id": ["WI_1", "WI_2", "WI_1", "CA_1"], "fecha_origen": ["2016-05-02"] * 4,
        "dept_id": ["FOODS_3", "FOODS_2", "HOBBIES_1", "FOODS_3"],
        "n_dias_snap": [5, 5, 5, 1],               # en CA esa semana solo tiene 1 dia SNAP: no es semana SNAP
        "unidades": [10, 20, 10, 10], "punto_de_reorden": [12, 15, 12, 12],
    })
    tabla = c.cobertura_del_grupo(datos)
    assert list(tabla.index) == [("WI", "2016-05-02")]   # ni HOBBIES ni CA entran al grupo
    assert tabla.loc[("WI", "2016-05-02"), "series"] == 2
    assert tabla.loc[("WI", "2016-05-02"), "cobertura"] == 0.5  # 10 <= 12 se cubre; 20 > 15 no


def test_el_grupo_se_ajusta_con_dos_semanas_snap_seguidas_bajo_el_umbral_y_suficientes_series():
    cobertura = pd.DataFrame({
        "estado": ["WI", "WI", "WI", "TX", "TX"],
        "fecha_origen": ["s1", "s2", "s3", "s1", "s2"],
        "series": [300, 300, 300, 50, 50],             # TX: muy pocas series para juzgar
        "cobertura": [0.85, 0.95, 0.85, 0.5, 0.5],
    }).set_index(["estado", "fecha_origen"])
    tabla = c.grupos_a_ajustar(cobertura)
    assert not tabla["ajustar"].any()                  # WI nunca 2 seguidas; TX sin minimo
    cobertura.loc[("WI", "s2"), "cobertura"] = 0.80
    assert c.grupos_a_ajustar(cobertura).loc[("WI", "s2"), "ajustar"]
