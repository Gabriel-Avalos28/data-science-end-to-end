"""Comprobacion del laboratorio, etapa por etapa. Correla desde esta carpeta
despues de cada etapa:

    python comprobar.py

Imprime OK o revisa por cada etapa, con lo que falta. Las etapas 2 y 3 leen
el servidor de MLflow del Codespace. No la modifiques.
"""

import ast
import contextlib
import io
import logging
import os

import duckdb
import numpy as np
import pandas as pd

logging.getLogger("mlflow").setLevel(logging.ERROR)


def comprobar(etapa, problemas):
    if problemas:
        print(f"Etapa {etapa}: revisa ({'; '.join(problemas)})")
    else:
        print(f"Etapa {etapa}: OK")


def intentar(funcion, *argumentos):
    try:
        return funcion(*argumentos)
    except Exception:
        return None


def etapa_1():
    if not os.path.exists("hotel.duckdb"):
        return ["no existe hotel.duckdb: corre python cargar.py"]
    con = duckdb.connect("hotel.duckdb")
    fechas = con.execute("""
        SELECT periodo, min(arrival_date)::VARCHAR, max(arrival_date)::VARCHAR
        FROM reservas_modelo GROUP BY periodo
    """).fetchall()
    con.close()
    rangos = {periodo: (desde, hasta) for periodo, desde, hasta in fechas}
    esperados = {
        "entrenamiento": ("2015-07-01", "2016-12-31"),
        "validacion": ("2017-01-01", "2017-04-30"),
        "produccion": ("2017-05-01", "2017-08-31"),
    }
    problemas = []
    for periodo, rango in esperados.items():
        if rangos.get(periodo) != rango:
            problemas.append(f"{periodo} va de {rangos.get(periodo, ('?', '?'))[0]} a "
                             f"{rangos.get(periodo, ('?', '?'))[1]}, y deberia ir de {rango[0]} a {rango[1]} (TODO 1)")
    return problemas


def ultima_ejecucion():
    import mlflow

    experimento = mlflow.get_experiment_by_name("cancelaciones-hotel")
    if experimento is None:
        return None
    corridas = mlflow.search_runs(experiment_ids=[experimento.experiment_id])
    if corridas.empty or "params.ejecucion" not in corridas:
        return None
    return corridas[corridas["params.ejecucion"] == corridas["params.ejecucion"].max()]


def etapa_2():
    import entrenar
    import hotel

    problemas = []
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    probabilidad = np.array([0.92, 0.71, 0.66, 0.30, 0.20, 0.12, 0.40, 0.08])
    if intentar(entrenar.mejor_umbral, y, probabilidad) != (0.7, 100):
        problemas.append("mejor_umbral no devuelve el umbral mas barato y su costo (TODO 3)")
    if "reservation_status" in hotel.CATEGORICAS + hotel.NUMERICAS:
        problemas.append("el modelo todavia recibe una columna que se conoce despues de la llegada (TODO 5)")
    try:
        from mlflow import MlflowClient

        corridas = ultima_ejecucion()
    except Exception:
        return problemas + ["MLflow no responde: bash .devcontainer/mlflow-server.sh desde la raiz del repositorio"]
    if corridas is None or len(corridas) < 2:
        return problemas + ["no hay corridas de entrenar.py en el experimento cancelaciones-hotel"]
    if "metrics.costo_validacion" not in corridas or corridas["metrics.costo_validacion"].isna().any():
        problemas.append("las corridas de la ultima ejecucion no tienen sus metricas (TODO 4)")
    cliente = MlflowClient()
    for run_id in corridas["run_id"]:
        if "modelo" not in [artefacto.path for artefacto in cliente.list_artifacts(run_id)]:
            problemas.append("alguna corrida de la ultima ejecucion no guardo el artefacto modelo (TODO 4)")
            break
    if "reservation_status" in " ".join(corridas["params.columnas"].fillna("")):
        problemas.append("la ultima ejecucion de entrenar.py entreno con reservation_status: vuelve a correrlo")
    return problemas


def etapa_3():
    try:
        from mlflow import MlflowClient

        corridas = ultima_ejecucion()
        cliente = MlflowClient()
        version = cliente.get_model_version_by_alias("cancelaciones-hotel", "produccion")
    except Exception:
        return ["no hay version con el alias produccion en cancelaciones-hotel (TODO 7), o MLflow no responde"]
    if corridas is None or "metrics.costo_validacion" not in corridas or corridas["metrics.costo_validacion"].isna().any():
        return ["primero, la Etapa 2"]
    ganadora = corridas.sort_values("metrics.costo_validacion").iloc[0]
    problemas = []
    if version.run_id != ganadora["run_id"]:
        problemas.append("produccion no apunta a la corrida mas barata de la ultima ejecucion (TODO 6), "
                         "o falta correr registrar.py despues del ultimo entrenar.py")
    if version.tags.get("umbral") != ganadora["params.umbral"]:
        problemas.append("la version no lleva la etiqueta umbral de su corrida")
    return problemas


def tiene_assert(ruta, prueba):
    arbol = ast.parse(open(ruta, encoding="utf-8").read())
    for nodo in arbol.body:
        if isinstance(nodo, ast.FunctionDef) and nodo.name == prueba:
            return any(isinstance(hijo, ast.Assert) for hijo in ast.walk(nodo))
    return False


def etapa_4():
    import pytest

    import hotel
    import puntuar_semana
    import test_puntuar_semana as pruebas

    if "reservation_status" in hotel.CATEGORICAS + hotel.NUMERICAS:
        return ["primero, la Etapa 2 (TODO 5)"]
    problemas = []
    semana = intentar(puntuar_semana.reservas_de_la_semana, "2017-08-07")
    if semana is None or len(semana) != 1089 or semana["arrival_date"].astype(str).min() != "2017-08-07" \
            or semana["arrival_date"].astype(str).max() != "2017-08-13":
        problemas.append("reservas_de_la_semana('2017-08-07') deberia traer las 1089 llegadas "
                         "del 7 al 13 de agosto (TODO 8)")
    salida = intentar(puntuar_semana.puntuar, pruebas.modelo_de_prueba(), pruebas.reservas_de_prueba(), 0.3, "3")
    columnas = ["id_reserva", "arrival_date", "probabilidad", "sobrevender", "version_modelo"]
    if salida is None or list(salida.columns) != columnas or not salida["sobrevender"].all() \
            or list(salida["probabilidad"]) != [0.333] * 3:
        problemas.append("puntuar no devuelve las cinco columnas del docstring (TODO 9)")
    if not tiene_assert("test_puntuar_semana.py", "test_sobrevender_sigue_al_umbral"):
        problemas.append("test_sobrevender_sigue_al_umbral no tiene ningun assert: nunca puede fallar (TODO 10)")
    with contextlib.redirect_stdout(io.StringIO()):
        resultado = pytest.main(["-q", "-p", "no:warnings", "-p", "no:cacheprovider", "test_puntuar_semana.py"])
    if resultado != 0:
        problemas.append("pytest no pasa")
    return problemas


def etapa_5():
    import monitorear

    problemas = []
    valor = intentar(monitorear.psi, [0.5, 0.5], [0.25, 0.75])
    if valor is None or abs(valor - 0.2747) > 0.001:
        problemas.append("psi no es el de la Semana 14 (TODO 11)")

    resumen = pd.DataFrame({
        "recall": [0.60, 0.45, 0.58, 0.60],
        "costo_modelo": [100, 100, 100, 300],
        "costo_sin_modelo": [200, 200, 200, 300],
        "psi_lead_time": [0.10, 0.10, 0.30, 0.10],
    })
    decision = intentar(monitorear.con_decision, resumen, 0.6)
    if decision is None or list(decision["decision"]) != ["mantener", "ajustar", "ajustar", "retirar"]:
        problemas.append("con_decision no sigue el criterio del docstring")

    n = monitorear.MINIMO_GRUPO
    puntuadas = pd.DataFrame({
        "mes": ["2017-07"] * (2 * n + 2),
        "grupo": ["Portugal"] * n + ["resto"] * n + ["resto", "resto"],
        "is_canceled": [0] * (2 * n) + [1, 1],
        "sobrevender": [True] * (n // 5) + [False] * (n - n // 5) + [True] * (n // 10) + [False] * (n - n // 10) + [True, True],
    })
    grupos = intentar(monitorear.reubicados_por_grupo, puntuadas)
    if grupos is None or "revisar" not in grupos or list(grupos["revisar"]) != [True] \
            or list(grupos["tasa_Portugal"]) != [0.2] or list(grupos["tasa_resto"]) != [0.1]:
        problemas.append("reubicados_por_grupo no sigue el docstring")
    return problemas


for numero, etapa in enumerate([etapa_1, etapa_2, etapa_3, etapa_4, etapa_5], start=1):
    try:
        comprobar(numero, etapa())
    except Exception as error:
        comprobar(numero, [f"{type(error).__name__}: {error}"])
