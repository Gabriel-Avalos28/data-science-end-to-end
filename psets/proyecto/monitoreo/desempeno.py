"""El desempeno del modelo en produccion: une cada serie pronosticada del registro con las unidades
que de verdad se vendieron en su semana, y calcula las metricas del PSet 3 por semana y por version.
Se corre desde psets/proyecto/, despues de python -m monitoreo.simular_ventas:

    python -m monitoreo.desempeno

La verdad llega una semana despues del pronostico: las ventas de la semana se conocen el domingo.
Mientras tanto, el reporte muestra lo que se puede vigilar sin la verdad (la escala de los pronosticos
y cuantas series quedaron fuera del lote).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from modelado import config_proyecto as config
from modelado.pipeline_proyecto import metricas

CARPETA = Path(__file__).resolve().parent
LLAVE = ["fecha_origen", "item_id", "store_id"]
REFERENCIA = config.PRUEBA_PSET3["champion"]  # las metricas de prueba de la decision del PSet 3


def unir_con_la_verdad(predicciones, ventas):
    """Cada serie pronosticada con las unidades vendidas en la semana de su origen, en ese producto y tienda."""
    return pd.merge(predicciones, ventas, on=LLAVE, how="inner")


def desempeno_por_semana(datos):
    """Por semana y version: las metricas de MODELO del PSet 3 (necesitan la verdad), las del punto de
    reorden y las de la regla (ventas_28d / 4) sobre las mismas series, para saber si el modelo se gana su lugar."""
    filas = []
    for (fecha, version), g in datos.groupby(["fecha_origen", "version_modelo"]):
        sub = g.rename(columns={"unidades": "y"})
        modelo, regla = metricas(sub, g["unidades_semana"]), metricas(sub, g["ventas_28d"] / 4)
        filas.append({
            "fecha_origen": fecha, "version": str(version), "series": len(g),
            **{k: round(v, 4) for k, v in modelo.items()},
            "servicio": round(float((g["unidades"] <= g["punto_de_reorden"]).mean()), 4),  # semanas cubiertas
            "exceso_usd": round(float((np.maximum(g["punto_de_reorden"] - g["unidades"], 0) * g["precio"]).mean()), 4),
            "wrmsse_regla": round(regla["wrmsse"], 4),
        })
    tabla = pd.DataFrame(filas).set_index(["fecha_origen", "version"])
    tabla["veces_la_referencia"] = (tabla["wrmsse"] / REFERENCIA["wrmsse"]).round(2)
    return tabla


def desempeno_total(datos):
    """Las mismas metricas sobre todas las semanas juntas, por version."""
    filas = {}
    for version, g in datos.groupby("version_modelo"):
        m = metricas(g.rename(columns={"unidades": "y"}), g["unidades_semana"])
        filas[str(version)] = {**m, "servicio": float((g["unidades"] <= g["punto_de_reorden"]).mean()),
                               "exceso_usd": float((np.maximum(g["punto_de_reorden"] - g["unidades"], 0) * g["precio"]).mean())}
    return pd.DataFrame(filas).T


def indicadores_sin_verdad(predicciones):
    """Lo que se vigila el mismo lunes, sin esperar las ventas: cuantas series, la escala del pronostico
    (si se mueve mucho, cambio el modelo o los datos que llegan) y el punto de reorden promedio."""
    return predicciones.groupby(["fecha_origen", "version_modelo"]).agg(
        series=("item_id", "size"),
        promedio_estimado=("unidades_semana", "mean"),
        promedio_reorden=("punto_de_reorden", "mean"),
    ).round(4)


if __name__ == "__main__":
    predicciones = pd.read_json(CARPETA / "predicciones.jsonl", lines=True,
                                dtype={"fecha_origen": str, "version_modelo": str})
    ventas = pd.read_csv(CARPETA / "ventas_reales.csv", dtype={"fecha_origen": str})
    datos = unir_con_la_verdad(predicciones, ventas)
    pd.set_option("display.width", 200)
    print(f"{len(predicciones):,} series pronosticadas en el registro, {len(datos):,} unidas con sus ventas reales\n")
    print("Metricas de modelo, por semana y version (necesitan la verdad):")
    print(desempeno_por_semana(datos).to_string())
    print("\nTodas las semanas juntas, por version:")
    print(desempeno_total(datos).round(6).to_string())
    print(f"Referencia, prueba del PSet 3 (corrida {config.RUN_ID_DECISION}): "
          + ", ".join(f"{k} {v}" for k, v in REFERENCIA.items()))
    print("\nSin la verdad, por semana y version:")
    print(indicadores_sin_verdad(predicciones).to_string())
