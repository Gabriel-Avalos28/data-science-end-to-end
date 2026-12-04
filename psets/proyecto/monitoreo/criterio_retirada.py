"""El criterio de retirada del modelo de demanda semanal, en codigo (docs/criterio_retirada.md).

Aplica, semana por semana, las condiciones del documento sobre lo mismo que registra el monitoreo:
cada serie pronosticada por el servicio unida con lo que de verdad se vendio en su semana
(monitoreo/predicciones.jsonl + monitoreo/ventas_reales.csv, de python -m monitoreo.simular_ventas).
Se corre desde psets/proyecto/:

    python -m monitoreo.criterio_retirada

Tambien calcula, con la tabla de modelado, las 20 semanas fuera de muestra de la validacion del PSet 3
(cada una la pronostica un modelo que no la vio): son las semanas "normales" de las que salen los
umbrales, y el respaldo (la regla ventas_28d / 4 con su propio punto de reorden).
"""

import numpy as np
import pandas as pd

from modelado import config_proyecto as config

REFERENCIA = config.WRMSSE_PRUEBA_DECISION   # WRMSSE de prueba de la version 1 (4 semanas de 2016)

# El criterio. Cada numero esta justificado en docs/criterio_retirada.md.
VECES_REVISAR = 1.25     # una semana con WRMSSE sobre 1.25 veces la referencia: alguien la mira
VECES_RETIRAR = 1.50     # sobre 1.5 veces la referencia...
SEMANAS_AJUSTE = 2       # ...ajustar si la semana de revisar se repite 2 semanas seguidas
SEMANAS_RETIRO = 2       # ...retirar si 1.5 veces se repite 2 semanas seguidas
SESGO_AJUSTE = 0.10      # |sesgo| sobre 10%, 2 semanas seguidas: el modelo se quedo corto (o largo) en todo
SEMANAS_RESPALDO = 4     # retirar si el modelo pierde con la regla 4 semanas seguidas
DIAS_SNAP = 4            # semana SNAP de un estado: 4 o mas dias de beneficio en la semana
UMBRAL_GRUPO = 0.90      # el punto de reorden cubre menos de 90 de cada 100 series de comida en una semana SNAP
MINIMO_GRUPO = 200       # series de comida minimas en la semana del estado para juzgar el grupo
SEMANAS_GRUPO = 2        # semanas SNAP seguidas del estado bajo el umbral para ajustar el grupo


def seguidas(condicion, n):
    """True donde la condicion se cumplio en las ultimas `n` filas seguidas, contando la actual."""
    return condicion.astype(float).rolling(n).min().fillna(0).astype(bool)


def con_decision(semanal):
    """Agrega revisar, ajustar, retirar y la decision de cada semana (columnas wrmsse, sesgo y
    wrmsse_regla). Retirar pesa mas que ajustar, y ajustar mas que revisar."""
    semanal = semanal.copy()
    sobre_revisar = semanal["wrmsse"] > VECES_REVISAR * REFERENCIA
    sobre_retirar = semanal["wrmsse"] > VECES_RETIRAR * REFERENCIA
    sesgado = semanal["sesgo"].abs() > SESGO_AJUSTE
    pierde_con_la_regla = semanal["wrmsse"] > semanal["wrmsse_regla"]  #---------pedir con la regla saldria mejor
    semanal["revisar"] = sobre_revisar | sesgado
    semanal["ajustar"] = seguidas(sobre_revisar, SEMANAS_AJUSTE) | seguidas(sesgado, SEMANAS_AJUSTE)
    semanal["retirar"] = seguidas(sobre_retirar, SEMANAS_RETIRO) | seguidas(pierde_con_la_regla, SEMANAS_RESPALDO)
    semanal["decision"] = np.where(semanal["retirar"], "retirar",
                                   np.where(semanal["ajustar"], "ajustar",
                                            np.where(semanal["revisar"], "revisar", "mantener")))
    return semanal


def cobertura_del_grupo(datos):
    """Por estado y semana, en la comida (FOODS) de las semanas SNAP del estado: series, y que parte de ellas
    cubre el punto de reorden del modelo (y el de la regla, si esta la columna reorden_regla)."""
    datos = datos.copy()
    datos["estado"] = datos["store_id"].str.split("_").str[0]
    grupo = datos[datos["dept_id"].str.startswith("FOODS") & (datos["n_dias_snap"] >= DIAS_SNAP)].copy()
    grupo["cubierta"] = grupo["unidades"] <= grupo["punto_de_reorden"]
    agregados = {"series": ("cubierta", "size"), "cobertura": ("cubierta", "mean")}
    if "reorden_regla" in grupo:
        grupo["cubierta_regla"] = grupo["unidades"] <= grupo["reorden_regla"]
        agregados["cobertura_regla"] = ("cubierta_regla", "mean")
    return grupo.groupby(["estado", "fecha_origen"]).agg(**agregados).round(4)


def grupos_a_ajustar(cobertura):
    """bajo_umbral: cobertura < UMBRAL_GRUPO con al menos MINIMO_GRUPO series; ajustar: bajo_umbral en
    SEMANAS_GRUPO semanas SNAP seguidas del mismo estado."""
    cobertura = cobertura.sort_index().copy()
    cobertura["bajo_umbral"] = (cobertura["series"] >= MINIMO_GRUPO) & (cobertura["cobertura"] < UMBRAL_GRUPO)
    cobertura["ajustar"] = cobertura.groupby(level="estado", group_keys=False)["bajo_umbral"].apply(
        lambda s: seguidas(s, SEMANAS_GRUPO))
    return cobertura


if __name__ == "__main__":
    from pathlib import Path

    from modelado.pipeline_proyecto import (calibrar_cuantiles, construir_regla, dividir, fuera_de_muestra,
                                            metricas, modelo_final, punto_de_reorden, cargar_tabla)
    from monitoreo.desempeno import desempeno_por_semana, unir_con_la_verdad

    CARPETA = Path(__file__).resolve().parent
    pd.set_option("display.width", 200)

    # ---- Las 20 semanas normales: fuera de muestra en la validacion del PSet 3 ----
    desarrollo, _ = dividir(cargar_tabla())
    oof = fuera_de_muestra(modelo_final(), desarrollo)
    oof_regla = fuera_de_muestra(construir_regla(), desarrollo)
    cuantiles_regla = calibrar_cuantiles(oof_regla)
    normales = []
    for origen, g in oof.groupby("origen"):
        r = oof_regla[oof_regla["origen"] == origen]
        normales.append({"origen": origen, **metricas(g, g["pred"]),
                         "wrmsse_regla": metricas(r, r["pred"])["wrmsse"]})
    normales = pd.DataFrame(normales).set_index("origen")
    normales["veces_la_referencia"] = normales["wrmsse"] / REFERENCIA
    print(f"Semanas normales (20 semanas fuera de muestra de la validacion). Referencia: WRMSSE {REFERENCIA:.4f}")
    print(normales[["wrmsse", "veces_la_referencia", "sesgo", "wrmsse_regla"]].describe()
          .loc[["mean", "min", "max"]].round(4).to_string())
    print(f"Semanas normales en que el modelo pierde con la regla: {int((normales['wrmsse'] > normales['wrmsse_regla']).sum())} de 20")
    print("Decision en las semanas normales:", con_decision(normales)["decision"].value_counts().to_dict())

    # ---- Las 4 semanas servidas: registro del servicio + ventas reales ----
    predicciones = pd.read_json(CARPETA / "predicciones.jsonl", lines=True, dtype={"fecha_origen": str, "version_modelo": str})
    ventas = pd.read_csv(CARPETA / "ventas_reales.csv", dtype={"fecha_origen": str})
    datos = unir_con_la_verdad(predicciones, ventas)
    datos["reorden_regla"] = punto_de_reorden(datos["ventas_28d"] / 4, datos["_escala"],
                                              datos["dept_id"].map(cuantiles_regla))
    print(f"\nSemanas servidas (registro del servicio, {len(datos):,} series-semana): WRMSSE y decision")
    semanal = con_decision(desempeno_por_semana(datos))
    print(semanal[["series", "wrmsse", "veces_la_referencia", "sesgo", "wrmsse_regla", "decision"]].to_string())

    print(f"\nComida en las semanas SNAP de cada estado (>= {DIAS_SNAP} dias): cobertura del punto de reorden")
    print(grupos_a_ajustar(cobertura_del_grupo(datos)).to_string())
    datos["estado"] = datos["store_id"].str.split("_").str[0]
    datos["grupo"] = np.where(~datos["dept_id"].str.startswith("FOODS"), "hogar y hobbies",
                              np.where(datos["n_dias_snap"] >= DIAS_SNAP, "comida, semana SNAP", "comida, otra semana"))
    datos["cubierta"] = datos["unidades"] <= datos["punto_de_reorden"]
    datos["cubierta_regla"] = datos["unidades"] <= datos["reorden_regla"]
    print("\nCobertura en las 4 semanas, por estado y grupo (objetivo 0.95):")
    print(datos.groupby(["estado", "grupo"]).agg(series=("cubierta", "size"), cobertura=("cubierta", "mean"),
                                                 cobertura_regla=("cubierta_regla", "mean")).round(4).to_string())
