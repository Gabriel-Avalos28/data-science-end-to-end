"""Ejercicio 2: el criterio de retirada del modelo de fraude, en codigo.

Los mismos pagos de noviembre de la Semana 13 (predicciones_fraude.csv y
contracargos.csv), mas el origen de cada tarjeta (tarjetas.csv). Hoy es 14
de diciembre. Este script aplica el mismo tipo de criterio que el
Ejercicio 1: cuando se reentrena el modelo, cuando se apaga, que grupo de
clientes hay que revisar y, nuevo aqui, que semanas todavia no se pueden
juzgar porque sus fraudes no terminaron de confirmarse.

    python criterio_fraude.py

Despues de resolver, corre python comprobar.py hasta que los cinco pasos
digan OK.
"""

import numpy as np
import pandas as pd

HOY = "2026-12-14"
DEMORA_MAXIMA = 21                 # dias que puede tardar en confirmarse un fraude
COSTO_FRAUDE_NO_DETECTADO = 40
COSTO_FALSA_ALARMA = 3
RECALL_PRUEBA = 0.661

# El criterio.
UMBRAL_AJUSTE = 0.75 * RECALL_PRUEBA   # recall semanal bajo el cual se reentrena
COSTO_NORMAL = 867                     # costo de una semana normal (Semana 14, Sesion 2)
VECES_COSTO = 2                        # una semana hace dano si cuesta el doble de una normal
SEMANAS_SEGUIDAS = 2                   # semanas seguidas con dano para apagar el modelo
INICIO_CAMBIO = "2026-11-16"
MINIMO_GRUPO = 200                     # pagos legitimos minimos para juzgar un grupo
VECES_GRUPO = 2                        # un grupo se revisa si su tasa de falsas alarmas es mas del doble


def leer_pagos(predicciones, contracargos, tarjetas, hoy):
    """Los pagos con su semana, si es fraude confirmado hasta hoy, el origen
    de la tarjeta y si su semana ya es madura. Dado."""
    pagos = predicciones.merge(tarjetas, on="id_pago")
    pagos["semana"] = pd.to_datetime(pagos["fecha_hora"]).dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")
    confirmados = set(contracargos.loc[contracargos["fecha_confirmacion"] <= hoy, "id_pago"])
    pagos["es_fraude"] = pagos["id_pago"].isin(confirmados)
    domingo = pd.to_datetime(pagos["semana"]) + pd.Timedelta(days=6)
    pagos["madura"] = domingo + pd.Timedelta(days=DEMORA_MAXIMA) <= pd.Timestamp(hoy)
    pagos["falsa_alarma"] = ~pagos["es_fraude"] & (pagos["revisar"] == 1)
    return pagos


def resumen_semanal(pagos):
    """Por semana: "fraudes", "recall", "costo" y "madura". Dado."""
    pagos = pagos.copy()
    pagos["no_detectado"] = pagos["es_fraude"] & (pagos["revisar"] == 0)
    resumen = pagos.groupby("semana").agg(
        fraudes=("es_fraude", "sum"),
        no_detectados=("no_detectado", "sum"),
        falsas_alarmas=("falsa_alarma", "sum"),
        madura=("madura", "first"),
    )
    resumen["recall"] = (1 - resumen["no_detectados"] / resumen["fraudes"]).round(3)
    resumen["costo"] = resumen["no_detectados"] * COSTO_FRAUDE_NO_DETECTADO + resumen["falsas_alarmas"] * COSTO_FALSA_ALARMA
    return resumen[["fraudes", "recall", "costo", "madura"]]


def con_ajuste(resumen):
    """Agrega a una copia la columna booleana "ajustar"."""
    resumen = resumen.copy()
    # TODO 1: ajustar es True en las semanas con recall menor que
    # UMBRAL_AJUSTE.
    resumen["ajustar"] = resumen["recall"] < UMBRAL_AJUSTE  #---------detecta menos de 3/4 de lo que detectaba en prueba: hay que reentrenar
    return resumen


def con_retiro(resumen):
    """Agrega a una copia la columna booleana "retirar"."""
    resumen = resumen.copy()
    # TODO 2: retirar es True cuando el costo estuvo en VECES_COSTO *
    # COSTO_NORMAL o mas durante SEMANAS_SEGUIDAS semanas seguidas, contando
    # la actual.
    minimo = resumen["costo"].rolling(SEMANAS_SEGUIDAS).min()  #---------la semana mas barata de las ultimas; NaN en la primera
    resumen["retirar"] = minimo >= VECES_COSTO * COSTO_NORMAL  #---------solo si TODAS las semanas seguidas costaron el doble de una normal
    return resumen


def grupos_a_revisar(pagos):
    """Los origenes de tarjeta donde, antes del cambio y entre los pagos
    legitimos, la tasa de falsas alarmas fue mas de VECES_GRUPO veces la del
    total, con al menos MINIMO_GRUPO pagos legitimos. Un DataFrame con
    "pagos" y "falsas_alarmas" (la tasa) por origen."""
    legitimos = pagos[(pagos["semana"] < INICIO_CAMBIO) & ~pagos["es_fraude"]]
    total = legitimos["falsa_alarma"].mean()
    por_grupo = legitimos.groupby("origen_tarjeta").agg(
        pagos=("falsa_alarma", "size"),
        falsas_alarmas=("falsa_alarma", "mean"),
    ).round(3)
    print(f"Antes del {INICIO_CAMBIO}, falsas alarmas entre los pagos legitimos: {total:.3f} del total")
    # TODO 3: deja solo los grupos con al menos MINIMO_GRUPO pagos y con
    # falsas_alarmas mayor que VECES_GRUPO * total.
    suficientes = por_grupo["pagos"] >= MINIMO_GRUPO  #---------con pocos pagos la tasa salta mucho por azar
    peor = por_grupo["falsas_alarmas"] > VECES_GRUPO * total  #---------a este grupo lo molestamos mas del doble que al total
    return por_grupo[suficientes & peor]


def con_decision(resumen):
    """Agrega a una copia la columna "decision": "retirar", "ajustar" o
    "mantener", con el mismo orden que el Ejercicio 1."""
    resumen = resumen.copy()
    # Retirar pesa mas que ajustar; si no hay ninguna de las dos, mantener.
    resumen["decision"] = np.where(resumen["retirar"], "retirar",  #---------apagar pesa mas que reentrenar
                                   np.where(resumen["ajustar"], "ajustar", "mantener"))
    return resumen


def con_espera(resumen):
    """Cambia a "esperar" la decision de las semanas que no son maduras: sus
    fraudes todavia se estan confirmando, y su recall y su costo no son los
    definitivos."""
    resumen = resumen.copy()
    # Las semanas con madura en False pasan a "esperar"; las demas conservan
    # su decision.
    resumen["decision"] = np.where(resumen["madura"], resumen["decision"], "esperar")  #---------sus fraudes pueden seguir llegando hasta 21 dias despues: todavia no se juzga
    return resumen


if __name__ == "__main__":
    pagos = leer_pagos(pd.read_csv("predicciones_fraude.csv"), pd.read_csv("contracargos.csv"), pd.read_csv("tarjetas.csv"), HOY)
    resumen = con_espera(con_decision(con_retiro(con_ajuste(resumen_semanal(pagos)))))
    print(f"Al {HOY}:")
    print(resumen.to_string())
    print()
    print(grupos_a_revisar(pagos).to_string())
