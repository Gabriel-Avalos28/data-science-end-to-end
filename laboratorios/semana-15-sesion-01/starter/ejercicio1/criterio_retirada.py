"""Ejercicio 1: el criterio de retirada del modelo de la tarifa, en codigo.

tarifas_noviembre.csv tiene los 1156 viajes de noviembre del monitoreo de
la Semana 13: la tarifa que estimo la version 1 del modelo, la que se
cobro, la zona de origen y si el viaje tenia tarifa fija. Este script
aplica, semana por semana, un criterio escrito antes de que pasara nada:
cuando se reentrena el modelo (ajustar), cuando se apaga (retirar) y que
grupos de pasajeros hay que revisar aunque el total se vea bien.

    python criterio_retirada.py
"""

import numpy as np
import pandas as pd

MAE_PRUEBA = 1.17

# El criterio. Cada numero es una decision, y queda escrito antes de mirar
# noviembre.
UMBRAL_AJUSTE = 1.5 * MAE_PRUEBA   # MAE semanal sobre el cual se reentrena
UMBRAL_DANO = 0.25                 # fraccion de pasajeros que paga mas de 20% sobre lo estimado
SEMANAS_SEGUIDAS = 2               # semanas seguidas sobre UMBRAL_DANO para apagar el modelo
INICIO_CAMBIO = "2026-11-16"       # los grupos se revisan con las semanas anteriores
MINIMO_GRUPO = 30                  # viajes minimos para juzgar una zona
VECES_GRUPO = 2                    # una zona se revisa si su dano es mas del doble del total


def leer_viajes(ruta):
    """Los viajes con su semana, su error y si el pasajero pago mas de 20%
    sobre lo estimado. Dado."""
    viajes = pd.read_csv(ruta)
    viajes["semana"] = pd.to_datetime(viajes["fecha_hora_inicio"]).dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")
    viajes["error"] = (viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]).abs()
    viajes["pagan_20_mas"] = viajes["tarifa_cobrada"] > 1.2 * viajes["tarifa_estimada"]
    return viajes


def resumen_semanal(viajes):
    """Por semana: "viajes", "mae" y "pagan_20_mas" (la fraccion). Dado."""
    return viajes.groupby("semana").agg(
        viajes=("error", "size"),
        mae=("error", "mean"),
        pagan_20_mas=("pagan_20_mas", "mean"),
    ).round(3)


def con_ajuste(resumen):
    """Agrega a una copia la columna booleana "ajustar"."""
    resumen = resumen.copy()
    # TODO 1: ajustar es True en las semanas cuyo MAE supera UMBRAL_AJUSTE.
    resumen["ajustar"] = resumen["mae"] > UMBRAL_AJUSTE  #---------el error paso 1.5 veces el de prueba: hay que reentrenar
    return resumen


def con_retiro(resumen):
    """Agrega a una copia la columna booleana "retirar"."""
    resumen = resumen.copy()
    # TODO 2: retirar es True cuando pagan_20_mas estuvo en UMBRAL_DANO o mas
    # durante SEMANAS_SEGUIDAS semanas seguidas, contando la actual: el
    # minimo de esas semanas (.rolling(SEMANAS_SEGUIDAS).min()) es mayor o
    # igual al umbral solo si todas lo son.
    minimo = resumen["pagan_20_mas"].rolling(SEMANAS_SEGUIDAS).min()  #---------la peor de las ultimas semanas; NaN en las primeras, que no tienen suficientes semanas atras
    resumen["retirar"] = minimo >= UMBRAL_DANO  #---------solo si TODAS las semanas seguidas hicieron dano (NaN >= x da False)
    return resumen


def zonas_a_revisar(viajes):
    """Las zonas de origen donde, antes del cambio, la fraccion de pasajeros
    que paga mas de 20% sobre lo estimado fue mas de VECES_GRUPO veces la del
    total, con al menos MINIMO_GRUPO viajes. Un DataFrame con "viajes" y
    "pagan_20_mas" por zona."""
    antes = viajes[viajes["semana"] < INICIO_CAMBIO]
    total = antes["pagan_20_mas"].mean()
    por_zona = antes.groupby("zona_origen").agg(
        viajes=("error", "size"),
        pagan_20_mas=("pagan_20_mas", "mean"),
    ).round(3)
    print(f"Antes del {INICIO_CAMBIO}, pagan mas de 20% sobre lo estimado: {total:.3f} del total")
    # TODO 3: deja solo las zonas con al menos MINIMO_GRUPO viajes y con
    # pagan_20_mas mayor que VECES_GRUPO * total.
    suficientes = por_zona["viajes"] >= MINIMO_GRUPO  #---------con pocos viajes la fraccion salta mucho por azar
    peor = por_zona["pagan_20_mas"] > VECES_GRUPO * total  #---------el dano en la zona es mas del doble que en el total
    return por_zona[suficientes & peor]


def con_decision(resumen):
    """Agrega a una copia la columna "decision": "retirar", "ajustar" o
    "mantener"."""
    resumen = resumen.copy()
    # TODO 4: retirar pesa mas que ajustar; si no hay ninguna de las dos,
    # mantener. Dos np.where, uno dentro del otro.
    resumen["decision"] = np.where(resumen["retirar"], "retirar",  #---------apagar pesa mas que reentrenar
                                   np.where(resumen["ajustar"], "ajustar", "mantener"))
    return resumen


if __name__ == "__main__":
    viajes = leer_viajes("tarifas_noviembre.csv")
    resumen = con_decision(con_retiro(con_ajuste(resumen_semanal(viajes))))
    print(resumen.to_string())
    print()
    print(zonas_a_revisar(viajes).to_string())
