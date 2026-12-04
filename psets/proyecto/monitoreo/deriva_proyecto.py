"""Simulacion de deriva del proyecto (Semana 14, adaptada al modelo semanal): de donde salen los umbrales
del monitor del servicio y como se distingue la deriva de datos de la deriva conceptual.
Se corre desde psets/proyecto/, despues de python -m servicio.exportar_modelo:

    python -m monitoreo.deriva_proyecto

1. Referencia: la distribucion de las features vigiladas en las filas con que se entreno el modelo
   (desarrollo: 104 semanas, de abril de 2014 a abril de 2016).
2. Ventanas normales: cada una de esas 104 semanas, como si fuera un lote. Su PSI es lo que se mueve
   solo por la temporada y el azar, sin que nada cambie. El umbral de cada feature es 1.5 veces el
   maximo de esas 104 ventanas: ninguna semana normal habria alertado.
3. Escenarios sobre las 4 semanas de prueba (lotes reales de 2016 que el modelo no vio):
   - sin cambio;
   - deriva de DATOS: una ola de promociones (30% de las series bajan su precio 25%) y un cambio de
     surtido (el lote trae 3 veces mas comida); las ventas reales no cambian;
   - deriva CONCEPTUAL: la demanda sube 10% o 30% con las mismas features (lo que pasaria con un
     competidor que cierra cerca o un cambio en el habito de compra).
   En cada uno se mide el PSI (lo que ve el servicio el lunes, sin la verdad) y el WRMSSE y el sesgo
   (lo que ve monitoreo/desempeno.py el domingo siguiente, con la verdad).

Guarda servicio/referencia_deriva.json (referencia y umbrales, la lee el servicio) y
monitoreo/deriva_proyecto.csv (todas las ventanas).
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from modelado import config_proyecto as config
from modelado.features_proyecto import FEATURES
from modelado.pipeline_proyecto import cargar_tabla, dividir, metricas
from servicio.deriva import proporciones, psi

CARPETA = Path(__file__).resolve().parent
RUTA_REFERENCIA = CARPETA.parent / "servicio" / "referencia_deriva.json"
RUTA_RESULTADOS = CARPETA / "deriva_proyecto.csv"
# Las features que vigila el servicio: el precio frente a su historia (promociones), el nivel de ventas
# reciente (la feature que mas pesa y la base de la regla) y la mezcla de departamentos (surtido).
VIGILADAS = {"precio_rel_91d": "numerica", "ventas_28d": "numerica", "dept_id": "categorica"}
MARGEN = 1.5          # umbral = 1.5 veces el maximo PSI de las semanas normales
SEMILLA = config.SEMILLA


def referencia(tabla):
    """Cortes por deciles (numericas) o categorias (categoricas), y las proporciones de `tabla` en ellos."""
    ref = {}
    for nombre, tipo in VIGILADAS.items():
        valores = tabla[nombre]
        if tipo == "numerica":
            cortes = np.unique(np.nanquantile(valores.to_numpy(float), np.linspace(0.1, 0.9, 9))).tolist()
            ref[nombre] = {"tipo": tipo, "cortes": cortes}
        else:
            ref[nombre] = {"tipo": tipo, "categorias": sorted(valores.astype(str).unique().tolist())}
        ref[nombre]["proporciones"] = proporciones(valores.tolist(), ref[nombre]).tolist()
    return ref


def psi_de_lote(lote, ref):
    return {nombre: psi(r["proporciones"], proporciones(lote[nombre].tolist(), r)) for nombre, r in ref.items()}


def umbrales_de(normales):
    """1.5 veces el maximo PSI de las ventanas normales, redondeado hacia arriba a 3 decimales."""
    return {f: float(np.ceil(MARGEN * normales[f].max() * 1000) / 1000) for f in VIGILADAS}


# ---------- Escenarios: cada uno recibe el lote real de una semana y devuelve (lote, y) ----------
def promociones(lote, rng):
    """30% de las series bajan su precio 25% el dia previo al origen: cambia precio y precio_rel_91d."""
    lote = lote.copy()
    en_oferta = rng.random(len(lote)) < 0.30
    lote.loc[en_oferta, "precio"] *= 0.75
    lote.loc[en_oferta, "precio_rel_91d"] *= 0.75
    return lote, lote["y"]


def surtido(lote, rng):
    """El lote trae 3 veces mas peso de comida: se remuestrean las series con FOODS pesando el triple."""
    peso = np.where(lote["cat_id"] == "FOODS", 3.0, 1.0)
    idx = rng.choice(len(lote), size=len(lote), replace=True, p=peso / peso.sum())
    lote = lote.iloc[np.sort(idx)].copy()
    lote["item_id"] = lote["item_id"] + "#" + pd.Series(range(len(lote)), index=lote.index).astype(str)  # series distintas
    return lote, lote["y"]


def demanda(factor):
    def escenario(lote, rng):
        return lote, rng.poisson(lote["y"].to_numpy(float) * factor).astype(float)  # mismas features, otra demanda
    return escenario


ESCENARIOS = {
    "sin cambio": ("ninguna", lambda lote, rng: (lote, lote["y"])),
    "promociones (30% de series, precio -25%)": ("datos", promociones),
    "surtido (3 veces mas comida)": ("datos", surtido),
    "demanda +10%": ("conceptual", demanda(1.10)),
    "demanda +30%": ("conceptual", demanda(1.30)),
}


if __name__ == "__main__":
    modelo = joblib.load(CARPETA.parent / "servicio" / "modelo.joblib")
    desarrollo, prueba = dividir(cargar_tabla())
    ref = referencia(desarrollo)

    filas = []
    for origen, lote in desarrollo.groupby("origen"):
        filas.append({"escenario": "normal (semana de entrenamiento)", "tipo": "ninguna", "origen": origen,
                      "series": len(lote), **psi_de_lote(lote, ref)})
    normales = pd.DataFrame(filas)
    umbrales = umbrales_de(normales)

    rng = np.random.default_rng(SEMILLA)
    for nombre, (tipo, escenario) in ESCENARIOS.items():
        for origen, lote in prueba.groupby("origen"):
            lote, y = escenario(lote, rng)
            pred = modelo.predict(lote[FEATURES])
            m = metricas(lote.assign(y=np.asarray(y, float)), pred)
            filas.append({"escenario": nombre, "tipo": tipo, "origen": origen, "series": len(lote),
                          **psi_de_lote(lote, ref), "wrmsse": m["wrmsse"], "sesgo": m["sesgo"]})
    resultados = pd.DataFrame(filas)
    resultados["alerta_psi"] = np.column_stack([resultados[f] > u for f, u in umbrales.items()]).any(axis=1)
    resultados["veces_la_referencia"] = resultados["wrmsse"] / config.WRMSSE_PRUEBA_DECISION
    resultados.round(4).to_csv(RUTA_RESULTADOS, index=False)

    RUTA_REFERENCIA.write_text(json.dumps({"features": ref, "umbrales": umbrales, "ventana": 3000,
                                           "filas_referencia": len(desarrollo)}, indent=2) + "\n")

    pd.set_option("display.width", 200)
    print(f"Referencia: {len(desarrollo):,} filas de entrenamiento. PSI de las {len(normales)} semanas normales:")
    print(normales[list(VIGILADAS)].describe().loc[["mean", "50%", "max"]].round(4).to_string())
    print(f"\nUmbrales ({MARGEN} veces el maximo normal): {umbrales}")
    print(f"Semanas normales que habrian alertado: {int(resultados.loc[:len(normales) - 1, 'alerta_psi'].sum())}")
    print("\nEscenarios sobre las 4 semanas de prueba (promedio de las 4 semanas; alerta = semanas con alerta):")
    resumen = resultados[resultados["escenario"] != "normal (semana de entrenamiento)"].groupby(
        ["escenario", "tipo"], sort=False).agg(**{f: (f, "mean") for f in VIGILADAS}, alerta=("alerta_psi", "sum"),
                                               wrmsse=("wrmsse", "mean"), sesgo=("sesgo", "mean"),
                                               veces=("veces_la_referencia", "mean"))
    print(resumen.round(4).to_string())
    print(f"\nReferencia y umbrales en {RUTA_REFERENCIA.relative_to(CARPETA.parent)}, ventanas en {RUTA_RESULTADOS.name}")
