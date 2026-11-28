"""La deriva del modelo de demanda: cuanto se mueve el PSI sin que nada cambie, y que pasa con el
PSI y con el costo de stock cuando hay deriva de datos o deriva conceptual. Se corre desde
psets/proyecto/, despues de python servicio/exportar_modelo.py:

    python -m monitoreo.deriva_proyecto

Usa los dias de prueba de 2016 (el modelo no los vio) y la version en produccion
(servicio/modelo.joblib). Cada ventana son 1,000 predicciones, las mismas que guarda el monitor
del servicio. Al final guarda la referencia del monitor en servicio/referencia_deriva.json, que
la imagen del servicio lleva adentro.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from modelado.pipeline_proyecto import CORTE, OBJETIVO, RUTA, agregar_features, columnas_modelo, costo_stock
from servicio.deriva import UMBRALES, VENTANA, proporciones_categoricas, proporciones_numericas, psi

CARPETA = Path(__file__).resolve().parent
RUTA_REFERENCIA = CARPETA.parent / "servicio" / "referencia_deriva.json"
RUTA_TABLA = CARPETA / "deriva_proyecto.csv"

modelo = joblib.load(CARPETA.parent / "servicio" / "modelo.joblib")
datos = agregar_features(pd.read_csv(RUTA))
entrenamiento = datos[datos["DATE"] < CORTE]
prueba = datos[datos["DATE"] >= CORTE].reset_index(drop=True)
prueba["estimadas"] = modelo.predict(prueba[columnas_modelo()])  #---------se predice una vez; las ventanas solo eligen filas

#---------la referencia: como se reparten las dos features en ENTRENAMIENTO
#---------precio_relativo: casillas por deciles (sin cortes repetidos: muchos precios valen exactamente 1.0)
cortes = sorted(set(np.round(np.quantile(entrenamiento["precio_relativo"].dropna(), np.linspace(0.1, 0.9, 9)), 4)))
categorias = sorted(entrenamiento["CAT_ID"].unique())
referencia = {
    "precio_relativo": {"cortes": cortes, "proporciones": proporciones_numericas(entrenamiento["precio_relativo"].tolist(), cortes).round(6).tolist()},
    "CAT_ID": {"categorias": categorias, "proporciones": proporciones_categoricas(entrenamiento["CAT_ID"].tolist(), categorias).round(6).tolist()},
}


def medir(ventana, unidades=None):
    """PSI de las dos features contra entrenamiento, y costo de stock y MAE del modelo."""
    reales = ventana[OBJETIVO] if unidades is None else unidades
    return {
        "psi_precio_relativo": round(psi(referencia["precio_relativo"]["proporciones"],
                                         proporciones_numericas(ventana["precio_relativo"].tolist(), cortes)), 4),
        "psi_categoria": round(psi(referencia["CAT_ID"]["proporciones"],
                                   proporciones_categoricas(ventana["CAT_ID"].tolist(), categorias)), 4),
        "costo_stock": round(float(costo_stock(reales, ventana["estimadas"])), 4),
        "mae": round(float(np.mean(np.abs(reales - ventana["estimadas"]))), 4),
    }


def ventana_normal(semilla):
    return prueba.sample(VENTANA, replace=True, random_state=semilla)


def ventana_de_ofertas(semilla, peso):
    """DERIVA DE DATOS: una temporada de promociones. Los dias con el producto en oferta
    (precio_relativo < 0.95) salen `peso` veces mas seguido. Son filas reales: su venta es real."""
    pesos = np.where(prueba["precio_relativo"] < 0.95, peso, 1)
    return prueba.sample(VENTANA, replace=True, weights=pesos, random_state=semilla)


def ventana_de_hogar(semilla, peso):
    """DERIVA DE DATOS: el servicio recibe sobre todo productos del hogar (por ejemplo, un tablero
    que solo mira ese departamento). Los dias de HOUSEHOLD salen `peso` veces mas seguido."""
    pesos = np.where(prueba["CAT_ID"] == "HOUSEHOLD", peso, 1)
    return prueba.sample(VENTANA, replace=True, weights=pesos, random_state=semilla)


def ventana_con_mas_demanda(semilla, factor):
    """DERIVA CONCEPTUAL: los mismos productos, tiendas, dias y precios, pero se vende `factor` veces
    mas (por ejemplo, cierra un competidor cercano). Cambia la relacion entre la entrada y las ventas."""
    ventana = ventana_normal(semilla)
    return ventana, ventana[OBJETIVO] * factor


if __name__ == "__main__":
    print(f"Prueba completa contra entrenamiento: {medir(prueba)}")

    #---------Paso 1: 200 ventanas normales, para saber cuanto se mueve el PSI solo por azar
    normales = pd.DataFrame([medir(ventana_normal(s)) for s in range(200)])
    print("\n200 ventanas normales de", VENTANA, "predicciones:")
    print(normales.describe(percentiles=[0.95]).loc[["mean", "95%", "max"]].round(4).to_string())

    #---------Paso 2: cada deriva con intensidad creciente, 10 ventanas por intensidad
    filas = [{"escenario": "normal (maximo de 200)", **normales.max().round(4).to_dict()}]
    for peso in [2, 4, 8]:
        filas.append({"escenario": f"datos: ofertas x{peso}",
                      **pd.DataFrame([medir(ventana_de_ofertas(s, peso)) for s in range(10)]).mean().round(4).to_dict()})
    for peso in [2, 4]:
        filas.append({"escenario": f"datos: hogar x{peso}",
                      **pd.DataFrame([medir(ventana_de_hogar(s, peso)) for s in range(10)]).mean().round(4).to_dict()})
    for factor in [1.1, 1.3, 1.5]:
        filas.append({"escenario": f"conceptual: +{round((factor - 1) * 100)}% de demanda",
                      **pd.DataFrame([medir(*ventana_con_mas_demanda(s, factor)) for s in range(10)]).mean().round(4).to_dict()})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RUTA_TABLA, index=False)
    print("\n" + tabla.to_string(index=False))

    #---------Paso 3: el umbral. Falsas alarmas en ventanas normales contra deteccion de las dos derivas de datos
    ofertas = pd.DataFrame([medir(ventana_de_ofertas(s, 4)) for s in range(200)])
    hogar = pd.DataFrame([medir(ventana_de_hogar(s, 2)) for s in range(200)])

    conceptual = pd.DataFrame([medir(*ventana_con_mas_demanda(s, 1.3)) for s in range(200)])

    def alerta(medidas, umbral_precio, umbral_categoria):
        return (medidas["psi_precio_relativo"] > umbral_precio) | (medidas["psi_categoria"] > umbral_categoria)

    #---------primero un mismo umbral para las dos, despues un umbral para cada una
    candidatos = [(u, u) for u in [0.05, 0.10, 0.15, 0.20]] + [(0.15, 0.05), (UMBRALES["precio_relativo"], UMBRALES["CAT_ID"])]
    umbrales = pd.DataFrame([{"umbral_precio": up, "umbral_categoria": uc,
                              "falsas_alarmas": alerta(normales, up, uc).mean(),
                              "deteccion_ofertas_x4": alerta(ofertas, up, uc).mean(),
                              "deteccion_hogar_x2": alerta(hogar, up, uc).mean(),
                              "deteccion_demanda_+30%": alerta(conceptual, up, uc).mean()}
                             for up, uc in dict.fromkeys(candidatos)])
    print(f"\nUmbrales (los del servicio son {UMBRALES}):\n" + umbrales.to_string(index=False))

    RUTA_REFERENCIA.write_text(json.dumps(referencia, indent=2))
    print(f"\nReferencia del monitor guardada en servicio/{RUTA_REFERENCIA.name}")
