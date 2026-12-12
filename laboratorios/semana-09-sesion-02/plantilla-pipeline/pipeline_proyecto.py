"""Preparacion de los datos de mi proyecto (M5, ventas diarias de Walmart), lista para produccion.

Las 2 features que decidi en mi notebook de la sesion pasada
(psets/proyecto/modelado/features_proyecto.ipynb) viven aqui, dentro de funciones. Otro codigo
importa este archivo en vez de copiar el codigo:

    from pipeline_proyecto import cargar_y_dividir, construir_preparacion

Para comprobar que corre de principio a fin, sin notebook (desde esta carpeta):

    python3 pipeline_proyecto.py

O en Docker, desde la carpeta semana-09-sesion-02:

    docker compose run --rm -w /app/plantilla-pipeline python-app python pipeline_proyecto.py
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# El mismo archivo de mi notebook de features: la muestra del 1% de obt_sales.csv.gz (sin los dias
# antes del lanzamiento) que guarda ese notebook, con fecha_lanzamiento y precio_promedio ya unidos.
# precio_promedio se calculo solo con entrenamiento (antes de CORTE), sobre el archivo completo.
# En Docker, el docker-compose pone RUTA_DATOS apuntando a la carpeta montada en /features.
RAIZ = Path(__file__).resolve().parents[3]
RUTA_DATOS = os.environ.get("RUTA_DATOS", str(RAIZ / "psets/proyecto/data/processed/muestra_con_features.csv.gz"))

OBJETIVO = "UNITS"  # unidades vendidas de un producto en una tienda en un dia
NUMERICAS = ["SELL_PRICE", "precio_relativo", "dias_desde_lanzamiento"]  # se imputan y se escalan
CATEGORICAS = ["CAT_ID", "STORE_ID", "WEEKDAY"]  # se codifican con one-hot
YA_LISTAS = ["IS_WEEKEND", "IS_EVENT_DAY", "IS_SNAP"]  # ya son 1/0, pasan sin cambios
# Fuera: REVENUE, IS_SALES_SPIKE e IS_SUSPECTED_STOCKOUT_* no existen al predecir (fuga), ITEM_ID
# tiene 3049 productos (one-hot crearia 3049 columnas) y DATE solo sirve para dividir.

# Mi modelo predice ventas futuras: entreno con todo hasta 2015 y pruebo con 2016.
CORTE = "2016-01-01"


def agregar_features(datos):
    datos = datos.copy()
    # Feature 1: cuantos dias lleva el producto a la venta en esa tienda.
    datos["dias_desde_lanzamiento"] = (pd.to_datetime(datos["DATE"]) - pd.to_datetime(datos["fecha_lanzamiento"])).dt.days
    # Feature 2: el precio del dia dividido para el precio promedio de entrenamiento del producto.
    datos["precio_relativo"] = datos["SELL_PRICE"] / datos["precio_promedio"]
    datos[YA_LISTAS] = datos[YA_LISTAS].astype(int)  # vienen como True/False
    return datos


def cargar_y_dividir(ruta=RUTA_DATOS):
    datos = agregar_features(pd.read_csv(ruta))
    X = datos[NUMERICAS + CATEGORICAS + YA_LISTAS]
    y = datos[OBJETIVO]
    # Divido por fecha: si dividiera al azar, el modelo entrenaria con dias de 2016 para predecir
    # dias de 2015, o sea que veria el futuro.
    es_entrenamiento = datos["DATE"] < CORTE
    return X[es_entrenamiento], X[~es_entrenamiento], y[es_entrenamiento], y[~es_entrenamiento]


def construir_preparacion():
    return ColumnTransformer([
        ("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), NUMERICAS),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAS),
        ("ya_listas", "passthrough", YA_LISTAS),
    ])


# Esto corre con "python3 pipeline_proyecto.py", pero no cuando otro archivo hace
# "from pipeline_proyecto import ...".
if __name__ == "__main__":
    X_ent, X_prueba, y_ent, y_prueba = cargar_y_dividir()
    print("Vacios en entrenamiento:", X_ent.isna().sum()[lambda s: s > 0].to_dict())
    print("Vacios en prueba:", X_prueba.isna().sum()[lambda s: s > 0].to_dict())

    preparacion = construir_preparacion()
    X_ent_listo = preparacion.fit_transform(X_ent)  # aprende solo con entrenamiento
    X_prueba_listo = preparacion.transform(X_prueba)  # prueba solo se transforma
    print("Entrenamiento:", X_ent_listo.shape, "Prueba:", X_prueba_listo.shape)
    print(list(preparacion.get_feature_names_out()))

    # Comprobacion: las medianas del imputador son las de entrenamiento, no las de todo el dataset.
    medianas = preparacion.named_transformers_["numericas"].named_steps["imputar"].statistics_
    todo = pd.concat([X_ent, X_prueba])
    print("Medianas que aprendio el imputador:", {c: round(float(m), 4) for c, m in zip(NUMERICAS, medianas)})
    print("Medianas de entrenamiento:", X_ent[NUMERICAS].median().round(4).to_dict())
    print("Medianas de todo el dataset:", todo[NUMERICAS].median().round(4).to_dict())
    print("Vacios despues de preparar:", int(pd.isna(X_prueba_listo).sum()))
