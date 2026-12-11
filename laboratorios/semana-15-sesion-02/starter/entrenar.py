"""Etapa 2: entrena la linea base y el bosque aleatorio con el periodo de
entrenamiento, elige el umbral de cada uno por costo en validacion y
registra las dos corridas en MLflow.

    python entrenar.py

Cada vez que lo corres agrega dos corridas al experimento, con el mismo
parametro "ejecucion": registrar.py elige solo entre las de la ultima.
"""

import logging
import time

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from hotel import CATEGORICAS, NUMERICAS, OBJETIVO, UMBRALES, X, costo, leer, preparacion

logging.getLogger("mlflow").setLevel(logging.ERROR)

EXPERIMENTO = "cancelaciones-hotel"
MODELOS = {
    "linea-base": LogisticRegression(max_iter=1000),
    "bosque": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=42),
}


def mejor_umbral(y, probabilidad):
    """El umbral de UMBRALES con el menor costo, y ese costo."""
    # TODO 3: calcula el costo de cada umbral de UMBRALES con la funcion costo
    # de hotel.py y devuelve el umbral mas barato junto con su costo.
    return 0.5, costo(y, probabilidad, 0.5)


if __name__ == "__main__":
    entrenamiento = leer("entrenamiento")
    validacion = leer("validacion")
    y_validacion = validacion[OBJETIVO]
    sin_modelo = costo(y_validacion, np.zeros(len(validacion)), 0.5)
    ejecucion = time.strftime("%Y-%m-%d %H:%M:%S")

    mlflow.set_experiment(EXPERIMENTO)
    print(f"Entrenamiento: {len(entrenamiento)} reservas. Validacion: {len(validacion)} reservas.")
    for nombre, estimador in MODELOS.items():
        modelo = Pipeline([("preparar", preparacion()), ("modelo", estimador)])
        modelo.fit(X(entrenamiento), entrenamiento[OBJETIVO])
        probabilidad = modelo.predict_proba(X(validacion))[:, 1]
        umbral, costo_validacion = mejor_umbral(y_validacion, probabilidad)
        marcadas = probabilidad >= umbral
        metricas = {
            "costo_validacion": costo_validacion,
            "recall": round(float(((y_validacion == 1) & marcadas).sum() / (y_validacion == 1).sum()), 4),
            "precision": round(float(((y_validacion == 1) & marcadas).sum() / max(marcadas.sum(), 1)), 4),
        }

        mlflow.start_run(run_name=nombre)
        mlflow.log_params({
            "modelo": nombre,
            "umbral": umbral,
            "ejecucion": ejecucion,
            "columnas": ", ".join(NUMERICAS + CATEGORICAS),
        })
        # TODO 4: registra en la corrida las metricas y el pipeline entrenado,
        # como artefacto "modelo".
        mlflow.end_run()

        print(f"{nombre:>11}: umbral {umbral}, costo {costo_validacion} euros, "
              f"recall {metricas['recall']}, precision {metricas['precision']}")

    print(f"{'sin modelo':>11}: {sin_modelo} euros (no se sobrevende ninguna habitacion)")
