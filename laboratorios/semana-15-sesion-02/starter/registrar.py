"""Etapa 3: registra el modelo de la corrida mas barata de la ultima
ejecucion de entrenar.py y le pone el alias produccion.

    python registrar.py

El umbral elegido en validacion viaja con la version, como etiqueta: quien
use el modelo no tiene que adivinarlo.
"""

import logging

import mlflow
from mlflow import MlflowClient

logging.getLogger("mlflow").setLevel(logging.ERROR)

EXPERIMENTO = "cancelaciones-hotel"
NOMBRE = "cancelaciones-hotel"
ALIAS = "produccion"

experimento = mlflow.get_experiment_by_name(EXPERIMENTO)
corridas = mlflow.search_runs(experiment_ids=[experimento.experiment_id])
ultima = corridas["params.ejecucion"].max()
corridas = corridas[corridas["params.ejecucion"] == ultima]

# TODO 6: ordena las corridas de la ultima ejecucion de menor a mayor
# metrics.costo_validacion. La primera es la ganadora.
ganadora = corridas.iloc[0]

print(f"Ejecucion {ultima}:")
print(corridas[["tags.mlflow.runName", "metrics.costo_validacion", "params.umbral", "run_id"]].to_string(index=False))

cliente = MlflowClient()
version = mlflow.register_model(f"runs:/{ganadora['run_id']}/modelo", NOMBRE)
cliente.set_model_version_tag(NOMBRE, version.version, "umbral", ganadora["params.umbral"])

# TODO 7: pon el alias ALIAS en la version nueva.

print(f"Version {version.version} de {NOMBRE}: {ganadora['tags.mlflow.runName']}, umbral {ganadora['params.umbral']}")
print(f"Alias de {NOMBRE}: {cliente.get_registered_model(NOMBRE).aliases}")
