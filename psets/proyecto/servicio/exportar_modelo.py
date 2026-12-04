"""Exporta la version de "m5-forecast-modelo" que tiene el alias "champion", con lo que necesita el
servicio para usarla. Se corre desde psets/proyecto/, con el servidor de MLflow levantado:

    python -m servicio.exportar_modelo

Deja tres archivos en servicio/, que no se suben al repositorio (se regeneran con este script) y
que la imagen lleva adentro, asi el contenedor no necesita llegar al servidor de MLflow:
- modelo.joblib: el pipeline entrenado (preparacion + LightGBM) de esa version.
- modelo_version.txt: el numero de version del registro que se exporto.
- cuantiles.json: los cuantiles del punto de reorden por departamento, guardados en la misma corrida.

La historia diaria (data/processed/obt_muestra.parquet) no se exporta: llega con un volumen.
"""

import json
import logging
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

logging.getLogger("mlflow").setLevel(logging.ERROR)

CARPETA = Path(__file__).resolve().parent
NOMBRE = "m5-forecast-modelo"
ALIAS = "champion"

if __name__ == "__main__":
    version = MlflowClient().get_model_version_by_alias(NOMBRE, ALIAS)
    modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE}@{ALIAS}")  #---------la version del alias, no un run_id fijo
    cuantiles = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/cuantiles.json")
    joblib.dump(modelo, CARPETA / "modelo.joblib")
    (CARPETA / "modelo_version.txt").write_text(version.version)  #---------el numero viaja junto al modelo
    (CARPETA / "cuantiles.json").write_text(json.dumps(cuantiles, indent=2) + "\n")
    print(f"Version {version.version} de {NOMBRE} ({ALIAS}, corrida del PSet 3 "
          f"{version.tags.get('corrida_decision', '-')}) guardada en servicio/modelo.joblib, "
          f"modelo_version.txt y cuantiles.json")
