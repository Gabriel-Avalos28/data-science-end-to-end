"""Etapa 4: cada lunes, puntua las reservas que llegan esa semana con la
version produccion del modelo y marca cuales sobrevender.

    python puntuar_semana.py 2017-08-07

Escribe semana_<lunes>.csv, una fila por reserva, con la version del modelo
que la puntuo.
"""

import logging
import sys

import duckdb
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from hotel import RUTA_DB, X

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "cancelaciones-hotel"
ALIAS = "produccion"


def reservas_de_la_semana(lunes):
    """Las reservas de reservas_modelo que llegan entre el lunes y el
    domingo, los dos incluidos, ordenadas por arrival_date e id_reserva."""
    domingo = (pd.Timestamp(lunes) + pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    con = duckdb.connect(RUTA_DB)
    # TODO 8: la consulta. Las fechas en texto 'AAAA-MM-DD' se comparan
    # directo con arrival_date.
    reservas = con.execute("SELECT * FROM reservas_modelo LIMIT 0").df()
    con.close()
    return reservas


def puntuar(modelo, reservas, umbral, version):
    """Una fila por reserva, en el mismo orden, con id_reserva, arrival_date,
    probabilidad (redondeada a 3 decimales), sobrevender (True si la
    probabilidad es mayor o igual que el umbral) y version_modelo."""
    # TODO 9: arma la tabla con las cinco columnas del docstring.
    return pd.DataFrame({"id_reserva": reservas["id_reserva"], "sobrevender": False})


if __name__ == "__main__":
    lunes = sys.argv[1]
    cliente = MlflowClient()
    version = cliente.get_model_version_by_alias(NOMBRE, ALIAS)
    umbral = float(version.tags["umbral"])
    modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE}@{ALIAS}")

    reservas = reservas_de_la_semana(lunes)
    salida = puntuar(modelo, reservas, umbral, version.version)
    salida.to_csv(f"semana_{lunes}.csv", index=False)

    print(f"Version {version.version}, umbral {umbral}: {len(salida)} llegadas, "
          f"{int(salida['sobrevender'].sum())} para sobrevender")
    print(salida.head(8).to_string(index=False))
