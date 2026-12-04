"""Entrena el modelo de la decision del PSet 3, comprueba que reproduce su corrida y lo registra como
una version nueva de "m5-forecast-modelo" en el registro de modelos de MLflow.

Se corre desde psets/proyecto/, como modulo, con el servidor de MLflow levantado y la muestra
construida (python -m modelado.muestra_proyecto):

    python -m servicio.registrar_modelo              # el champion: LightGBM (corrida 99727a2e...)
    python -m servicio.registrar_modelo --retador    # el challenger: bosque aleatorio (corrida 2c5a97ee...)

Cada vez que se corre crea una version nueva: ninguna reemplaza a otra. No pone el alias "champion":
eso lo decide servicio/promover.py, despues de comparar las metricas.

La version guarda, ademas del modelo:
- los cuantiles del punto de reorden por departamento (cuantiles.json), calibrados con las predicciones
  fuera de muestra de los 5 cortes de desarrollo, como en el PSet 3;
- las etiquetas corrida_decision (el run_id del PSet 3) y reproduce_decision (si el WRMSSE de prueba
  coincide con el que registro esa corrida).
"""

import argparse
import logging
import time

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from modelado import config_proyecto as config
from modelado.muestra_proyecto import cargar_muestra
from modelado.features_proyecto import FEATURES, construir_tabla_semanal
from modelado.pipeline_proyecto import (COLUMNAS_DIARIAS, HIPERPARAMETROS_CAMPEON, HIPERPARAMETROS_RETADOR, calibrar_cuantiles,
                                        construir_regla, dividir, entrenar, fuera_de_muestra, inventario,
                                        metricas, modelo_final, modelo_retador)

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "m5-forecast-modelo"           # el mismo nombre del registro del PSet 3
EXPERIMENTO = "m5-forecast-servicio"
# La corrida de cada modelo en el PSet 3 y el WRMSSE de prueba que registro (docs/decision_modelo.md).
DECISION = {
    "champion": {"run_id": config.RUN_ID_DECISION, "wrmsse": config.WRMSSE_PRUEBA_DECISION},
    "challenger": {"run_id": "2c5a97ee8bba4ee3a4637ff88534c2d6", "wrmsse": 0.7625761051895743},
}
TOLERANCIA = 1e-6   # otra version de numpy o scikit-learn puede mover los ultimos decimales, no mas


def main():
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument("--retador", action="store_true", help="registrar el challenger en vez del champion")
    rol = "challenger" if argumentos.parse_args().retador else "champion"
    modelo, hiper = (modelo_retador(), HIPERPARAMETROS_RETADOR) if rol == "challenger" else (modelo_final(), HIPERPARAMETROS_CAMPEON)

    diario, meta = cargar_muestra(COLUMNAS_DIARIAS)  #---------falla si la huella de la muestra no es la de su meta
    desarrollo, prueba = dividir(construir_tabla_semanal(diario))
    del diario

    inicio = time.perf_counter()
    entrenar(modelo, desarrollo)
    segundos = time.perf_counter() - inicio
    pred = modelo.predict(prueba[FEATURES])
    regla = construir_regla().fit(desarrollo[FEATURES], desarrollo["y"])
    pred_regla = regla.predict(prueba[FEATURES])

    #---------punto de reorden: cuantiles por departamento con predicciones fuera de muestra (5 cortes de desarrollo)
    cuantiles = calibrar_cuantiles(fuera_de_muestra(modelo, desarrollo))
    cuantiles_regla = calibrar_cuantiles(fuera_de_muestra(construir_regla(), desarrollo))
    negocio = inventario(prueba["y"], pred, prueba["_escala"], prueba["precio"], prueba["dept_id"], cuantiles=cuantiles)
    negocio_regla = inventario(prueba["y"], pred_regla, prueba["_escala"], prueba["precio"], prueba["dept_id"],
                               cuantiles=cuantiles_regla)

    m = metricas(prueba, pred)
    valores = {**{f"prueba_{k}": v for k, v in m.items()},
               **{f"prueba_{k}": negocio[k] for k in ["servicio", "exceso_usd", "faltante_usd"]},
               **{f"prueba_regla_{k}": v for k, v in metricas(prueba, pred_regla).items()},
               **{f"prueba_regla_{k}": negocio_regla[k] for k in ["servicio", "exceso_usd", "faltante_usd"]},
               "segundos_entrenamiento": segundos}
    for o in sorted(prueba["origen"].unique()):
        filas = (prueba["origen"] == o).to_numpy()
        valores[f"prueba_wrmsse_origen_{o}"] = metricas(prueba[filas], pred[filas])["wrmsse"]

    decision = DECISION[rol]
    es_la_misma_muestra = meta["sha256"] == config.HUELLA_DECISION
    reproduce = es_la_misma_muestra and abs(m["wrmsse"] - decision["wrmsse"]) < TOLERANCIA

    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name=f"{rol}-{'lgbm' if rol == 'champion' else 'rf'}"):
        mlflow.log_params({**hiper, "rol": rol, "log_objetivo": False, "log_features": False,
                           "huella_datos": meta["sha256"], "filas_entrenamiento": len(desarrollo),
                           "filas_prueba": len(prueba), "origen_prueba_ini": config.D_PRUEBA_INI})
        mlflow.log_metrics(valores)
        mlflow.log_dict(cuantiles, "cuantiles.json")
        mlflow.set_tags({"corrida_decision": decision["run_id"], "reproduce_decision": str(reproduce)})
        info = mlflow.sklearn.log_model(modelo, "modelo", registered_model_name=NOMBRE)
    version = info.registered_model_version
    cliente = MlflowClient()
    for clave, valor in {"rol_pset3": rol, "corrida_decision": decision["run_id"],
                         "reproduce_decision": str(reproduce), "huella_datos": meta["sha256"][:12]}.items():
        cliente.set_model_version_tag(NOMBRE, version, clave, valor)

    print(f"Version {version} de {NOMBRE} ({rol}): entrenada con {len(desarrollo):,} filas en {segundos:.0f} s")
    print(f"  Prueba (4 origenes, {len(prueba):,} filas): WRMSSE {m['wrmsse']:.10f}, WAPE {m['wape']:.4f}, "
          f"sesgo {m['sesgo']:+.4f}, MAE {m['mae']:.4f}")
    print(f"  Punto de reorden al {config.NIVEL_SERVICIO:.0%}: servicio {negocio['servicio']:.4f}, "
          f"exceso {negocio['exceso_usd']:.4f} USD por serie-semana (regla: {negocio_regla['exceso_usd']:.4f})")
    print(f"  Muestra {'igual a' if es_la_misma_muestra else 'DISTINTA de'} la del PSet 3 (huella {meta['sha256'][:12]})")
    print(f"  Corrida del PSet 3 {decision['run_id']}: WRMSSE {decision['wrmsse']:.10f} -> "
          f"{'la reproduce' if reproduce else 'NO la reproduce'} (diferencia {m['wrmsse'] - decision['wrmsse']:+.2e})")


if __name__ == "__main__":
    main()
