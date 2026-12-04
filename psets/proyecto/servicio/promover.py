"""Pone el alias "champion" en una version de "m5-forecast-modelo", y lista las versiones con sus
metricas de prueba para ver la decision. Se corre desde psets/proyecto/:

    python -m servicio.promover 1        # pone champion en la version 1
    python -m servicio.promover          # sin numero: solo lista las versiones

Despues, python -m servicio.exportar_modelo exporta la version que quedo en champion.
Volver a la version anterior es lo mismo: promover el numero anterior y exportar otra vez.
"""

import logging
import sys

from mlflow import MlflowClient

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "m5-forecast-modelo"
ALIAS = "champion"  #---------el alias del PSet 3: la version que sirve el servicio


def listar(cliente):
    """Una linea por version: rol del PSet 3, metricas de prueba, alias y la corrida que reproduce."""
    for v in sorted(cliente.search_model_versions(f"name='{NOMBRE}'"), key=lambda v: int(v.version)):
        m = cliente.get_run(v.run_id).data.metrics
        aliases = cliente.get_model_version(NOMBRE, v.version).aliases
        print(f"Version {v.version} ({v.tags.get('rol_pset3', '-')}): WRMSSE {m['prueba_wrmsse']:.4f}, "
              f"WAPE {m['prueba_wape']:.4f}, exceso {m['prueba_exceso_usd']:.2f} USD "
              f"(regla {m['prueba_regla_exceso_usd']:.2f}), alias: {', '.join(aliases) or '-'}, "
              f"corrida del PSet 3: {v.tags.get('corrida_decision', '-')} "
              f"(reproduce: {v.tags.get('reproduce_decision', '-')})")


if __name__ == "__main__":
    cliente = MlflowClient()
    if len(sys.argv) > 1:
        version = sys.argv[1]
        cliente.set_registered_model_alias(NOMBRE, ALIAS, version)  #---------pone (o mueve) el alias
        cliente.set_model_version_tag(NOMBRE, version, "promovida_con", "servicio/promover.py")
    listar(cliente)
