"""Simula las 4 semanas de prueba del PSet 3 (25 de abril a 22 de mayo de 2016, que el modelo no vio al
entrenar) con el servicio en produccion. Se corre desde psets/proyecto/, despues de
python -m servicio.exportar_modelo:

    python -m monitoreo.simular_ventas

Cada lunes manda al servicio un lote con las 3,000 series de la muestra (con TestClient: pasa por la
validacion, el middleware, el registro y el monitor de deriva, como una peticion real) y anota en
monitoreo/ventas_reales.csv las unidades que de verdad se vendieron esa semana: lo que el sistema de
ventas reporta el domingo. Al final manda 5 lotes mal formados, como los de un sistema de pedidos
desactualizado.
"""

import os
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from modelado import config_proyecto as config
from modelado.features_proyecto import historia_semanal
from modelado.pipeline_proyecto import fecha_de_d_num

CARPETA = Path(__file__).resolve().parent
RUTA_REGISTRO = CARPETA / "predicciones.jsonl"
RUTA_VENTAS = CARPETA / "ventas_reales.csv"
ORIGENES = list(range(config.D_PRUEBA_INI, config.D_FIN - config.HORIZONTE + 2, 7))  # 1914, 1921, 1928, 1935

if __name__ == "__main__":
    #---------empieza con un registro limpio, para que el reporte sea solo de esta simulacion
    for ruta in [RUTA_REGISTRO, RUTA_VENTAS]:
        ruta.unlink(missing_ok=True)
    os.environ["RUTA_REGISTRO"] = str(RUTA_REGISTRO)

    from servicio import api  # noqa: E402  (despues de fijar RUTA_REGISTRO)

    cliente = TestClient(api.app)
    series = [{"item_id": i, "store_id": s} for i, s in api.posiciones]
    semanas = historia_semanal(api.historia)  #---------el total vendido de cada serie en cada semana de la rejilla

    ventas = []
    for origen in ORIGENES:
        fecha = fecha_de_d_num(origen).date().isoformat()
        respuesta = cliente.post("/predecir", json={"fecha_origen": fecha, "series": series})
        cuerpo = respuesta.json()
        print(f"Lote del {fecha}: {respuesta.status_code}, {len(cuerpo['pronosticos']):,} series pronosticadas, "
              f"{len(cuerpo['sin_pronostico'])} sin pronostico, alerta de deriva: {cuerpo['alerta_deriva']}")
        #---------la verdad llega por semana, producto y tienda, no por id_lote
        reales = semanas[semanas["origen"] == origen]
        ventas.append(pd.DataFrame({"fecha_origen": fecha, "item_id": reales["item_id"],
                                    "store_id": reales["store_id"], "unidades": reales["total"]}))

    for cambio in [{"fecha_origen": "2016-05-23"}, {"fecha_origen": "2016-04-26"}, {"series": []},
                   {"series": [{"item_id": "FOODS_3_090"}]}, {"series": [{"item_id": "FOODS_3_999", "store_id": "CA_1"}]}]:
        cliente.post("/predecir", json={"fecha_origen": "2016-04-25", "series": series[:2], **cambio})  # 422

    pd.concat(ventas).to_csv(RUTA_VENTAS, index=False)
    print(f"Registro en {RUTA_REGISTRO.name}, ventas reales en {RUTA_VENTAS.name}")
    print("Metricas del sistema:", cliente.get("/metricas").json())
    print("Deriva de datos (ultimo lote):", cliente.get("/deriva").json() if api.monitor else "sin referencia")
