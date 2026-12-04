"""Servicio de pronostico semanal de demanda (Walmart M5): cuantas unidades de cada producto se van
a vender en cada tienda en la semana que empieza en un lunes, y cuantas tener (punto de reorden)
para cubrirla con 95% de probabilidad.

Es un servicio por lotes: cada lunes, reabastecimiento manda las series que tiene que pedir y la
fecha de origen, y recibe el pronostico de todas. Corre desde psets/proyecto/, despues de
python -m servicio.exportar_modelo:

    uvicorn servicio.api:app --port 8000

Quien llama manda solo (item_id, store_id) y la fecha. Las 26 features las calcula el servicio con la
historia diaria de cada serie (data/processed/obt_muestra.parquet, la misma tabla de la OBT con que
se entreno) y con construir_tabla_semanal de modelado/features_proyecto.py, a traves de
modelado/pipeline_proyecto.py: el mismo codigo del entrenamiento.
"""

import json
import os
import time
import uuid
from datetime import date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from modelado import config_proyecto as config
from modelado.pipeline_proyecto import (COLUMNAS_DIARIAS, FEATURES, d_num_de_fecha, es_origen_valido,
                                        fecha_de_d_num, features_de_lote, punto_de_reorden)
from servicio.deriva import MonitorDeDeriva

CARPETA = Path(__file__).resolve().parent
RUTA_MODELO = Path(os.environ.get("RUTA_MODELO", CARPETA / "modelo.joblib"))
RUTA_VERSION = Path(os.environ.get("RUTA_VERSION", CARPETA / "modelo_version.txt"))
RUTA_CUANTILES = Path(os.environ.get("RUTA_CUANTILES", CARPETA / "cuantiles.json"))
RUTA_REFERENCIA_DERIVA = Path(os.environ.get("RUTA_REFERENCIA_DERIVA", CARPETA / "referencia_deriva.json"))
#---------la historia diaria llega con un volumen (docker run -v), no dentro de la imagen
RUTA_HISTORIA = Path(os.environ.get("RUTA_HISTORIA", config.RUTA_MUESTRA))
#---------cada serie pronosticada queda en monitoreo/predicciones.jsonl (no se sube a git)
RUTA_REGISTRO = Path(os.environ.get("RUTA_REGISTRO", CARPETA.parent / "monitoreo" / "predicciones.jsonl"))
MAXIMO_SERIES = 3000                    # un lote: las 3,000 series de la muestra
# Lo que se guarda de cada serie para el monitoreo: escala y peso para el WRMSSE, precio para el costo,
# y las features que vigila el monitor de deriva.
COLUMNAS_REGISTRO = ["dept_id", "_escala", "_peso", "precio", "ventas_28d", "precio_rel_91d", "n_dias_snap"]


def cargar_historia(ruta):
    """La historia diaria y la posicion de las filas de cada serie, para recortar un lote sin buscar."""
    if not Path(ruta).exists():
        return None, {}
    historia = pd.read_parquet(ruta, columns=COLUMNAS_DIARIAS)
    historia = historia.sort_values(["item_id", "store_id", "d_num"]).reset_index(drop=True)
    posiciones = historia.groupby(["item_id", "store_id"], observed=True, sort=False).indices
    return historia, {(str(i), str(s)): p for (i, s), p in posiciones.items()}


# Todo se carga una sola vez, al arrancar, no en cada peticion.
modelo = joblib.load(RUTA_MODELO) if RUTA_MODELO.exists() else None
version_modelo = RUTA_VERSION.read_text().strip() if RUTA_VERSION.exists() else None
cuantiles = json.loads(RUTA_CUANTILES.read_text()) if RUTA_CUANTILES.exists() else {}
historia, posiciones = cargar_historia(RUTA_HISTORIA)
monitor = None
if RUTA_REFERENCIA_DERIVA.exists():
    monitor = MonitorDeDeriva(json.loads(RUTA_REFERENCIA_DERIVA.read_text()))


class Metricas:
    """Las metricas del sistema, en memoria: latencia y codigo de cada peticion a /predecir, y series pronosticadas."""

    def __init__(self):
        self.latencias_ms = []
        self.codigos = []
        self.series = 0
        self.sin_pronostico = 0

    def registrar(self, latencia_ms, codigo):
        self.latencias_ms.append(latencia_ms)
        self.codigos.append(codigo)

    def resumen(self):
        p50 = p95 = None  #---------sin peticiones no hay latencias que resumir
        if self.latencias_ms:
            p50 = round(float(np.percentile(self.latencias_ms, 50)), 2)
            p95 = round(float(np.percentile(self.latencias_ms, 95)), 2)
        return {
            "peticiones": len(self.codigos),
            "errores_validacion": sum(c == 422 for c in self.codigos),  #---------la entrada no cumplio el esquema
            "errores_servidor": sum(c >= 500 for c in self.codigos),     #---------el servicio fallo (o no tenia modelo, 503)
            "latencia_p50_ms": p50,
            "latencia_p95_ms": p95,
            "series_pronosticadas": self.series,
            "series_sin_pronostico": self.sin_pronostico,               #---------sin historia suficiente: van con la regla
        }


metricas = Metricas()
app = FastAPI(title="Demanda semanal por producto y tienda (Walmart M5)")


@app.middleware("http")
async def medir(request: Request, call_next):
    """Mide la latencia y el codigo de cada peticion a /predecir."""
    if request.url.path != "/predecir":
        return await call_next(request)
    inicio = time.perf_counter()
    try:
        respuesta = await call_next(request)
    except Exception:
        metricas.registrar((time.perf_counter() - inicio) * 1000, 500)  #---------la ruta fallo: cuenta como 500
        raise
    metricas.registrar((time.perf_counter() - inicio) * 1000, respuesta.status_code)
    return respuesta


class Serie(BaseModel):
    item_id: str = Field(pattern=r"^(FOODS|HOBBIES|HOUSEHOLD)_\d+_\d+$", examples=["FOODS_3_090"])
    store_id: str = Field(pattern=r"^(CA|TX|WI)_\d+$", examples=["CA_3"])


class Lote(BaseModel):
    """Un lote semanal: el lunes en que empieza la semana a pronosticar y las series a pedir."""
    fecha_origen: date = Field(description="Lunes en que empieza la semana (de 2014-04-28 a 2016-05-16)",
                               examples=["2016-04-25"])
    series: list[Serie] = Field(min_length=1, max_length=MAXIMO_SERIES)

    @field_validator("fecha_origen")
    @classmethod
    def origen_de_la_rejilla(cls, valor):
        if not es_origen_valido(d_num_de_fecha(valor)):
            raise ValueError(f"{valor} no es un origen de la rejilla: un lunes entre "
                             f"{fecha_de_d_num(config.D_ENTRENA_INI).date()} y "
                             f"{fecha_de_d_num(config.D_FIN - config.HORIZONTE + 1).date()}")
        return valor

    @field_validator("series")
    @classmethod
    def sin_repetidas(cls, valor):
        llaves = [(s.item_id, s.store_id) for s in valor]
        if len(set(llaves)) != len(llaves):
            raise ValueError("Hay series repetidas en el lote")
        return valor


def guardar_registro(filas):
    """Agrega una linea JSON por serie pronosticada al registro."""
    RUTA_REGISTRO.parent.mkdir(parents=True, exist_ok=True)  #---------en el contenedor monitoreo/ puede no existir
    with open(RUTA_REGISTRO, "a") as archivo:
        for fila in filas:
            archivo.write(json.dumps(fila) + "\n")


def _nulo(valor):
    return None if valor is None or (isinstance(valor, float) and np.isnan(valor)) else valor


@app.get("/salud")
def salud():
    return {
        "estado": "ok",
        "modelo_cargado": modelo is not None,
        "version_modelo": version_modelo,  #---------la version de m5-forecast-modelo que esta sirviendo
        "series_con_historia": len(posiciones),
        "cuantiles_cargados": bool(cuantiles),
        "monitor_de_deriva": monitor is not None,
    }


@app.get("/metricas")
def ver_metricas():
    return metricas.resumen()  #---------metricas de SISTEMA; las del MODELO las calcula monitoreo/desempeno.py


@app.get("/deriva")
def ver_deriva():
    #---------deriva de DATOS: el PSI de la ventana actual (el ultimo lote) contra entrenamiento, y si hay alerta
    if monitor is None:
        raise HTTPException(status_code=503, detail="No hay referencia de deriva: corre python -m monitoreo.deriva_proyecto")
    return monitor.estado()


@app.post("/predecir")
def predecir(lote: Lote):
    if modelo is None or historia is None or not cuantiles:
        raise HTTPException(status_code=503, detail="Falta el modelo, sus cuantiles o la historia: "
                                                    "corre python -m servicio.exportar_modelo y monta data/processed/")
    llaves = [(s.item_id, s.store_id) for s in lote.series]
    desconocidas = [f"{i}|{s}" for i, s in llaves if (i, s) not in posiciones]
    if desconocidas:
        #---------422 y no 404: el lote es invalido completo, y quien llama sabe cuales corregir
        raise HTTPException(status_code=422, detail={"mensaje": "Series sin historia en el servicio",
                                                     "series": desconocidas[:20], "total": len(desconocidas)})

    origen = d_num_de_fecha(lote.fecha_origen)
    diario = historia.iloc[np.concatenate([posiciones[k] for k in llaves])]
    tabla = features_de_lote(diario, origen)  #---------las 26 features, con el codigo del entrenamiento
    unidades = modelo.predict(tabla[FEATURES]) if len(tabla) else np.array([])
    q = tabla["dept_id"].map(cuantiles).to_numpy(float)
    rop = punto_de_reorden(unidades, tabla["_escala"], q)

    id_lote = uuid.uuid4().hex
    momento = datetime.now().isoformat()
    pronosticos, registro, para_monitor = [], [], []
    for fila, u, r in zip(tabla.to_dict("records"), unidades, rop):
        pronosticos.append({"item_id": fila["item_id"], "store_id": fila["store_id"],
                            "unidades_semana": round(float(u), 3), "punto_de_reorden": round(float(r), 3)})
        #---------(fecha_origen, item_id, store_id) es la llave para unir despues con las ventas reales de la semana
        registro.append({"id_lote": id_lote, "momento": momento, "version_modelo": version_modelo,
                         "fecha_origen": lote.fecha_origen.isoformat(), "origen": origen,
                         "item_id": fila["item_id"], "store_id": fila["store_id"],
                         "unidades_semana": float(u), "punto_de_reorden": float(r),
                         **{c: _nulo(fila[c]) for c in COLUMNAS_REGISTRO}})
        para_monitor.append(fila)
    con_pronostico = {(p["item_id"], p["store_id"]) for p in pronosticos}
    #---------sin 8 semanas de historia el modelo no sabe nada de la serie: se piden con la regla (ventas_28d / 4)
    sin_pronostico = [{"item_id": i, "store_id": s, "motivo": "menos de 8 semanas de historia: usar la regla"}
                      for i, s in llaves if (i, s) not in con_pronostico]

    guardar_registro(registro)
    if monitor is not None:
        monitor.registrar(para_monitor)
    metricas.series += len(pronosticos)
    metricas.sin_pronostico += len(sin_pronostico)

    return {
        "id_lote": id_lote,
        "fecha_origen": lote.fecha_origen.isoformat(),
        "version_modelo": version_modelo,  #---------cada lote dice que version lo calculo
        "nivel_servicio": config.NIVEL_SERVICIO,
        "pronosticos": pronosticos,
        "sin_pronostico": sin_pronostico,
        "alerta_deriva": None if monitor is None else monitor.estado()["alerta"],
    }
