"""Pruebas del servicio. Se corren desde la raiz del fork con:

    pytest psets/proyecto -v

TestClient manda peticiones a la API sin levantar un servidor. En GitHub Actions no hay modelo
exportado ni muestra: las pruebas usan la historia sintetica de modelado/test_pipeline_proyecto.py
(guardada en parquet y cargada con el mismo cargador del servicio) y un modelo de prueba con la
preparacion real. Revisan el contrato de la API, no la calidad del modelo.
"""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from modelado.features_proyecto import FEATURES
from modelado.pipeline_proyecto import construir_preprocesador, features_de_lote
from modelado.test_pipeline_proyecto import diario_sintetico
from servicio import api
from servicio.deriva import MonitorDeDeriva, proporciones_categoricas, proporciones_numericas, psi

LOTE = {"fecha_origen": "2016-04-25",
        "series": [{"item_id": "FOODS_3_001", "store_id": "CA_1"}, {"item_id": "HOBBIES_1_002", "store_id": "TX_2"}]}
CUANTILES = {"FOODS_3": 1.0, "HOBBIES_1": 2.0}


def modelo_de_prueba(diario):
    """La preparacion real con un modelo que siempre estima 3 unidades."""
    tabla = features_de_lote(diario, 1914)
    modelo = Pipeline([("prep", construir_preprocesador(log_features=False)),
                       ("modelo", DummyRegressor(strategy="constant", constant=3.0))])
    return modelo.fit(tabla[FEATURES], [3.0] * len(tabla))


class ModeloEspia:
    """Estima siempre 4 unidades y guarda lo que recibio, para revisar las features que calculo el servicio."""

    def __init__(self):
        self.recibido = None

    def predict(self, X):
        self.recibido = X.copy()
        return np.full(len(X), 4.0)


class ModeloQueFalla:
    def predict(self, X):
        raise RuntimeError("el modelo fallo")


def referencia_de_prueba(umbral=0.2):
    return {"features": {"precio_rel_91d": {"tipo": "numerica", "cortes": [1.0], "proporciones": [0.5, 0.5]},
                         "dept_id": {"tipo": "categorica", "categorias": ["FOODS_3", "HOBBIES_1"], "proporciones": [0.5, 0.5]}},
            "umbrales": {"precio_rel_91d": umbral, "dept_id": umbral}}


@pytest.fixture
def diario():
    return diario_sintetico(lanzamiento=(1, 300))


@pytest.fixture
def cliente(monkeypatch, tmp_path, diario):
    diario.to_parquet(tmp_path / "historia.parquet", index=False)
    historia, posiciones = api.cargar_historia(tmp_path / "historia.parquet")  #---------el cargador real del servicio
    monkeypatch.setattr(api, "historia", historia)
    monkeypatch.setattr(api, "posiciones", posiciones)
    monkeypatch.setattr(api, "modelo", modelo_de_prueba(diario))
    monkeypatch.setattr(api, "version_modelo", "7")  #---------una version inventada: en GitHub Actions no hay registro
    monkeypatch.setattr(api, "cuantiles", CUANTILES)
    monkeypatch.setattr(api, "monitor", MonitorDeDeriva(referencia_de_prueba(), ventana=2))
    monkeypatch.setattr(api, "metricas", api.Metricas())  #---------metricas limpias en cada prueba
    monkeypatch.setattr(api, "RUTA_REGISTRO", tmp_path / "predicciones.jsonl")
    return TestClient(api.app)


# ---------- El contrato ----------
def test_salud_dice_que_version_sirve(cliente):
    cuerpo = cliente.get("/salud").json()
    assert cuerpo["estado"] == "ok" and cuerpo["modelo_cargado"] and cuerpo["version_modelo"] == "7"
    assert cuerpo["series_con_historia"] == 2


def test_un_lote_devuelve_pronostico_y_punto_de_reorden_de_cada_serie(cliente, diario):
    respuesta = cliente.post("/predecir", json=LOTE)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["version_modelo"] == "7" and cuerpo["nivel_servicio"] == 0.95
    assert len(cuerpo["pronosticos"]) == 2 and cuerpo["sin_pronostico"] == []
    escala = features_de_lote(diario, 1914).set_index("item_id")["_escala"]
    for p in cuerpo["pronosticos"]:
        assert p["unidades_semana"] == 3.0
        q = CUANTILES[p["item_id"].rsplit("_", 1)[0]]
        assert p["punto_de_reorden"] == pytest.approx(3.0 + q * np.sqrt(escala[p["item_id"]]), abs=1e-3)


def test_el_servicio_calcula_las_features_con_el_codigo_del_entrenamiento(cliente, monkeypatch, diario):
    espia = ModeloEspia()
    monkeypatch.setattr(api, "modelo", espia)
    assert cliente.post("/predecir", json={**LOTE, "fecha_origen": "2016-05-02"}).status_code == 200
    esperadas = features_de_lote(diario, 1921)[FEATURES]
    assert list(espia.recibido.columns) == FEATURES
    np.testing.assert_allclose(espia.recibido.select_dtypes("number").to_numpy(float),
                               esperadas.select_dtypes("number").to_numpy(float), equal_nan=True)


def test_una_serie_sin_historia_suficiente_va_con_la_regla(cliente, monkeypatch, tmp_path):
    corto = diario_sintetico(lanzamiento=(1, 1900))  #---------la segunda serie lleva 2 semanas en el origen 1914
    corto.to_parquet(tmp_path / "corto.parquet", index=False)
    historia, posiciones = api.cargar_historia(tmp_path / "corto.parquet")
    monkeypatch.setattr(api, "historia", historia)
    monkeypatch.setattr(api, "posiciones", posiciones)
    cuerpo = cliente.post("/predecir", json=LOTE).json()
    assert [p["item_id"] for p in cuerpo["pronosticos"]] == ["FOODS_3_001"]
    assert cuerpo["sin_pronostico"][0]["item_id"] == "HOBBIES_1_002"
    assert "regla" in cuerpo["sin_pronostico"][0]["motivo"]


# ---------- Validacion: 422 ----------
@pytest.mark.parametrize("cambio", [
    {"fecha_origen": "2016-04-26"},                                    # martes: no es origen de la rejilla
    {"fecha_origen": "2016-05-23"},                                    # su semana no esta en los datos
    {"fecha_origen": "no-es-fecha"},
    {"series": []},                                                    # lote vacio
    {"series": [{"item_id": "PAN_1", "store_id": "CA_1"}]},            # item_id fuera del patron
    {"series": [{"item_id": "FOODS_3_001", "store_id": "NY_1"}]},      # estado que no existe
    {"series": [{"item_id": "FOODS_3_001", "store_id": "CA_1"}] * 2},  # serie repetida
    {"series": [{"item_id": "FOODS_3_999", "store_id": "CA_1"}]},      # serie sin historia en el servicio
])
def test_una_entrada_invalida_da_422(cliente, cambio):
    assert cliente.post("/predecir", json={**LOTE, **cambio}).status_code == 422


def test_sin_modelo_da_503(cliente, monkeypatch):
    monkeypatch.setattr(api, "modelo", None)
    assert cliente.post("/predecir", json=LOTE).status_code == 503


# ---------- Registro y metricas ----------
def test_cada_serie_pronosticada_queda_en_el_registro(cliente):
    cuerpo = cliente.post("/predecir", json=LOTE).json()
    lineas = [json.loads(l) for l in api.RUTA_REGISTRO.read_text().splitlines()]
    assert len(lineas) == 2
    assert {l["id_lote"] for l in lineas} == {cuerpo["id_lote"]}
    assert lineas[0]["fecha_origen"] == "2016-04-25" and lineas[0]["origen"] == 1914
    assert lineas[0]["version_modelo"] == "7" and lineas[0]["unidades_semana"] == 3.0
    for columna in ["_escala", "_peso", "precio", "dept_id", "precio_rel_91d"]:  #---------lo que necesita el monitoreo
        assert columna in lineas[0]


def test_metricas_de_sistema_cuentan_errores_y_latencia(cliente, monkeypatch):
    cliente.post("/predecir", json=LOTE)
    cliente.post("/predecir", json={**LOTE, "fecha_origen": "2016-04-26"})
    monkeypatch.setattr(api, "modelo", ModeloQueFalla())
    with pytest.raises(RuntimeError):
        cliente.post("/predecir", json=LOTE)
    resumen = cliente.get("/metricas").json()
    assert resumen["peticiones"] == 3
    assert resumen["errores_validacion"] == 1 and resumen["errores_servidor"] == 1
    assert resumen["series_pronosticadas"] == 2
    assert resumen["latencia_p95_ms"] >= resumen["latencia_p50_ms"] > 0


# ---------- Deriva ----------
def test_deriva_sin_referencia_da_503(cliente, monkeypatch):
    monkeypatch.setattr(api, "monitor", None)
    assert cliente.get("/deriva").status_code == 503


def test_deriva_alerta_cuando_el_lote_no_se_parece_al_entrenamiento(cliente, monkeypatch):
    #---------en la referencia todo el precio relativo esta sobre 1.1; en el lote, el precio no cambia (relativo 1.0)
    referencia = referencia_de_prueba(umbral=0.2)
    referencia["features"]["precio_rel_91d"] = {"tipo": "numerica", "cortes": [1.1], "proporciones": [0.0, 1.0]}
    monkeypatch.setattr(api, "monitor", MonitorDeDeriva(referencia, ventana=2))
    cuerpo = cliente.post("/predecir", json=LOTE).json()
    assert cuerpo["alerta_deriva"] is True
    estado = cliente.get("/deriva").json()
    assert estado["series_en_ventana"] == 2 and estado["features_en_alerta"] == ["precio_rel_91d"]
    assert estado["psi"]["dept_id"] == 0.0  #---------mitad y mitad, como la referencia


def test_psi_y_proporciones_a_mano():
    assert list(proporciones_numericas([0.5, 1.5, None, np.nan], [1.0])) == [0.5, 0.5]
    assert list(proporciones_categoricas(["A", "A", "B", "C"], ["A", "B"])) == [0.5, 0.25]
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert psi([0.5, 0.5], [0.9, 0.1]) == pytest.approx(0.4 * np.log(0.9 / 0.5) - 0.4 * np.log(0.1 / 0.5))
