"""El monitor de deriva de datos del servicio (adaptado de deriva.py de la Semana 14).

Guarda las features de las ultimas VENTANA series pronosticadas (un lote semanal completo) y compara
su distribucion con la de entrenamiento (servicio/referencia_deriva.json, que guarda
python -m monitoreo.deriva_proyecto) con el PSI. Alerta si la ventana esta llena y alguna feature
pasa SU umbral. Los umbrales salen de la simulacion de monitoreo/deriva_proyecto.py y viajan en la
misma referencia (ver docs/monitoreo.md).
"""

import numpy as np

MINIMO = 0.0001
VENTANA = 3000  #---------un lote semanal: las 3,000 series de la muestra


def proporciones_numericas(valores, cortes):
    """Proporcion de los valores en cada casilla; `cortes` son los limites interiores. Los nulos no cuentan."""
    presentes = np.asarray([v for v in valores if v is not None], dtype=float)
    presentes = presentes[~np.isnan(presentes)]
    if presentes.size == 0:
        return np.zeros(len(cortes) + 1)
    conteo, _ = np.histogram(presentes, bins=[-np.inf, *cortes, np.inf])
    return conteo / conteo.sum()


def proporciones_categoricas(valores, categorias):
    """Proporcion de cada categoria; un valor nuevo cuenta en el total, no en una casilla."""
    if len(valores) == 0:
        return np.zeros(len(categorias))
    valores = np.asarray(valores, dtype=object)
    return np.array([(valores == c).mean() for c in categorias])


def proporciones(valores, referencia_feature):
    if referencia_feature["tipo"] == "numerica":
        return proporciones_numericas(valores, referencia_feature["cortes"])
    return proporciones_categoricas(valores, referencia_feature["categorias"])


def psi(referencia, actual):
    """PSI = suma de (actual - referencia) * ln(actual / referencia), con MINIMO en las casillas vacias."""
    r = np.clip(np.asarray(referencia, dtype=float), MINIMO, None)
    a = np.clip(np.asarray(actual, dtype=float), MINIMO, None)
    return float(np.sum((a - r) * np.log(a / r)))


class MonitorDeDeriva:
    """`referencia` = {"features": {nombre: {"tipo", "cortes" o "categorias", "proporciones"}}, "umbrales": {...}}."""

    def __init__(self, referencia, ventana=VENTANA, umbrales=None):
        self.referencia = referencia["features"]
        self.umbrales = dict(referencia.get("umbrales", {}) if umbrales is None else umbrales)
        self.ventana = ventana
        self.valores = {nombre: [] for nombre in self.referencia}

    def registrar(self, filas):
        """Agrega las features de una o varias series pronosticadas (lista de dicts) y deja solo las ultimas `ventana`."""
        for fila in filas:
            for nombre in self.valores:
                self.valores[nombre].append(fila.get(nombre))
        for nombre in self.valores:
            self.valores[nombre] = self.valores[nombre][-self.ventana:]  #---------ventana movil: se van las mas viejas

    def estado(self):
        n = len(next(iter(self.valores.values()), []))
        if n == 0:
            return {"series_en_ventana": 0, "ventana": self.ventana, "psi": {}, "umbrales": self.umbrales,
                    "alerta": False, "features_en_alerta": []}
        valores_psi = {nombre: round(psi(ref["proporciones"], proporciones(self.valores[nombre], ref)), 4)
                       for nombre, ref in self.referencia.items()}
        ventana_llena = n >= self.ventana  #---------con pocas series el PSI salta solo por azar
        en_alerta = [f for f, v in valores_psi.items() if f in self.umbrales and v > self.umbrales[f]]
        return {
            "series_en_ventana": n,
            "ventana": self.ventana,
            "psi": valores_psi,
            "umbrales": self.umbrales,
            "alerta": bool(ventana_llena and en_alerta),
            "features_en_alerta": en_alerta if ventana_llena else [],
        }
