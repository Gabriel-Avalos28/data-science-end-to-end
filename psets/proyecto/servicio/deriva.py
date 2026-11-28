"""El monitor de deriva de datos del servicio de demanda (adaptado de deriva.py de la Semana 14).

Guarda las ultimas VENTANA predicciones y compara la distribucion de precio_relativo y de CAT_ID
con la de entrenamiento (servicio/referencia_deriva.json, que guarda
python -m monitoreo.deriva_proyecto), con el PSI. Alerta si la ventana esta llena y alguno de
los dos PSI pasa SU umbral (cada feature tiene el suyo, ver UMBRALES).
"""

import numpy as np

MINIMO = 0.0001
VENTANA = 1000   #---------las ultimas 1,000 predicciones (unos 3 dias de la muestra del 1%)
#---------un umbral por feature, elegido con la simulacion de monitoreo/deriva_proyecto.py (ver docs/monitoreo.md):
#---------el PSI del precio se mueve mucho mas por azar (maximo 0.1185 en 200 ventanas normales) que el de la categoria (0.0099)
UMBRALES = {"precio_relativo": 0.15, "CAT_ID": 0.05}


def proporciones_numericas(valores, cortes):
    """Proporcion de los valores en cada casilla; `cortes` son los limites interiores."""
    presentes = [valor for valor in valores if valor is not None and not np.isnan(valor)]  #---------los vacios no cuentan
    if not presentes:
        return np.zeros(len(cortes) + 1)
    conteo, _ = np.histogram(presentes, bins=[-np.inf] + list(cortes) + [np.inf])
    return conteo / conteo.sum()


def proporciones_categoricas(valores, categorias):
    """Proporcion de cada categoria; un valor nuevo cuenta en el total, no en una casilla."""
    if not valores:
        return np.zeros(len(categorias))
    return np.array([sum(valor == categoria for valor in valores) / len(valores) for categoria in categorias])


def psi(referencia, actual):
    """PSI = suma de (actual - referencia) * ln(actual / referencia), con MINIMO en las casillas vacias."""
    r = np.clip(np.asarray(referencia, dtype=float), MINIMO, None)
    a = np.clip(np.asarray(actual, dtype=float), MINIMO, None)
    return float(np.sum((a - r) * np.log(a / r)))


class MonitorDeDeriva:
    def __init__(self, referencia, ventana=VENTANA, umbrales=None):
        self.referencia = referencia
        self.ventana = ventana
        self.umbrales = dict(UMBRALES if umbrales is None else umbrales)
        self.precios_relativos = []
        self.categorias = []

    def registrar(self, precio_relativo, categoria):
        """Agrega una prediccion y deja solo las ultimas `ventana`."""
        self.precios_relativos.append(precio_relativo)  #---------puede ser None (producto sin referencias): se guarda igual
        self.categorias.append(categoria)
        self.precios_relativos = self.precios_relativos[-self.ventana:]  #---------ventana movil: se van los mas viejos
        self.categorias = self.categorias[-self.ventana:]

    def estado(self):
        if not self.categorias:
            return {"predicciones_en_ventana": 0, "psi": {}, "umbrales": self.umbrales, "alerta": False}
        precio, categoria = self.referencia["precio_relativo"], self.referencia["CAT_ID"]
        valores_psi = {
            "precio_relativo": round(psi(precio["proporciones"], proporciones_numericas(self.precios_relativos, precio["cortes"])), 4),
            "CAT_ID": round(psi(categoria["proporciones"], proporciones_categoricas(self.categorias, categoria["categorias"])), 4),
        }
        ventana_llena = len(self.categorias) >= self.ventana  #---------con pocas predicciones el PSI salta solo por azar
        return {
            "predicciones_en_ventana": len(self.categorias),
            "psi": valores_psi,
            "umbrales": self.umbrales,
            "alerta": ventana_llena and any(valores_psi[feature] > self.umbrales[feature] for feature in valores_psi),  #---------cada PSI contra su umbral
        }
