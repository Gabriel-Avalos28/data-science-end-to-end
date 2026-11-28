"""El monitor de deriva de datos del servicio.

Guarda los ultimos `ventana` viajes que recibio el servicio y compara la
distribucion de distancia_km y de zona_origen con la de entrenamiento
(referencia_deriva.json), con el PSI del notebook del Ejercicio 1.

Despues de resolver, corre python comprobar.py hasta que los cinco pasos
digan OK, y despues python simular_semanas.py.
"""

import numpy as np

MINIMO = 0.0001


def proporciones_numericas(valores, cortes):
    """Proporcion de los valores en cada casilla. `cortes` son los limites
    interiores: con 9 cortes hay 10 casillas, la primera hasta el primer
    corte y la ultima desde el ultimo, abiertas. Los None no cuentan."""
    # TODO 1: quita los None, cuenta con np.histogram usando como bins
    # [-np.inf] + cortes + [np.inf], y divide por el total. Si no queda
    # ningun valor, devuelve un arreglo de ceros del largo correcto.
    presentes = [valor for valor in valores if valor is not None]  #---------los viajes sin distancia no cuentan
    if not presentes:
        return np.zeros(len(cortes) + 1)  #---------sin valores no hay proporciones: todo en cero
    conteo, _ = np.histogram(presentes, bins=[-np.inf] + list(cortes) + [np.inf])  #---------casillas abiertas en los extremos
    return conteo / conteo.sum()  #---------de conteos a proporciones


def proporciones_categoricas(valores, categorias):
    """Proporcion de los valores en cada categoria, en el orden de
    `categorias`. Un valor que no esta en `categorias` no cuenta en ninguna
    casilla, pero si en el total."""
    # TODO 2: cuenta cuantos valores hay de cada categoria y divide por la
    # cantidad total de valores.
    if not valores:
        return np.zeros(len(categorias))
    total = len(valores)  #---------una zona nueva cuenta en el total aunque no tenga casilla
    return np.array([sum(valor == categoria for valor in valores) / total for categoria in categorias])


def psi(referencia, actual):
    """El PSI entre dos listas de proporciones, con MINIMO en las casillas
    vacias, como en el notebook."""
    # TODO 3: la misma funcion del notebook.
    r = np.clip(np.asarray(referencia, dtype=float), MINIMO, None)  #---------casillas vacias al minimo, para no calcular ln(0)
    a = np.clip(np.asarray(actual, dtype=float), MINIMO, None)
    return float(np.sum((a - r) * np.log(a / r)))


class MonitorDeDeriva:
    def __init__(self, referencia, ventana=300, umbral=0.15):
        self.referencia = referencia
        self.ventana = ventana
        self.umbral = umbral
        self.distancias = []
        self.zonas = []

    def registrar(self, viaje):
        """Agrega un viaje (un diccionario con distancia_km y zona_origen) y
        deja solo los ultimos `ventana`."""
        # Agrega la distancia (aunque sea None) y la zona del viaje, y si
        # alguna lista pasa de `ventana` elementos, quita los mas viejos.
        self.distancias.append(viaje.get("distancia_km"))  #---------puede ser None: se guarda igual, para que las dos listas avancen juntas
        self.zonas.append(viaje.get("zona_origen"))
        self.distancias = self.distancias[-self.ventana:]  #---------solo los ultimos `ventana` viajes (una ventana movil)
        self.zonas = self.zonas[-self.ventana:]

    def estado(self):
        """Un diccionario con "viajes_en_ventana", "psi" (un diccionario con
        el PSI de distancia_km y de zona_origen, redondeado a 4 decimales) y
        "alerta": True solo si la ventana esta llena y alguno de los dos PSI
        es mayor que el umbral. Con la ventana vacia, "psi" es un diccionario
        vacio."""
        # Calcula los dos PSI contra self.referencia (sus "proporciones",
        # con los "cortes" o las "categorias" de cada feature) y arma el
        # diccionario.
        if not self.zonas:
            return {"viajes_en_ventana": 0, "psi": {}, "alerta": False}  #---------sin viajes no hay nada que comparar
        distancia = self.referencia["distancia_km"]
        zona = self.referencia["zona_origen"]
        valores_psi = {
            "distancia_km": round(psi(distancia["proporciones"], proporciones_numericas(self.distancias, distancia["cortes"])), 4),
            "zona_origen": round(psi(zona["proporciones"], proporciones_categoricas(self.zonas, zona["categorias"])), 4),
        }
        ventana_llena = len(self.zonas) >= self.ventana  #---------con pocos viajes el PSI salta mucho: solo alerto con la ventana llena
        alerta = ventana_llena and any(valor > self.umbral for valor in valores_psi.values())
        return {"viajes_en_ventana": len(self.zonas), "psi": valores_psi, "alerta": alerta}
