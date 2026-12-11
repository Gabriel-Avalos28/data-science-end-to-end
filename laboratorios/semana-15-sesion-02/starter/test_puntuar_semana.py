"""Pruebas de puntuar_semana.py. Se corren desde esta carpeta con:

    pytest -v

No leen hotel.duckdb ni el registro de MLflow: cada prueba arma sus propias
reservas y un modelo pequeno, y corren igual en cualquier maquina.
"""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from hotel import X, preparacion
from puntuar_semana import puntuar


def reservas_de_prueba():
    """Tres reservas escritas a mano: una normal, una sin agente ni pais
    conocido y una de grupo, que llega el mismo dia."""
    return pd.DataFrame({
        "id_reserva": [501, 502, 503],
        "arrival_date": ["2017-08-07", "2017-08-07", "2017-08-09"],
        "lead_time": [30, 0, 210],
        "noches": [3, 1, 4],
        "mes": [8, 8, 8],
        "adults": [2, 1, 2],
        "children": [0, 0, 1],
        "babies": [0, 0, 0],
        "adr": [120.0, 89.5, 75.0],
        "previous_cancellations": [0, 0, 1],
        "previous_bookings_not_canceled": [0, 2, 0],
        "is_repeated_guest": [0, 1, 0],
        "days_in_waiting_list": [0, 0, 40],
        "required_car_parking_spaces": [0, 1, 0],
        "total_of_special_requests": [1, 0, 0],
        "hotel": ["City Hotel", "Resort Hotel", "City Hotel"],
        "meal": ["BB", "HB", "BB"],
        "country": ["ESP", "desconocido", "PRT"],
        "market_segment": ["Online TA", "Direct", "Groups"],
        "distribution_channel": ["TA/TO", "Direct", "TA/TO"],
        "reserved_room_type": ["A", "D", "A"],
        "deposit_type": ["No Deposit", "No Deposit", "Non Refund"],
        "customer_type": ["Transient", "Transient", "Transient-Party"],
        "agent": ["9", "sin agente", "1"],
    })


def modelo_de_prueba():
    """La preparacion real con un modelo que da a todas las reservas la
    probabilidad de cancelar del entrenamiento: 1 de 3. Estas pruebas revisan
    la forma de la salida, no la calidad del modelo."""
    reservas = reservas_de_prueba()
    modelo = Pipeline([("preparar", preparacion()), ("modelo", DummyClassifier(strategy="prior"))])
    modelo.fit(X(reservas), [0, 0, 1])
    return modelo


def test_columnas_de_salida():
    salida = puntuar(modelo_de_prueba(), reservas_de_prueba(), 0.5, "3")
    assert list(salida.columns) == ["id_reserva", "arrival_date", "probabilidad", "sobrevender", "version_modelo"]


def test_una_fila_por_reserva_en_orden():
    salida = puntuar(modelo_de_prueba(), reservas_de_prueba(), 0.5, "3")
    assert list(salida["id_reserva"]) == [501, 502, 503]
    assert (salida["version_modelo"] == "3").all()


def test_sobrevender_sigue_al_umbral():
    # TODO 10: el modelo de prueba da 0.333 a todas. Comprueba que con
    # umbral 0.3 se sobrevenden las tres reservas, y con umbral 0.4 ninguna.
    bajo = puntuar(modelo_de_prueba(), reservas_de_prueba(), 0.3, "3")
    alto = puntuar(modelo_de_prueba(), reservas_de_prueba(), 0.4, "3")
    assert (bajo["probabilidad"] == 0.333).all()
    assert list(bajo["sobrevender"]) == [True, True, True]
    assert list(alto["sobrevender"]) == [False, False, False]
