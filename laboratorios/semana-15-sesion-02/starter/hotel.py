"""Lo que comparten todas las etapas: donde esta el warehouse, que columnas
usa el modelo, la preparacion y lo que cuesta cada error.

    from hotel import OBJETIVO, X, costo, leer, preparacion

Las etapas lo importan en vez de copiarlo: si cambia algo aqui, cambia para
todas.
"""

import duckdb
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RUTA_DB = "hotel.duckdb"
OBJETIVO = "is_canceled"

NUMERICAS = [
    "lead_time", "noches", "mes", "adults", "children", "babies", "adr",
    "previous_cancellations", "previous_bookings_not_canceled", "is_repeated_guest",
    "days_in_waiting_list", "required_car_parking_spaces", "total_of_special_requests",
]
# Sin reservation_status (TODO 5): vale Canceled, No-Show o Check-Out, y se
# conoce recien cuando la reserva ya se cancelo, el huesped no llego o ya se
# fue. Es el objetivo escrito de otra forma: con ella el modelo "acierta" todo.
CATEGORICAS = [
    "hotel", "meal", "country", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type", "agent",
]

# La accion: el hotel sobrevende la habitacion de cada reserva que el modelo
# marca como probable cancelacion.
COSTO_REUBICACION = 200        # la marco, el huesped llego y hay que alojarlo en otro hotel
COSTO_HABITACION_VACIA = 100   # cancelo, no la marco, y la habitacion queda sin vender
UMBRALES = [round(u, 2) for u in np.arange(0.05, 0.96, 0.05)]


def leer(periodo):
    """Las reservas de un periodo ("entrenamiento", "validacion" o
    "produccion") de la vista reservas_modelo, ordenadas por llegada."""
    con = duckdb.connect(RUTA_DB)
    reservas = con.execute(
        f"SELECT * FROM reservas_modelo WHERE periodo = '{periodo}' ORDER BY arrival_date, id_reserva"
    ).df()
    con.close()
    return reservas


def X(reservas):
    """Las columnas que recibe el modelo, en el orden de la preparacion."""
    return reservas[NUMERICAS + CATEGORICAS]


def preparacion():
    return ColumnTransformer([
        ("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), NUMERICAS),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("codificar", OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False)),
        ]), CATEGORICAS),
    ])


def costo(y, probabilidad, umbral):
    """Euros que cuestan los errores si se sobrevende toda reserva con
    probabilidad >= umbral."""
    y = np.asarray(y)
    marcadas = np.asarray(probabilidad) >= umbral
    reubicaciones = ((y == 0) & marcadas).sum()
    vacias = ((y == 1) & ~marcadas).sum()
    return int(reubicaciones * COSTO_REUBICACION + vacias * COSTO_HABITACION_VACIA)
