"""Etapa 1: el warehouse del hotel en DuckDB.

    python cargar.py

Crea hotel.duckdb con la tabla reservas (el Parquet tal cual llega) y la
vista reservas_modelo: las columnas que leen las demas etapas y el periodo de
cada reserva. Una vista no copia datos: cada consulta la recalcula desde
reservas.
"""

import duckdb

RUTA_DATOS = "reservas_hotel.parquet"
RUTA_DB = "hotel.duckdb"
INICIO_VALIDACION = "2017-01-01"
INICIO_PRODUCCION = "2017-05-01"

con = duckdb.connect(RUTA_DB)
con.execute(f"CREATE OR REPLACE TABLE reservas AS SELECT * FROM read_parquet('{RUTA_DATOS}')")

# TODO 1: el periodo de cada reserva, segun su fecha de llegada: entrenamiento
# antes de INICIO_VALIDACION, validacion hasta antes de INICIO_PRODUCCION, y
# produccion desde ahi.
PERIODO = f"""
    CASE
        WHEN arrival_date < DATE '{INICIO_VALIDACION}' THEN 'entrenamiento'
        WHEN arrival_date < DATE '{INICIO_PRODUCCION}' THEN 'validacion'
        ELSE 'produccion'
    END
"""

con.execute(f"""
CREATE OR REPLACE VIEW reservas_modelo AS
SELECT
    id_reserva, arrival_date, is_canceled, reservation_status, reservation_status_date,
    hotel, lead_time, stays_in_weekend_nights + stays_in_week_nights AS noches,
    month(arrival_date) AS mes, adults, children, babies, adr, meal,
    coalesce(country, 'desconocido') AS country, market_segment, distribution_channel,
    previous_cancellations, previous_bookings_not_canceled, is_repeated_guest,
    reserved_room_type, assigned_room_type, booking_changes, deposit_type,
    coalesce(agent, 'sin agente') AS agent, days_in_waiting_list, customer_type,
    required_car_parking_spaces, total_of_special_requests,
    {PERIODO} AS periodo
FROM reservas
""")

# TODO 2: por periodo, la cantidad de reservas, la tasa de cancelacion
# (redondeada a 3 decimales) y la primera y la ultima fecha de llegada,
# ordenado por la primera fecha.
resumen = con.execute("""
    SELECT periodo, count(*) AS reservas, round(avg(is_canceled), 3) AS tasa_cancelacion,
           min(arrival_date) AS primera_llegada, max(arrival_date) AS ultima_llegada
    FROM reservas_modelo
    GROUP BY periodo
    ORDER BY primera_llegada
""").df()

print(f"{RUTA_DB}: {con.execute('SELECT count(*) FROM reservas').fetchone()[0]} reservas")
print(resumen.to_string(index=False))
con.close()
