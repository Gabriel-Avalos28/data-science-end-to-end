"""Constantes del proyecto. Todo el codigo las lee de aqui; ningun otro archivo repite estos numeros.

Son las mismas del PSet 3 del grupo (repositorio M5_forecast_pipeline, pset_3/src/config.py): cambiar
una cambia la muestra, la tabla de modelado o la division, y el modelo deja de ser el de la decision.
"""

from pathlib import Path

# ---------- Rutas (relativas a esta carpeta, sin resolver ../: importar no falla donde no hay datos) ----------
PROYECTO = Path(__file__).parent / ".."
DATOS = PROYECTO / "data" / "processed"
RUTA_OBT = DATOS / "obt_sales.csv.gz"              # la OBT completa que deja el pipeline del PSet 2
RUTA_MUESTRA = DATOS / "obt_muestra.parquet"       # las 3,000 series del PSet 3, todos sus dias
RUTA_META = DATOS / "obt_muestra.meta.json"        # huella y procedencia de la muestra

# ---------- Fuente ----------
TABLA_ORIGEN = "M5.OBT.OBT_SALES"  # una fila por producto x tienda x dia (PSet 2)

# ---------- Prueba final ----------
D_PRUEBA_INI = 1914  # primer dia de la prueba: ultimos 28 dias (d_1914..d_1941 = 2016-04-25 a 2016-05-22)
D_FIN = 1941         # ultimo dia con ventas observadas

# ---------- Validacion ----------
HORIZONTE = 7            # dias que se pronostican desde cada origen (una semana)
N_CORTES = 5             # cortes de validacion de 28 dias, inmediatamente antes de la prueba
ORIGENES_POR_CORTE = 4   # origenes por corte (28 dias / 7)

# ---------- Seleccion de series (clase A) ----------
D_ABC_INI = 1410   # ventana de 364 dias anterior a la validacion: la seleccion no mira el futuro
D_ABC_FIN = 1773
UMBRAL_ABC = 0.80  # la clase A acumula hasta el 80% del ingreso de la ventana
N_SERIES = 3000    # tamano de la muestra estratificada (tienda x categoria) de la clase A
SEMILLA = 42

# ---------- Tabla de modelado semanal ----------
SEMANAS_ENTRENAMIENTO = 104                                # dos anos de origenes de desarrollo
D_ENTRENA_INI = D_PRUEBA_INI - 7 * SEMANAS_ENTRENAMIENTO  # = 1186
MIN_SEMANAS_HISTORIA = 8                                   # semanas completas desde el lanzamiento

# ---------- Metrica de negocio ----------
NIVEL_SERVICIO = 0.95  # probabilidad objetivo de cubrir la demanda de la semana

# ---------- La decision del PSet 3 (docs/decision_modelo.md) ----------
RUN_ID_DECISION = "99727a2e225644c2a3c778adc6b1bfa4"   # corrida tuning_boosting del experimento m5-forecast
HUELLA_DECISION = "5870b6acd9c09382f9aad189e65dfaa0d562842a5828e36a34acaf5b7e62a480"
WRMSSE_PRUEBA_DECISION = 0.7545863220399659             # prueba_champion_wrmsse de la corrida final

# Metricas registradas en la corrida final del PSet 3 (998c804edc8942668c4dab505f1115cb), prueba de 4 origenes
PRUEBA_PSET3 = {
    "champion": {"wrmsse": 0.754586, "wape": 0.271964, "sesgo": -0.027320, "mae": 4.993695,
                 "servicio": 0.95025, "exceso_usd": 44.060801, "faltante_usd": 0.976488},
    "regla": {"wrmsse": 0.815730, "wape": 0.301605, "sesgo": -0.021457, "mae": 5.537937,
              "servicio": 0.95125, "exceso_usd": 47.305964, "faltante_usd": 1.190322},
}
