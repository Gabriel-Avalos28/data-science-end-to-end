"""Comprobacion del Ejercicio 2. Correla desde esta carpeta:

    python comprobar.py

Prueba cada funcion de criterio_fraude.py con pocas semanas y pocos pagos
inventados. Imprime OK o revisa por cada paso. No la modifiques.
"""

import pandas as pd

import criterio_fraude as c


def comprobar(numero, condicion):
    if condicion:
        print(f"Paso {numero}: OK")
    else:
        print(f"Paso {numero}: revisa")


def intentar(funcion, *argumentos):
    try:
        return funcion(*argumentos)
    except Exception:
        return None


def columna(tabla, nombre):
    if tabla is None or nombre not in tabla:
        return None
    return list(tabla[nombre])


semanas = pd.DataFrame({
    "recall": [0.80, 0.40, 0.60, 0.30, 0.20],
    "costo": [900, 1800, 1700, 2000, 1800],
    "madura": [True, True, True, True, False],
}, index=["s1", "s2", "s3", "s4", "s5"])

ajuste = intentar(c.con_ajuste, semanas)
comprobar(1, columna(ajuste, "ajustar") == [False, True, False, True, True])

retiro = intentar(c.con_retiro, semanas)
comprobar(2, columna(retiro, "retirar") == [False, False, False, False, True])

pagos = pd.DataFrame({
    "semana": ["2026-11-02"] * 10 + ["2026-11-09"] * 10 + ["2026-11-16"] * 4,
    "es_fraude": [False] * 19 + [True] + [False] * 4,
    "falsa_alarma": [True, True, False, False, False, False, False, False, False, False,
                     True, False, False, False, False, False, False, False, False, False,
                     True, True, True, True],
    "origen_tarjeta": ["a", "a", "a", "a", "b", "b", "b", "b", "b", "b",
                       "b", "b", "b", "b", "b", "b", "c", "c", "c", "c",
                       "c", "c", "c", "c"],
})
minimo_original = c.MINIMO_GRUPO
c.MINIMO_GRUPO = 4
grupos = intentar(c.grupos_a_revisar, pagos)
c.MINIMO_GRUPO = minimo_original
comprobar(3, grupos is not None and list(grupos.index) == ["a"])

completo = semanas.assign(ajustar=[False, True, False, True, True], retirar=[False, False, False, True, True])
decision = intentar(c.con_decision, completo)
comprobar(4, columna(decision, "decision") == ["mantener", "ajustar", "mantener", "retirar", "retirar"])

decidido = completo.assign(decision=["mantener", "ajustar", "mantener", "retirar", "retirar"])
espera = intentar(c.con_espera, decidido)
comprobar(5, columna(espera, "decision") == ["mantener", "ajustar", "mantener", "retirar", "esperar"])
