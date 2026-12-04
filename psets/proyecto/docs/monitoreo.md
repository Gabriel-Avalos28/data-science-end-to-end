# Monitoreo del modelo de demanda semanal

El modelo `m5-forecast-modelo` (versión 1 con el alias `champion`, ver [`despliegue.md`](despliegue.md)) pronostica cada lunes, en un lote, las unidades de la semana y el punto de reorden de las 3,000 series. Se vigilan dos tipos de métricas:

- **Métricas de sistema:** si el servicio responde, qué tan rápido y con qué errores. Se conocen al instante y salen de `/metricas` y `/salud`.
- **Métricas de modelo:** si los pronósticos aciertan. Necesitan las ventas reales de la semana, que se conocen el domingo, así que llegan **una semana después** del pronóstico. Mientras tanto se miran indicadores que no necesitan la verdad: la deriva de las features (`/deriva`) y la escala de los pronósticos.

Cada serie pronosticada queda en `monitoreo/predicciones.jsonl`, con `id_lote`, `momento`, `version_modelo`, la llave (`fecha_origen`, `item_id`, `store_id`), la salida (`unidades_semana`, `punto_de_reorden`) y lo que hace falta para calcular las métricas del PSet 3 sin volver a armar features (`dept_id`, `_escala`, `_peso`, `precio`, `ventas_28d`, `precio_rel_91d`, `n_dias_snap`). Las ventas reales llegan por producto, tienda y semana, así que la llave para unirlas es `(fecha_origen, item_id, store_id)`. [`monitoreo/desempeno.py`](../monitoreo/desempeno.py) hace esa unión.

## Qué se vigila

| Métrica | Tipo | De dónde sale | Cuándo se conoce | Alerta si |
|---|---|---|---|---|
| Latencia p95 de `/predecir` | Sistema | `/metricas` (middleware de `servicio/api.py`) | Al instante | p95 > 30 s en el lote del lunes: 8 veces lo medido (3.5 s de mediana, 4.6 s de máximo), todavía muy lejos de las 6 horas de margen |
| Errores de servidor (500 o más, incluye 503 sin modelo, historia o cuantiles) | Sistema | `/metricas` | Al instante | Cualquier error: sin lote no hay pedido |
| Errores de validación (422) | Sistema (calidad de los lotes que llegan) | `/metricas` | Al instante | Cualquier 422 en el lote del lunes: quien llama manda un día que no es lunes, series repetidas o series que el servicio no conoce |
| Modelo cargado y versión | Sistema | `/salud` (`modelo_cargado`, `version_modelo`) | Al instante | `modelo_cargado` es `false`, o `version_modelo` no es la del alias `champion` |
| Series sin pronóstico | Sistema / calidad de la entrada | `/metricas` (`series_sin_pronostico`) y la respuesta del lote | Al instante | Más de 1% del lote (30 series): les falta historia y van con la regla |
| PSI de `precio_rel_91d`, `ventas_28d` y `dept_id` (ventana: las últimas 3,000 series, un lote) | Modelo, indirecta (deriva de datos) | `/deriva` y `alerta_deriva` en cada respuesta (`servicio/deriva.py`) | Al instante, con el lote | PSI > 0.135, 0.07 o 0.002 (ver **Deriva**) |
| Promedio pronosticado por serie | Modelo, indirecta (deriva de las predicciones) | `monitoreo/desempeno.py` (sin la verdad) | Al instante | Fuera de ±20% del promedio de las 4 semanas de prueba (17.9 unidades) |
| WRMSSE por semana y por versión | **Modelo (la métrica de la decisión)** | `monitoreo/desempeno.py` (registro + ventas reales) | Una semana después | Más de 1.25 veces la referencia, 0.7546 (ver [`criterio_retirada.md`](criterio_retirada.md)) |
| Sesgo por semana | Modelo | `monitoreo/desempeno.py` | Una semana después | Más de 10% (en valor absoluto) |
| Servicio y `exceso_usd` del punto de reorden por semana | **Modelo (la métrica del negocio)** | `monitoreo/desempeno.py` | Una semana después | Servicio < 0.90, o `exceso_usd` mayor que el de la regla |
| WRMSSE del modelo contra el de la regla sobre las mismas series | Modelo | `monitoreo/desempeno.py` y `monitoreo/criterio_retirada.py` | Una semana después | El modelo pierde con la regla 4 semanas seguidas |
| Cobertura del punto de reorden en la comida de las semanas SNAP, por estado | Modelo, por grupo | `monitoreo/criterio_retirada.py` | Una semana después | Menor que 0.90, con 200 series o más, 2 semanas SNAP seguidas |

## Lo que mostró la simulación

`python -m monitoreo.simular_ventas` mandó al servicio, como lo haría el sistema de reabastecimiento, los 4 lotes de prueba de 2016 (los lunes del 25 de abril al 16 de mayo, 3,000 series cada uno) y 5 lotes mal formados a propósito. Después `python -m monitoreo.desempeno` unió las 12,000 series pronosticadas con sus ventas reales:

| Semana | Versión | WRMSSE | Veces la referencia | Sesgo | Servicio | `exceso_usd` | WRMSSE de la regla |
|---|---|---|---|---|---|---|---|
| 2016-04-25 | 1 | 0.6072 | 0.80 | −0.024 | 0.952 | 43.85 | 0.7164 |
| 2016-05-02 | 1 | 0.6412 | 0.85 | −0.035 | 0.954 | 44.16 | 0.6832 |
| 2016-05-09 | 1 | 0.6627 | 0.88 | −0.034 | 0.945 | 43.93 | 0.7105 |
| 2016-05-16 | 1 | 0.6115 | 0.81 | −0.016 | 0.951 | 44.30 | 0.6602 |
| **Las 4 juntas** | 1 | **0.7546** | | −0.027 | 0.950 | **44.06** | 0.8157 |

Las 4 semanas juntas dan **exactamente las métricas de prueba del PSet 3** (WRMSSE 0.754586, `exceso_usd` 44.0608). Es la prueba de punta a punta de que el servicio arma las mismas features y sirve el mismo modelo que se eligió. El WRMSSE de una semana es menor que el de las 4 juntas porque la escala del error se mide sobre la serie completa; por eso las semanas normales quedan entre 0.80 y 0.88 veces la referencia.

Métricas de sistema de la simulación: 9 peticiones, 5 errores de validación (los lotes mal formados), 0 errores de servidor, 12,000 series pronosticadas y 0 sin pronóstico. Ningún lote alertó por deriva. El modelo le ganó a la regla en las 4 semanas.

## Deriva

`python -m monitoreo.deriva_proyecto` arma la referencia con las 305,970 filas de entrenamiento y mide el PSI de tres features:

- **`precio_rel_91d`** (el precio frente a su promedio de 91 días): una ola de promociones la mueve.
- **`ventas_28d`** (las ventas de las últimas 4 semanas): la feature que más pesa y la base de la regla. Un cambio en el nivel de ventas que llega a la historia la mueve.
- **`dept_id`**: un cambio en el surtido o en la mezcla de series del lote la mueve.

**Las semanas normales.** Cada una de las 104 semanas de entrenamiento, tomada como un lote, da el PSI que se mueve solo por la temporada y el azar. El umbral de cada feature es **1.5 veces el máximo de esas 104 semanas**, así que ninguna semana normal habría alertado:

| | `precio_rel_91d` | `ventas_28d` | `dept_id` |
|---|---|---|---|
| PSI de las 104 semanas normales: promedio (máximo) | 0.0345 (0.0896) | 0.0135 (0.0461) | 0.0001 (0.0007) |
| **Umbral** (1.5 × máximo) | **0.135** | **0.07** | **0.002** |

**Los escenarios**, sobre los 4 lotes reales de prueba (semanas que el modelo no vio). En cada uno se mide lo que ve el servicio el lunes (PSI) y lo que ve el monitoreo el lunes siguiente, con la verdad (WRMSSE y sesgo). Promedio de las 4 semanas:

| Escenario | Tipo | PSI precio | PSI ventas 28d | PSI `dept_id` | Semanas con alerta | WRMSSE semanal | Sesgo |
|---|---|---|---|---|---|---|---|
| Sin cambio | Ninguna | 0.0838 | 0.0285 | 0.0001 | 0 de 4 | 0.631 | −0.027 |
| Promociones: 30% de las series bajan su precio 25% | **Datos** | **0.6189** | 0.0285 | 0.0001 | **4 de 4** | 0.653 | −0.056 |
| Surtido: el lote trae 3 veces más comida | **Datos** | 0.0732 | 0.0682 | **0.2482** | **4 de 4** | 0.617 | −0.030 |
| La demanda sube 10% con las mismas features | **Conceptual** | 0.0838 | 0.0285 | 0.0001 | 0 de 4 | **0.853** | **−0.116** |
| La demanda sube 30% con las mismas features | **Conceptual** | 0.0838 | 0.0285 | 0.0001 | 0 de 4 | **1.165** | **−0.252** |

**Así se distinguen las dos derivas.** La deriva de **datos** mueve el PSI y casi no mueve el error: con las promociones el WRMSSE sube de 0.631 a 0.653, y con más comida incluso baja. La alerta avisa el mismo lunes que los lotes ya no se parecen al entrenamiento, y la respuesta es **revisar**, no reentrenar de inmediato. La deriva **conceptual** hace lo contrario: las entradas son las mismas, así que el PSI no se mueve (0 alertas), pero el error sube 35% con +10% de demanda y 85% con +30%, y el sesgo pasa de −3% a −12% y −25%: el modelo se queda corto. Eso solo lo ven el WRMSSE y el sesgo de `monitoreo/desempeno.py`, una semana después, y es lo que dispara **ajustar** en [`criterio_retirada.md`](criterio_retirada.md).

El servicio usa la referencia y los umbrales de `servicio/referencia_deriva.json`. En la simulación, el último lote (16 de mayo) dio PSI de 0.0828, 0.0370 y 0.0001: sin alerta.

**Lo que esta alerta no detecta:**

- **La deriva conceptual**, como muestran los escenarios: si cambia cuánto se vende con las mismas features (un competidor que cierra, un cambio de hábitos), el PSI no se mueve.
- **Las features que no mira.** Un cambio en los días SNAP o de evento, o en la mezcla de tiendas, no mueve estos tres PSI.
- **Un cambio que llega lento.** `ventas_28d` solo se mueve cuando el cambio ya está en las últimas 4 semanas de historia. Para entonces, el WRMSSE semanal ya lo mostró.
