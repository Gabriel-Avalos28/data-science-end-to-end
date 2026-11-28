# Monitoreo del modelo de demanda

El modelo `pronostico-ventas-tiendas` (versión 1 en `produccion`, ver [`despliegue.md`](despliegue.md)) se sirve por lotes cada noche y también con el servicio de `servicio/`. Se vigilan dos tipos de métricas:

- **Métricas de sistema:** si el servicio responde, qué tan rápido y con qué errores. Se conocen al instante y salen de `/metricas`.
- **Métricas de modelo:** si las predicciones aciertan. Necesitan las ventas reales, que llegan al cierre de cada día. Mientras tanto se miran indicadores que no necesitan la verdad.

Cada predicción queda en `monitoreo/predicciones.jsonl`, con `id_prediccion`, `momento`, `version_modelo`, la entrada (`fecha`, `item_id`, `store_id`, `precio`, `es_dia_de_evento`) y la salida (`unidades_estimadas`, `serie_conocida`). Las ventas reales llegan por producto, tienda y día, así que la llave para unirlas con la predicción es `(fecha, item_id, store_id)`, y está completa en el registro. [`monitoreo/desempeno.py`](../monitoreo/desempeno.py) hace esa unión.

## Qué se vigila

| Métrica | Tipo | De dónde sale | Cuándo se conoce | Alerta si |
|---|---|---|---|---|
| Latencia p95 de `/predecir` | Sistema | `/metricas` (middleware de `servicio/api.py`) | Al instante | p95 > 100 ms durante 5 minutos (en la simulación, p50 36 ms y p95 44 ms) |
| Errores de servidor (500 o más, incluye 503 sin modelo) | Sistema | `/metricas` | Al instante | Cualquier error: el problema es nuestro |
| Errores de validación (422) | Sistema (calidad de los datos que llegan) | `/metricas` | Al instante | Más del 1% de las peticiones: alguien llama con un formato viejo o roto |
| Modelo cargado | Sistema | `/salud` (`modelo_cargado`, `version_modelo`) | Al instante | `modelo_cargado` es `false`, o `version_modelo` no es la que tiene el alias `produccion` |
| Filas del lote nocturno | Sistema | La tabla que deja el lote | Al terminar el lote | Menos de 30,490 series: el lote quedó incompleto |
| Unidades estimadas promedio por día-producto | Modelo, indirecta (deriva de las predicciones) | `monitoreo/predicciones.jsonl` | El mismo día | Fuera de ±20% de 1.44 (el promedio vendido en entrenamiento) en una semana |
| Fracción de series sin referencias (`serie_conocida = false`) | Modelo, indirecta (calidad de la entrada) | `monitoreo/predicciones.jsonl` | El mismo día | Más del 1%: productos nuevos, con features imputadas |
| Costo de stock por semana y por versión | **Modelo (la métrica del negocio)** | `monitoreo/desempeno.py` (registro + ventas reales) | Al día siguiente (cierre de ventas del día) | Más de 1.25 veces la referencia (3.0457 de la versión 1 en prueba) en una semana |
| MAE por semana y por versión | Modelo | `monitoreo/desempeno.py` | Al día siguiente | Informativo: no decide solo, porque "siempre 0" gana en MAE (Semana 11) |
| PSI de `precio_relativo` y de `CAT_ID` (últimas 1,000 predicciones) | Modelo, indirecta (deriva de datos) | `/deriva` (`servicio/deriva.py`) | Al instante, con la ventana llena | PSI de `precio_relativo` > 0.15, o PSI de `CAT_ID` > 0.05 (ver **Deriva**) |

## Lo que mostró la simulación

`python -m monitoreo.simular_ventas` pasó por el servicio 3,200 días-producto reales de las últimas 8 semanas de 2016 (400 por semana). Las primeras 4 semanas las sirvió la versión 1 y las últimas 4 la versión 2. Después `python -m monitoreo.desempeno` las unió con las ventas reales:

| Semana | Versión | Costo de stock | Veces la referencia | Promedio estimado | Promedio vendido |
|---|---|---|---|---|---|
| 2016-03-28 | 1 | 2.6568 | 0.87 | 1.39 | 1.34 |
| 2016-04-04 | 1 | 3.2952 | 1.08 | 1.38 | 1.51 |
| 2016-04-11 | 1 | 2.9411 | 0.97 | 1.35 | 1.35 |
| 2016-04-18 | 1 | 2.9022 | 0.95 | 1.39 | 1.43 |
| 2016-04-25 | 2 | 3.2934 | 1.08 | 1.41 | 1.41 |
| 2016-05-02 | 2 | 3.2290 | 1.06 | 1.54 | 1.48 |
| 2016-05-09 | 2 | **4.1095** | **1.35** | 1.51 | **1.88** |
| 2016-05-16 | 2 | 3.0623 | 1.01 | 1.36 | 1.42 |

Métricas de sistema: 3,205 peticiones, 5 errores de validación (las peticiones mal formadas a propósito), 0 errores de servidor, p50 de 36 ms y p95 de 44 ms.

La semana del 9 de mayo cruza el umbral del costo (1.35 veces la referencia), pero ningún indicador sin la verdad lo anticipó: el promedio estimado (1.51) estaba dentro de ±20% de 1.44. Lo que pasó es que esa semana **se vendió más** (1.88 por día-producto). El modelo subestimó, que es el error caro. Solo las ventas reales lo muestran.

En promedio, la versión 1 tuvo un costo de 2.95 en sus 4 semanas y la versión 2 de 3.42. Pero cada una sirvió semanas distintas, así que esa diferencia mezcla la versión con el período. Para comparar dos versiones de verdad, las dos tienen que predecir los mismos días.

## Deriva

`python -m monitoreo.deriva_proyecto` toma los días de prueba de 2016 (que el modelo no vio) y la versión en producción, y arma ventanas de 1,000 predicciones, del mismo tamaño que la que guarda el monitor del servicio. En cada ventana mide el PSI de dos features contra entrenamiento, y el costo de stock y el MAE del modelo:

- **`precio_relativo`**: una temporada de ofertas la mueve.
- **`CAT_ID`**: un cambio en la mezcla de productos que se piden la mueve.

Las derivas que simula:

- **Deriva de datos, ofertas:** los días con el producto en oferta (`precio_relativo < 0.95`) salen 2, 4 u 8 veces más seguido. Son filas reales, así que su venta también es real.
- **Deriva de datos, hogar:** los productos `HOUSEHOLD` salen 2 o 4 veces más seguido. Pasaría, por ejemplo, si el servicio lo usa un tablero de ese departamento.
- **Deriva conceptual:** los mismos productos, tiendas, días y precios, pero se vende 10%, 30% o 50% más. Pasaría, por ejemplo, si cierra un competidor cercano.

| Escenario | PSI `precio_relativo` | PSI `CAT_ID` | Costo de stock | MAE |
|---|---|---|---|---|
| Ventanas normales: máximo de 200 (promedio) | 0.1185 (0.0693) | 0.0099 (0.0020) | 3.7501 (3.0163) | 1.7526 (1.4991) |
| Datos: ofertas ×2 | 0.0760 | 0.0027 | 2.9689 | 1.5011 |
| Datos: ofertas ×4 | **0.2196** | 0.0057 | 3.1601 | 1.5821 |
| Datos: ofertas ×8 | **0.5790** | 0.0116 | 3.0712 | 1.5722 |
| Datos: hogar ×2 | 0.0610 | **0.1198** | 2.8095 | 1.3730 |
| Datos: hogar ×4 | 0.0666 | **0.4917** | 2.5391 | 1.2414 |
| Conceptual: +10% de demanda | 0.0751 | 0.0016 | 3.2558 | 1.5709 |
| Conceptual: +30% de demanda | 0.0751 | 0.0016 | **3.9496** | 1.7823 |
| Conceptual: +50% de demanda | 0.0751 | 0.0016 | **4.6769** | 2.0104 |

Las derivas de datos mueven mucho el PSI pero casi no empeoran el modelo: con más productos del hogar el costo incluso baja, porque esos productos venden poco y son más fáciles de predecir. La deriva conceptual hace lo contrario: no mueve el PSI, porque las entradas son las mismas, pero el costo sube de 3.02 a 3.95 con +30% de demanda y a 4.68 con +50%.

**El umbral.** El PSI del precio se mueve mucho más por azar que el de la categoría: en 200 ventanas normales, sus máximos fueron 0.1185 y 0.0099. Por eso cada feature tiene su propio umbral:

| Umbral del precio | Umbral de la categoría | Falsas alarmas (200 normales) | Detecta ofertas ×4 | Detecta hogar ×2 | Detecta +30% de demanda |
|---|---|---|---|---|---|
| 0.10 | 0.10 | 3.5% | 100% | 81% | 3.5% |
| 0.15 | 0.15 | 0% | 99.5% | 7.5% | 0% |
| **0.15** | **0.05** | **0%** | **99.5%** | **100%** | **0%** |

Elegí **0.15 para `precio_relativo`** (por encima del máximo normal, 0.1185, y por debajo de ofertas ×4, 0.2196) y **0.05 para `CAT_ID`** (cinco veces el máximo normal, 0.0099, y menos de la mitad de hogar ×2, 0.1198). Con esos dos umbrales no hubo ninguna falsa alarma en 200 ventanas normales, y se detectaron el 99.5% de las ventanas de ofertas ×4 y el 100% de las de hogar ×2. El servicio los usa en `servicio/deriva.py`, y la referencia queda en `servicio/referencia_deriva.json`.

**Lo que esta alerta no detecta:**
- **La deriva conceptual.** Si cambia cuánto se vende con los mismos precios y productos (un competidor que cierra, un cambio de hábitos, un feriado nuevo), el PSI no se mueve (0% de detección con +30%). Eso solo lo ve el costo de stock por semana de `monitoreo/desempeno.py`, al día siguiente.
- **Las features que no mira.** Un cambio en la mezcla de tiendas, de días de la semana o de días SNAP no mueve estos dos PSI.
- **Una deriva lenta que ya está pasando.** Los precios suben con el tiempo. En la simulación de 8 semanas de 2016 (`python -m monitoreo.simular_ventas`), la ventana de fines de mayo terminó con un PSI de `precio_relativo` de 0.1267, más que el 0.0616 de toda la prueba. No alerta todavía, pero se acerca a 0.15. Cuando cruce el umbral, la decisión no será arreglar nada sino **reentrenar** con precios más recientes, y recalcular `precio_promedio` y la referencia.
