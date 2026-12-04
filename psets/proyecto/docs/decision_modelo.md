# Decisión del modelo

**Modelo final (champion):** LightGBM (`LGBMRegressor`, objetivo Poisson, 975 árboles, `learning_rate` 0.0419, 52 hojas, `min_child_samples` 146, `reg_lambda` 0.674, `subsample` 0.789, `colsample_bytree` 0.726, `random_state=42`), sin logaritmo en el objetivo ni en las features, con la preparación de [`modelado/pipeline_proyecto.py`](../modelado/pipeline_proyecto.py) (`modelo_final()`).

**Corrida en MLflow:** `run_id` **`99727a2e225644c2a3c778adc6b1bfa4`**, la corrida ganadora del ajuste de hiperparámetros del PSet 3 del grupo (experimento `m5-forecast`, repositorio [rosvjames/M5_forecast_pipeline](https://github.com/rosvjames/M5_forecast_pipeline), carpeta `pset_3/`). La corrida final que lo eligió es `998c804edc8942668c4dab505f1115cb` (fase `final`), con la regla de negocio en `8908a669a88f411e9676392f42119054`. Datos: la muestra con huella SHA-256 `5870b6acd9c09382f9aad189e65dfaa0d562842a5828e36a34acaf5b7e62a480`.

**Lo que lo sostiene:** en las 4 semanas de prueba de 2016 (12,000 series-semana que nadie miró antes de elegir), su **WRMSSE es 0.7546**, contra 0.8157 de la regla de negocio que usa hoy la tienda (pedir lo vendido en las últimas 4 semanas dividido para 4) y 0.7626 del segundo mejor modelo (bosque aleatorio). Con un punto de reorden al 95% de servicio, deja **44.06 USD de inventario de más por serie-semana**, contra 47.31 de la regla: **3.25 USD menos (6.9%)** con el mismo nivel de servicio (0.950 contra 0.951). Le gana a la regla en las 4 semanas de prueba y en los 5 cortes de la validación temporal.

## Qué predice y con qué se mide

El modelo estima **cuántas unidades de un producto se van a vender en una tienda en los próximos 7 días**, el lunes antes de que empiece la semana. Con esa estimación la tienda arma el pedido semanal: pide hasta un **punto de reorden** (la estimación más un margen de seguridad) que cubra la demanda de la semana 95 de cada 100 veces.

Los datos son las ventas diarias de Walmart del M5 (10 tiendas en California, Texas y Wisconsin, de 2011 a 2016), en la tabla `obt_sales` del PSet 2. El modelo usa una **muestra de 3,000 series** (producto en tienda) de **clase A**: las 11,390 series que juntan el 80% de los ingresos entre los días 1410 y 1773, de las que se eligen 3,000 estratificadas por tienda y categoría (semilla 42). La tabla de modelado tiene una fila por serie y lunes (`origen`), cada 7 días desde el día 1186 (abril de 2014): 305,970 filas de desarrollo (104 lunes) y 12,000 de prueba (los lunes 1914, 1921, 1928 y 1935, del 25 de abril al 16 de mayo de 2016).

**Las métricas:**

- **WRMSSE** (la del M5): el error de cada serie dividido por el de un pronóstico ingenuo de esa serie, ponderado por los ingresos de la serie. Así las series que más venden pesan más, y una serie de 2 unidades no se compara en unidades con una de 200. Es la métrica con que se eligió el modelo.
- **WAPE, sesgo y MAE**, como control: el error total en unidades, si el modelo se queda corto o se pasa en el total, y el error promedio por serie.
- **La métrica de negocio, `exceso_usd`:** cuántos dólares de inventario sobran por serie-semana cuando se pide hasta el punto de reorden al 95%. El margen de seguridad de cada departamento se calibra con predicciones fuera de muestra del desarrollo (5 cortes), así que dos modelos se comparan con el mismo servicio y gana el que necesita menos inventario para darlo.

## Las features

26 features por serie y lunes, todas calculadas con lo que se conoce el domingo anterior ([`modelado/features_proyecto.py`](../modelado/features_proyecto.py), el `features.py` del grupo):

| Grupo | Features | Por qué |
|---|---|---|
| Ventas recientes | `ventas_7d`, `ventas_14d`, `ventas_28d`, `ventas_56d`, `ventas_91d`, `ventas_ly` (la misma semana del año anterior), `tendencia` | La demanda de la semana que viene se parece a la de las últimas semanas; `ventas_28d` es la que más pesa |
| Variabilidad e intermitencia | `desv_8s`, `max_8s`, `semanas_cero_8s`, `dias_cero_28d`, `dias_desde_venta` | Muchas series venden a saltos: no se pronostican igual que las que venden todos los días |
| Precio | `precio`, `precio_rel_91d` (el precio frente a su promedio de 91 días) | Una promoción se ve en relación con el precio normal |
| Calendario | `n_dias_snap`, `snap_foods`, `n_dias_evento`, `evento_cultural`, `evento_nacional`, `evento_religioso`, `evento_deportivo`, `navidad_en_semana`, `mes`, `semana_del_anio` | La comida sube en los días de beneficio SNAP y la demanda cambia con los feriados |
| Serie | `dept_id`, `store_id` (one-hot) | El nivel de cada departamento y tienda |

Ninguna feature usa ventas de la semana que se predice. Las columnas que se calculan con las ventas del mismo día (`REVENUE`, `IS_SALES_SPIKE`, `IS_SUSPECTED_STOCKOUT_*`) quedan fuera, y dos pruebas lo comprueban: `test_el_objetivo_y_las_columnas_de_control_no_llegan_al_modelo` y `test_las_features_no_miran_la_semana_que_pronostican`.

## Los candidatos

Todos con la misma tabla, las mismas features y los mismos 5 cortes temporales del desarrollo (cada corte entrena con el pasado y valida 4 lunes siguientes). Valores de la validación cruzada temporal (promedio de los 5 cortes), de `docs/corridas.csv` del grupo:

| Modelo | WRMSSE (CV) | `exceso_usd` (CV) | Segundos de CV |
|---|---|---|---|
| Ingenuo: la media de la serie | 2.2938 | 105.86 | 2.4 |
| **Regla de negocio:** `ventas_28d` / 4 | 0.8881 ± 0.0270 | 47.80 | 0.004 |
| Ridge | 0.8590 | 47.47 | 2.5 |
| Red neuronal (MLP) | 0.9066 | 50.87 | 352.6 |
| Modelo fundacional (Chronos-2, sin entrenar) | 0.8503 | 47.04 | - |
| Bosque aleatorio | 0.8250 | 45.54 | 184.4 |
| LightGBM | 0.8218 | 45.35 | 7.2 |
| Bosque aleatorio ajustado (30 configuraciones) | 0.8139 ± 0.0175 | 45.01 | 87.4 |
| **LightGBM ajustado (30 configuraciones)** | **0.8070 ± 0.0192** | **44.70** | 99.0 |

El grupo también probó un LLM (Claude Opus 5.5) que pronostica con las últimas semanas en el prompt. Sobre las series que alcanzó a pronosticar dio un WRMSSE parecido (0.80), pero con una desviación 8 veces mayor entre cortes (0.16), un exceso de inventario de 70.48 USD y un costo de API por cada lote, así que quedó descartado.

Probar el logaritmo en el objetivo empeoró a LightGBM (0.856 contra 0.822) y le metió un sesgo de −11%: con el logaritmo, el modelo estima la mediana y se queda corto en el total. Por eso el modelo final no usa logaritmos.

## La validación

La validación es **temporal**: el modelo pronostica semanas futuras, así que cada corte entrena con el pasado y valida con las 4 semanas siguientes, con un margen para que ninguna semana quede a los dos lados. Para comparar, el grupo también hizo 5 cortes al azar (`docs/validacion_esquemas.csv`):

| Esquema | Modelo | WRMSSE (promedio ± desviación) | `exceso_usd` |
|---|---|---|---|
| **Temporal** | **LightGBM (champion)** | **0.8070 ± 0.0192** | **44.70** |
| Temporal | Bosque aleatorio (challenger) | 0.8139 ± 0.0175 | 45.01 |
| Temporal | Regla de negocio | 0.8881 ± 0.0270 | 47.80 |
| Al azar | LightGBM | 0.8073 ± 0.0079 | 44.43 |
| Al azar | Bosque aleatorio | 0.8219 ± 0.0087 | 45.01 |
| Al azar | Regla de negocio | 0.9174 ± 0.0136 | 48.91 |

Al azar, la desviación es 2.4 veces menor: mezclar semanas esconde que el error cambia con el período. Con el esquema temporal, **LightGBM le gana a la regla en los 5 cortes** (0.0811 de WRMSSE en promedio) y al bosque en 4 de 5. Entre LightGBM y el bosque, la diferencia de WRMSSE (0.007) es menor que una desviación, así que el grupo la tomó como un **empate técnico** y desempató con la métrica de negocio: LightGBM deja 0.31 USD menos de inventario por serie-semana en la validación y 0.39 USD menos en la prueba (44.06 contra 44.45).

## La decisión

Se eligió **LightGBM** como champion y el bosque aleatorio como challenger porque:

1. **Tiene el menor error** en la validación temporal (0.8070) y en la prueba (0.7546), y le gana a la regla de negocio en todos los cortes y en todas las semanas de prueba.
2. **Da el mismo servicio con menos inventario:** 44.06 USD por serie-semana, contra 47.31 de la regla (−6.9%) y 44.45 del bosque.
3. **Es práctico:** entrena en 38 segundos, pesa 5.9 MB (el bosque, 144 MB) y pronostica 1,000 series en 0.01 segundos.

| Prueba (4 semanas de 2016) | WRMSSE | WAPE | Sesgo | MAE | Servicio | `exceso_usd` |
|---|---|---|---|---|---|---|
| **LightGBM (champion)** | **0.7546** | **0.2720** | −0.0273 | **4.99** | 0.9503 | **44.06** |
| Bosque aleatorio (challenger) | 0.7626 | 0.2765 | −0.0134 | 5.08 | 0.9522 | 44.45 |
| Regla de negocio | 0.8157 | 0.3016 | −0.0215 | 5.54 | 0.9513 | 47.31 |

| WRMSSE por semana de prueba | 25 abr | 2 may | 9 may | 16 may |
|---|---|---|---|---|
| LightGBM | 0.6072 | 0.6412 | 0.6627 | 0.6115 |
| Regla de negocio | 0.7164 | 0.6832 | 0.7105 | 0.6602 |

## Cómo se comprueba que el modelo servido es este

El modelo se sirve desde el registro de MLflow como **`m5-forecast-modelo`**, el mismo nombre que usó el grupo, y el servicio carga la versión que tiene el alias **`champion`** (ver [`despliegue.md`](despliegue.md)). La versión 1 sale de `python -m servicio.registrar_modelo`, que vuelve a armar la muestra, la tabla y el modelo con el código de este proyecto:

| | Corrida de la decisión (PSet 3) | Versión 1 del registro (PSet 4) |
|---|---|---|
| Datos | Muestra de Snowflake, huella `5870b6acd9c0…` | Muestra de `obt_sales.csv.gz` (`python -m modelado.muestra_proyecto`), huella **`5870b6acd9c0…`**: la misma, byte por byte |
| Filas | 305,970 de desarrollo, 12,000 de prueba | 305,970 y 12,000 |
| Hiperparámetros | Los de la corrida `99727a2e…` | Los mismos (`HIPERPARAMETROS_CAMPEON`) |
| WRMSSE de prueba | 0.7545863220399659 | **0.7545863220399650** (diferencia de 9e-16) |
| `exceso_usd` de prueba | 44.0608 | **44.0608** |

La huella de la muestra se calcula sobre el contenido de las 3,000 series × 1,941 días, sin el momento de carga. Que coincida dice que los datos son los mismos, aunque esta vez salieron del CSV del PSet 2 y no de Snowflake. Con los mismos datos y los mismos hiperparámetros, el WRMSSE coincide hasta el último decimal que se puede comparar.

`registrar_modelo.py` lo comprueba solo: guarda en la versión las etiquetas `corrida_decision` = `99727a2e225644c2a3c778adc6b1bfa4`, `huella_datos` y `reproduce_decision` = `True` si el WRMSSE de prueba coincide con el de la corrida (tolerancia 1e-6). `python -m servicio.promover` muestra esas etiquetas al listar las versiones, y `/salud` del servicio dice qué versión sirve. La prueba `test_modelo_final_es_el_de_la_decision` falla si alguien cambia los hiperparámetros de `modelo_final()`.

## Lo que el modelo no hace bien

- **Se queda corto en el total**, con un sesgo de −2.7% en la prueba: pide un poco menos de lo que se vende. El punto de reorden lo compensa (el servicio queda en 0.950), pero el monitoreo vigila el sesgo semana a semana ([`criterio_retirada.md`](criterio_retirada.md)).
- **Necesita 8 semanas de historia.** Una serie nueva no tiene `ventas_28d` ni `ventas_91d`: el servicio no la pronostica y para ella se usa la regla.
- **Solo conoce las 3,000 series de la muestra de clase A.** Las otras 27,490 series (el 20% de los ingresos y la mayoría de las series de poca venta) se siguen pidiendo con la regla.
