# Criterio de retirada del modelo de demanda semanal

El modelo `m5-forecast-modelo` (versión 1 con el alias `champion`, ver [`despliegue.md`](despliegue.md)) pronostica cada lunes las unidades de la semana de 3,000 series, y con su punto de reorden al 95% se arma el pedido. Este documento dice **cuándo se revisa, cuándo se ajusta y cuándo se retira**, con métricas que el monitoreo ya calcula ([`monitoreo.md`](monitoreo.md)). [`monitoreo/criterio_retirada.py`](../monitoreo/criterio_retirada.py) aplica cada condición semana por semana, con las mismas constantes de este documento:

```
python -m monitoreo.criterio_retirada
```

Las tres respuestas, de menor a mayor:

- **Revisar:** alguien mira qué pasó. El modelo sigue igual.
- **Ajustar:** se reentrena el modelo con las semanas recientes, o se corrige la parte afectada. El modelo sigue sirviendo mientras tanto.
- **Retirar:** el modelo deja de usarse para los pedidos y entra el respaldo, hasta que una versión nueva cumpla las condiciones para volver.

## Qué reemplaza al modelo si se retira

**El respaldo es la regla de negocio que la tienda usa hoy:** pedir lo vendido en las últimas 4 semanas dividido para 4 (`ventas_28d / 4`), con su propio punto de reorden al 95% (calibrado igual que el del modelo, con predicciones fuera de muestra del desarrollo). Es la línea base contra la que se eligió el modelo en el PSet 3, no necesita entrenamiento y se calcula con la misma historia que ya tiene el servicio. Para las series sin 8 semanas de historia ya se usa hoy.

Quien pide con el respaldo pierde:

- **Más inventario para el mismo servicio:** 47.31 USD de más por serie-semana contra 44.06 del modelo en la prueba (+7.4%), con el mismo servicio (0.951 contra 0.950).
- **Más error:** WRMSSE 0.8157 contra 0.7546 en la prueba, y 0.8881 contra 0.8070 en la validación temporal.
- **No reacciona a precios, eventos ni días SNAP:** pide lo mismo con el producto en oferta o a precio normal, en una semana de feriado o en una semana SNAP.
- **Cubre peor la comida de las semanas SNAP** en Texas y Wisconsin (ver **La condición por grupo**): apagar el modelo no protege a ese grupo.

## Las condiciones

**La referencia** es el WRMSSE de prueba de la versión 1, **0.7546**, el mismo de la corrida `99727a2e225644c2a3c778adc6b1bfa4`. Los umbrales se fijaron mirando las **20 semanas normales**: las semanas de la validación temporal del PSet 3, cada una pronosticada por un modelo que no la vio. En esas 20 semanas el WRMSSE semanal estuvo entre 0.620 y 0.773 (de 0.82 a **1.02 veces** la referencia), el sesgo entre −7.8% y +5.2%, y el modelo nunca perdió con la regla (0 de 20).

| # | Condición (métrica, umbral y semanas seguidas) | Respuesta | De dónde sale la métrica | Por qué ese umbral y esas semanas | Riesgo |
|---|---|---|---|---|---|
| 1 | WRMSSE semanal > **1.25 × 0.7546 = 0.943**, **1 semana** | **Revisar** | `monitoreo/desempeno.py` (registro + ventas reales) | La peor semana normal llegó a 1.02 veces: pasar 1.25 ya no es azar. Pero una semana sola puede ser un evento (un feriado, una tormenta) | Operativo |
| 2 | WRMSSE semanal > **0.943**, **2 semanas seguidas** | **Ajustar:** reentrenar con las semanas recientes | `monitoreo/desempeno.py` | Un evento dura una semana; dos seguidas indican un cambio que se queda. Con +30% de demanda (deriva conceptual, [`monitoreo.md`](monitoreo.md)) el WRMSSE semanal queda entre 1.12 y 1.27, y esta condición lo ve en la segunda semana | Operativo |
| 3 | \|Sesgo\| > **10%**, 1 semana revisar; **2 semanas seguidas**, ajustar | **Revisar / Ajustar** | `monitoreo/desempeno.py` | Las semanas normales nunca pasaron 7.8%. Con +10% de demanda el WRMSSE no llega a 0.943, pero el sesgo sí pasa 10% las 4 semanas (−11% a −13%): el modelo se queda corto en todo y el punto de reorden deja de cubrir | Operativo |
| 4 | WRMSSE semanal > **1.5 × 0.7546 = 1.132**, **2 semanas seguidas** | **Retirar** | `monitoreo/desempeno.py` | Es un error mayor que el de la regla en cualquier semana normal (la peor, 0.879). A ese nivel el pedido sale peor que sin modelo, y reentrenar toma más de una semana | Operativo |
| 5 | El modelo pierde con la regla (WRMSSE mayor sobre las mismas series), **4 semanas seguidas** | **Retirar** (de los pedidos) | `monitoreo/criterio_retirada.py` | En las 20 semanas normales y en las 4 de prueba el modelo ganó siempre. Cuatro semanas son un mes de pedidos: si en un mes entero la regla sale mejor, el modelo no se gana su lugar | Operativo |
| 6 | Comida (`FOODS`) en las semanas SNAP de un estado: cobertura del punto de reorden < **0.90**, con **≥ 200 series**, **2 semanas SNAP seguidas** del estado | **Ajustar el grupo** | `monitoreo/criterio_retirada.py` | Ver **La condición por grupo** | **Ético** |
| 7 | PSI de `precio_rel_91d` > 0.135, de `ventas_28d` > 0.07 o de `dept_id` > 0.002 en el lote | **Revisar** | `GET /deriva` y `alerta_deriva` (`servicio/deriva.py`) | 1.5 veces el máximo de 104 semanas normales: ninguna habría alertado. Solo revisar, porque en la simulación ninguna deriva de datos empeoró el WRMSSE más de 4% | Operativo |
| 8 | El lote del lunes falla (errores 500, o más de 1% de las series sin pronóstico) | **Retirar esa semana:** el pedido usa la regla | `GET /metricas` y la respuesta del lote | Sin pronóstico no hay pedido, y el pedido no puede esperar. Es un retiro de una semana, no de la versión | Operativo |

Retirar pesa más que ajustar, y ajustar más que revisar. Las condiciones 1 a 6 se miden con la verdad, que llega una semana después del pronóstico: las ventas de la semana se conocen el domingo.

## La condición por grupo

**El grupo: la comida (`FOODS`) en las semanas SNAP de cada estado.** SNAP es la ayuda de alimentos de Estados Unidos para familias de bajos ingresos. La reciben en días fijos del mes, distintos en cada estado, y la gastan en comida. Una semana SNAP de un estado es una con 4 o más días de beneficio (`n_dias_snap ≥ 4`). Si en esas semanas el punto de reorden se queda corto, el estante vacío lo encuentra una familia que tiene esos días para comprar con su beneficio, que no siempre puede ir a otra tienda y que no sabe a quién reclamarle: no sabe que fue un modelo. Si falta un producto de `HOBBIES` en una semana cualquiera, el que pierde es sobre todo Walmart.

**La métrica: la cobertura**, la parte de las series del grupo en que lo vendido en la semana no pasó el punto de reorden. El objetivo del modelo es 0.95 en todas las series. Se usa la cobertura y no el WRMSSE porque es lo que siente la familia (había producto o no) y porque se compara directo entre grupos y contra el objetivo. Sale del mismo registro que el resto: el departamento y `n_dias_snap` vienen en cada línea de `monitoreo/predicciones.jsonl`, y el estado sale del `store_id`.

**El umbral (0.90), el mínimo (200 series) y las semanas (2):**

- Con 200 series y una cobertura real de 0.95, la desviación por azar es de 0.015 (binomial). 0.90 queda 3.2 desviaciones por debajo: una semana bajo el umbral solo por azar pasa menos de 1 de cada 1,000 veces, y dos seguidas, prácticamente nunca. Con menos de 200 series la desviación crece y no se juzga.
- En la muestra, cada estado tiene entre 403 y 699 series de comida en una semana SNAP, así que se puede juzgar todas las semanas. En la cadena completa son unas 10 veces más.
- 0.90 es la mitad de camino entre el objetivo (0.95) y lo que daba la regla en la peor semana de la prueba (0.896): bajo 0.90, el grupo ya está peor que sin modelo.

**Lo que da en la prueba de 2016** (las semanas SNAP de las 4 servidas):

| Estado | Semana | Series | Cobertura del modelo | Cobertura de la regla |
|---|---|---|---|---|
| CA | 2016-05-02 | 699 | 0.957 | 0.943 |
| TX | 2016-05-02 | 403 | 0.943 | 0.943 |
| TX | 2016-05-09 | 403 | 0.960 | 0.938 |
| WI | 2016-05-02 | 510 | 0.935 | 0.939 |
| WI | 2016-05-09 | 510 | **0.929** | **0.896** |

Ninguna semana cae bajo 0.90, así que la condición no se cumple. Pero **Wisconsin es el estado a mirar:** en las 4 semanas, la comida de sus semanas SNAP tiene una cobertura de 0.932, contra 0.949 de la comida en otras semanas del mismo estado y 0.952 a 0.957 de las semanas SNAP de California y Texas. La regla la cubre todavía peor (0.918), y en la semana del 9 de mayo cae a 0.896: retirar el modelo empeoraría a este grupo.

**Si la condición se cumple, la respuesta es ajustar el grupo, no retirar el modelo:**

1. **Mientras tanto:** subir el cuantil del punto de reorden de la comida de ese estado en sus semanas SNAP hasta que la cobertura de las últimas semanas SNAP vuelva a 0.95. Es una corrección simple, se puede revertir y se revisa cada semana SNAP.
2. **La solución:** reentrenar con una feature que cruce el estado con `n_dias_snap` y con el departamento, y calibrar los cuantiles también por estado.

## Quién decide y quién se entera

| Respuesta | Quién decide | Quién se entera | Qué queda escrito |
|---|---|---|---|
| Revisar | Quien mantiene el modelo (el equipo de datos) | El equipo de datos | Una nota en el registro del monitoreo: qué pasó y si fue un evento |
| Ajustar (todo el modelo) | El equipo de datos | El jefe de reabastecimiento, porque los pedidos van a cambiar con la versión nueva | Una versión nueva en MLflow, con la etiqueta del motivo, que pasa a `champion` solo si cumple el criterio de [`despliegue.md`](despliegue.md) |
| Ajustar (un grupo) | El equipo de datos **junto con** el jefe de reabastecimiento y los gerentes de las tiendas del estado | Los encargados de tienda de ese estado, que son los primeros en ver si los estantes se vacían, y la gerencia, porque es un riesgo ético y de reputación | La corrección del grupo y su motivo en este documento, con la fecha |
| Retirar | **La gerencia de operaciones**, con la propuesta del equipo de datos | Los encargados de compras y de cada tienda, que vuelven a pedir con la regla, y la gerencia que aprobó el modelo | Se quita el alias `champion` en MLflow, con una etiqueta que dice el motivo, y se anota en `docs/despliegue.md` |
| Retirar una semana (lote fallido) | Automático: el pedido usa la regla | El equipo de datos (alerta) y reabastecimiento (aviso el lunes por la mañana) | El registro del lote |

**Para que una versión vuelva a producción** tiene que cumplir todo esto:

1. Tener **menor WRMSSE y menor `exceso_usd`** que la regla en cada una de las 4 semanas de prueba más recientes, con la misma muestra (la misma huella de datos).
2. Tener una **cobertura de 0.95 o más en la comida de las semanas SNAP de cada estado**, en la prueba.
3. Que la condición que la sacó no se cumpla en la prueba. Por ejemplo, si salió por una deriva conceptual, la prueba tiene que incluir semanas posteriores al cambio.
4. Pasar **2 semanas de piloto**, con sus pedidos al lado de los de la regla, sin cumplir ninguna condición. Dos semanas es lo mínimo que piden las condiciones 2 a 4 para juzgar.
5. Actualizar la referencia del monitor de deriva (`python -m monitoreo.deriva_proyecto`) con los datos de entrenamiento de la versión nueva.

## Lo que el criterio no ve

- **Las ventas que no ocurren porque faltó el producto.** La verdad que llega son las unidades vendidas, no las que se querían comprar. Si el punto de reorden se queda corto y el estante se vacía, la venta registrada baja, el error se ve más chico y el próximo reentrenamiento aprende a pedir todavía menos. Ninguna condición lo detecta, porque se mide sobre una verdad que el propio pedido recortó.
- **Un cambio que se compensa.** Si la comida sube 15% y el hogar baja 15%, el sesgo total casi no se mueve y el WRMSSE sube poco. Solo la condición 6 lo podría ver, y únicamente en las semanas SNAP.
- **Las series que no están en la muestra.** El criterio mira las 3,000 series de clase A. Las otras 27,490 series de la cadena (el 20% de los ingresos) se piden con la regla y no tienen condición propia.
- **Un grupo que no está en el criterio.** Solo se mira la comida de las semanas SNAP. Una tienda puntual o los productos de mayor venta podrían empeorar sin que el total ni el grupo lo muestren.

## Qué se habría cumplido ya

| Datos | Decisión semana por semana | Condición que se cumple |
|---|---|---|
| Las 20 semanas normales (validación temporal del PSet 3) | Mantener las 20 | Ninguna |
| Las 4 semanas servidas en la simulación (25 de abril al 16 de mayo de 2016) | Mantener las 4 (de 0.80 a 0.88 veces la referencia; sesgo de −1.6% a −3.5%) | Ninguna; la cobertura más baja del grupo fue 0.929 (Wisconsin, 9 de mayo) |
| Escenario de datos: promociones, o 3 veces más comida | Mantener las 4 (el PSI alerta las 4 semanas) | 7 (revisar) |
| Escenario conceptual: +10% de demanda | Revisar, ajustar, ajustar, ajustar | 3: el sesgo pasa 10% desde la primera semana |
| Escenario conceptual: +30% de demanda | Revisar, ajustar, ajustar, ajustar | 1, 2 y 3. No llega a retirar: el WRMSSE pasa 1.132 en las semanas 1 y 3, pero no en dos seguidas |

El modelo se gana su lugar en todas las semanas que se pudieron medir: le gana a la regla en el total, en las 20 semanas normales y en las 4 servidas, y cubre la comida de las semanas SNAP mejor que ella. El criterio deja escrito qué lo sacaría de ahí, y que lo primero ante un cambio de demanda es reentrenar, no apagarlo.
