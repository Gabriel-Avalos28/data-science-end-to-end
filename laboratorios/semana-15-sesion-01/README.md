# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

El artículo divide la vida de un modelo en **cinco fases**:

1. **Desarrollo y entrenamiento:** diseñar el modelo, juntar los datos, entrenarlo y validarlo. Pide datos diversos para no meter sesgos desde el principio.
2. **Evaluación y prueba:** medir el desempeño, auditar los sesgos y comprobar que se pueda explicar lo que predice (SHAP, LIME).
3. **Despliegue y monitoreo:** ponerlo a funcionar, vigilarlo en tiempo real y tener controles de gobierno: versiones, documentación y una persona que supervise (*human-in-the-loop*).
4. **Mantenimiento y mejora continua:** reentrenarlo, detectar la deriva y actualizarlo cuando cambian las normas.
5. **Retiro (*decommissioning*):** sacarlo de producción, decidir qué pasa con los datos y dejar todo listo para una auditoría.

**Cuándo retirarlo:** el artículo dice solo una cosa: hay que retirarlo, de forma ética, **cuando queda obsoleto o deja de cumplir las normas**. No da umbrales, métricas ni plazos.

**Qué hacer al retirarlo:** tres prácticas:
- **Documentar por qué** se retira.
- **Cumplir las reglas de retención y borrado de datos** (como GDPR o CCPA): qué se guarda, cuánto tiempo y qué se borra.
- **Guardar los registros** para poder demostrar en una auditoría que el modelo se gobernó bien. El ejemplo es una empresa de telecomunicaciones que retira un chatbot y archiva de forma segura las conversaciones y los registros.

El artículo no habla de con qué se reemplaza el modelo ni de quién tiene que aprobar el retiro.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

**No alcanza.** "Obsoleto" no dice cuánto peor tiene que estar, medido con qué ni durante cuánto tiempo. Un lunes cualquiera tengo números: el WRMSSE y el sesgo de la semana pasada, el PSI del lote, la latencia. Pero "obsoleto" no me dice si un WRMSSE de 0.90 ya lo es o si fue una semana con un feriado. Si cada uno lo decide mirando los números ese día, dos personas deciden distinto, y la decisión termina dependiendo de quién la mire.

Para decidir hace falta escribirlo **antes**, como en los ejercicios:
- **Qué métrica** se mira: en mi proyecto, el WRMSSE semanal y el sesgo, con las ventas reales de la semana.
- **Qué umbral:** por ejemplo, 1.5 veces el de prueba (0.7546).
- **Cuántos períodos seguidos:** por ejemplo, 2 semanas, para no apagarlo por una semana rara.
- **Qué se hace en cada caso:** revisar, ajustar o retirar.
- **Contra qué se compara**, porque apagarlo solo tiene sentido si lo que lo reemplaza es mejor. En mi proyecto, la regla de negocio de hoy: pedir las ventas de las últimas 4 semanas divididas para 4.
- **Quién decide** y a quién se avisa.

Además, "deja de cumplir una norma" en mi proyecto no aplica tal cual (no hay una ley sobre pronósticos de ventas), pero sí hay un riesgo ético: si el punto de reorden se queda corto en la comida de las semanas SNAP, perjudica a familias de bajos ingresos. Eso tampoco lo cubre el artículo. Eso está en `docs/criterio_retirada.md`.

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

**Mi respuesta de entonces:** lo apagaría si el error semanal pasa 1.5 veces el de la prueba dos semanas seguidas, si el modelo pierde contra la regla de negocio con que la tienda pide hoy (las ventas de 4 semanas divididas para 4) o si falla el lote del lunes. Se tienen que enterar los encargados de compras y de cada tienda, la gerencia que decidió usarlo y el equipo de datos.

**Lo que cambió hoy:**
- **El modelo cambió:** el proyecto ahora sirve el champion del PSet 3 del grupo, un LightGBM que pronostica la demanda semanal de 3,000 series (WRMSSE de prueba 0.7546 contra 0.8157 de la regla). El criterio se escribe sobre sus métricas: WRMSSE, sesgo y la cobertura del punto de reorden.
- **No todo es apagar.** Ahora separo tres respuestas: revisar (una semana sobre 1.25 veces la referencia, o un sesgo de más de 10%), ajustar (lo mismo 2 semanas seguidas) y retirar (2 semanas seguidas sobre 1.5 veces, o 4 semanas seguidas perdiendo contra la regla).
- **Un lote fallido no apaga la versión:** esa semana se pide con la regla, y la versión sigue.
- **Agregué una condición por grupo:** la comida en las semanas SNAP de cada estado, con la cobertura del punto de reorden. Si cae bajo 0.90 dos semanas SNAP seguidas, la respuesta es **ajustar el grupo, no apagar**, porque la regla cubre todavía peor a ese grupo (0.896 en Wisconsin la semana del 9 de mayo).
- **Quién decide:** retirar lo decide la gerencia de operaciones con la propuesta del equipo de datos, no yo solo. Y si el problema es un grupo, también se enteran los gerentes de las tiendas de ese estado.

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

El script dice **ajustar** en la semana del 16 (el MAE, 4.29, pasa el umbral de 1.5 × 1.17 = 1.755) y **retirar** recién en la del 23, cuando se cumplen 2 semanas seguidas con 25% o más de pasajeros que pagan de más (47.1% y 46.4%).

| Semana | Viajes | MAE | Pagan más de 20% | Ajustar | Retirar | Decisión |
|---|---|---|---|---|---|---|
| 02/11 | 291 | 1.179 | 2.7% | No | No | mantener |
| 09/11 | 318 | 1.340 | 6.0% | No | No | mantener |
| 16/11 | 308 | 4.292 | 47.1% | Sí | No | **ajustar** |
| 23/11 | 239 | 4.304 | 46.4% | Sí | Sí | **retirar** |

**Yo esperaría a la siguiente semana, pero empezando a ajustar ya en la del 16.**

- **Si lo apago la misma semana**, pierdo la posibilidad de saber si fue algo pasajero: una semana con un evento, un error en los datos de lo cobrado o un problema de unas pocas zonas. Me arriesgo a apagarlo por nada, y a que la app quede sin precio estimado o con uno peor mientras tanto. También pierdo confianza en el criterio: si se apaga por una semana, la próxima vez nadie respeta el "2 semanas seguidas".
- **Si espero a la siguiente**, pierdo una semana más de pasajeros que pagan de más: unos 240 a 300 viajes, casi la mitad pagando 4 dólares más que lo que vieron en la app. Eso son reclamos y pasajeros que dejan de confiar en el precio.

En este caso, 47% no es una semana rara: es 10 veces el 4.4% de antes. Por eso el ajuste (reentrenar con las tarifas nuevas, o subir 19% las tarifas con taxímetro) debería empezar el mismo 16, y la segunda semana confirma si hay que apagarlo. Lo que no haría es cambiar el criterio sobre la marcha porque el número asusta: si 2 semanas es mucho, se cambia en el criterio escrito, para la próxima vez.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

**No vale igual para todas.** Antes de correrlo esperaba que estuviera peor una zona con viajes cortos o con mucho tráfico, donde una diferencia de pocos dólares ya es más de 20%, y que el aeropuerto estuviera mejor, por la tarifa fija.

El script dio **Harlem**: antes del 16 de noviembre, **10.3%** de sus pasajeros (4 de 39 viajes) pagó más de 20% sobre lo estimado, **2.3 veces** el 4.4% del total. Es la única zona con al menos 30 viajes y más del doble del total.

| Zona de origen | Viajes | Pagan más de 20% | Diferencia promedio (dólares) |
|---|---|---|---|
| **Harlem** | **39** | **10.3%** | **+0.71** |
| Upper East Side | 73 | 6.8% | −0.10 |
| Upper West Side | 65 | 6.2% | +0.46 |
| Midtown | 195 | 5.1% | +0.03 |
| Brooklyn | 65 | 3.1% | −0.17 |
| Lower Manhattan | 83 | 2.4% | +0.10 |
| JFK Airport | 42 | 0% | −0.23 |
| Queens | 47 | 0% | −0.40 |

Harlem además es la zona donde el modelo **subestima** más en promedio (+0.71 dólares por viaje). JFK está mejor, como esperaba: el 81% de sus viajes tienen tarifa fija. Queens también sale bien, pero ahí el modelo cobra de más en promedio (−0.40), que el pasajero no siente como sorpresa.

Esto importa porque el total escondía que **un barrio pagaba de más el doble de seguido que el resto**, y no es cualquier barrio. Con 39 viajes es poco para estar seguro, pero justo por eso el criterio dice **revisar**, no apagar.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

El día que dice `retirar` el modelo **deja de mostrar precios**, y tiene que pasar esto:

1. **Avisar y decidir:** el equipo de datos avisa a la gerente de operaciones, que confirma el retiro (con la tabla del script como evidencia).
2. **Cambiar a lo que lo reemplaza:** la app deja de usar la versión 1. En el registro se le quita el alias de producción y se deja una etiqueta con el motivo ("deriva conceptual: aumento del taxímetro desde el 16/11").
3. **Seguir midiendo:** se sigue registrando lo cobrado, para entrenar y probar la versión nueva con tarifas de después del 16.
4. **Dejar escrito** por qué se retiró, cuándo y qué tiene que cumplir la versión nueva para volver: un MAE de vuelta cerca de 1.17 y menos de 25% de pasajeros pagando de más, en semanas posteriores al aumento.

**Lo que ve el pasajero** depende de qué reemplaza al modelo, y eso tiene que estar decidido antes:
- **Una tarifa calculada con la regla del taxímetro** (banderazo + precio por km y por minuto con la tarifa nueva) para los viajes con taxímetro, y la tarifa fija de 70 dólares para los viajes aeropuerto–Manhattan, que no cambiaron.
- Si no hay regla, **un rango** ("entre 25 y 32 dólares") o la frase "tarifa según taxímetro" en vez de un precio exacto.

Lo que **no** debería ver es el mismo precio de antes, que ya sabemos que le cobra de menos a casi la mitad. Para el pasajero, ver un rango es menos cómodo que un número, pero es honesto: es mejor que le prometamos un precio que no vamos a cumplir.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

`comprobar.py` da los 5 pasos en `OK`. Al 14 de diciembre:

| Semana | Fraudes | Recall | Costo (dólares) | Madura | Ajustar | Retirar | Decisión |
|---|---|---|---|---|---|---|---|
| 02/11 | 73 | 0.767 | 827 | Sí | No | No | mantener |
| 09/11 | 72 | 0.736 | 907 | Sí | No | No | mantener |
| 16/11 | 76 | 0.276 | 2,359 | Sí | Sí | No | **ajustar** |
| 23/11 | 66 | 0.394 | 1,717 | **No** | Sí | No | **esperar** |

La semana del 23 dio **esperar**. Su recall (0.394) está calculado, pero **no es el definitivo**: un fraude puede tardar hasta 21 días en confirmarse como contracargo. Esa semana termina el domingo 29 de noviembre, y 29 + 21 = 20 de diciembre. Al 14 de diciembre, los pagos de esa semana todavía pueden recibir contracargos. Los fraudes que no llegaron aún cuentan hoy como pagos legítimos, así que el recall y el costo que vemos son **provisorios**: pueden cambiar mucho cuando lleguen los que faltan.

Juzgarla hoy sería decidir con un número que sabemos que está incompleto. Y no se puede saber de antemano hacia dónde va a moverse.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

Salieron las **tarjetas extranjeras**. Antes del 16 de noviembre, entre los pagos legítimos (los que no eran fraude):

| Origen | Pagos legítimos | Mandados a revisión | Tasa de falsas alarmas |
|---|---|---|---|
| **Extranjera** | 244 | 24 | **9.8%** |
| Nacional | 2,588 | 74 | 2.9% |
| **Total** | 2,832 | 98 | **3.5%** |

En la unidad de quien paga: **de cada 100 compras legítimas con tarjeta extranjera, el sistema manda a revisión unas 10**. En el total son **3 o 4 de cada 100**, y con tarjeta nacional, 3. Es decir, un cliente extranjero que no hizo nada malo tiene **casi 3 veces más probabilidad** de que le frenen la compra (2.8 veces la tasa del total, y 3.4 veces la de una tarjeta nacional).

Y no es porque el modelo detecte mejor el fraude de ese grupo: el recall con tarjeta extranjera fue 0.73 y con nacional 0.75, casi igual. Al grupo extranjero lo molestamos más sin atrapar más fraude.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

**Ajustar, no retirar ni seguir igual.**

- **No retirar:** el problema no es que el modelo no sirva. En esas semanas detectaba 3 de cada 4 fraudes. Si se apaga, todos pierden, también los clientes extranjeros, que tienen un poco más de fraude (5.8% de sus pagos contra 4.8% de las nacionales).
- **No seguir igual:** que el total funcione no justifica que un grupo cargue con el triple de revisiones. Para ese cliente, que le frenen una compra legítima es una molestia real: la compra se demora o se cae, y puede que no vuelva. Además, si el origen de la tarjeta se parece a la nacionalidad, puede ser un trato desigual por origen.
- **Ajustar:** por ejemplo, revisar con un umbral de decisión distinto para las tarjetas extranjeras, o reentrenar con más pagos extranjeros legítimos para que el modelo los distinga mejor. El objetivo es bajar sus falsas alarmas cerca del 3.5% sin perder recall. Y esto se hace aparte del ajuste por la caída del recall de la semana del 16.

**Quién decide:** no lo decide solo el equipo de datos, porque es un cambio en cuánto fraude se acepta contra a quién se molesta. Tienen que decidirlo **la gerente del área de fraude o de pagos** (que es dueña del riesgo) junto con **el área legal o de cumplimiento** (por el posible trato desigual), con la propuesta del equipo de datos.

**Qué necesita saber:**
- Cuántos clientes extranjeros se ven afectados por semana y qué les pasa cuando se los revisa: si la compra se cae o solo se demora.
- Cuánto cuesta cada opción en dólares: más fraudes que se escapan contra menos revisiones (40 contra 3 dólares por caso, los mismos costos de la Semana 14).
- Que el recall de ese grupo es igual al del total, así que el exceso de revisiones no compra más detección.
- Que son solo 244 pagos legítimos (apenas por encima del mínimo de 200), así que conviene confirmarlo con más semanas antes de un cambio grande.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

Al 21 de diciembre, la semana del 23 ya es **madura** (21 días después del domingo 29 de noviembre es el 20 de diciembre), y cambia todo:

| Semana del 23/11 | Al 14 de diciembre | Al 21 de diciembre |
|---|---|---|
| Fraudes confirmados | 66 | **82** |
| Recall | 0.394 | 0.402 |
| Costo (dólares) | 1,717 | **2,056** |
| Madura | No | Sí |
| Decisión | esperar | **retirar** |

En esa semana llegaron **16 contracargos más**. Con ellos, el costo pasó de 1,717 a 2,056 dólares: más del doble de una semana normal (2 × 867 = 1,734). Como la semana del 16 también costó más del doble (2,359), se cumplen **2 semanas seguidas con daño**, y el script dice **retirar**.

La semana de espera cambió la decisión porque **cambió la verdad, no el modelo**. Al 14 de diciembre faltaban fraudes por confirmar, y esa semana parecía menos cara de lo que era: 1,717 estaba justo por debajo del umbral de 1,734. Si la hubiera juzgado ese día, habría dicho "no hay 2 semanas seguidas, no se retira", y me habría equivocado. Esto muestra por qué hay que esperar a que la semana madure: con verdad incompleta, el costo siempre se ve más bajo de lo que es. También muestra lo que cuesta esperar: una semana más con un modelo que dejaba pasar 6 de cada 10 fraudes.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

El criterio está en [`psets/proyecto/docs/criterio_retirada.md`](../../psets/proyecto/docs/criterio_retirada.md), y lo aplica [`monitoreo/criterio_retirada.py`](../../psets/proyecto/monitoreo/criterio_retirada.py) (`python -m monitoreo.criterio_retirada`), con 6 pruebas en `monitoreo/test_criterio_retirada.py`. `pytest psets/proyecto` da `39 passed`. Tiene 8 condiciones con su respuesta, su métrica, su umbral, sus semanas seguidas y su riesgo. La referencia es el WRMSSE de prueba de la versión 1, **0.7546**, y los umbrales salen de las 20 semanas normales de la validación temporal (entre 0.82 y 1.02 veces la referencia, sesgo entre −7.8% y +5.2%).

Con los datos del monitoreo **no se cumple ninguna**:

1. **Las 4 semanas servidas** (los lotes del 25 de abril al 16 de mayo de 2016, pasados por el servicio y unidos con las ventas reales): WRMSSE entre 0.80 y 0.88 veces la referencia, sesgo entre −1.6% y −3.5%, y el modelo le gana a la regla las 4 semanas. Decisión: mantener las 4.
2. **La deriva:** ningún lote alertó (el último dio PSI de 0.083 en el precio, contra un umbral de 0.135).
3. **El sistema:** 0 errores de servidor y 0 series sin pronóstico; los 5 errores 422 fueron los lotes mal formados a propósito.
4. **El grupo:** la cobertura más baja de la comida en una semana SNAP fue 0.929 (Wisconsin, 9 de mayo), sobre el umbral de 0.90.

Con los escenarios de deriva de la Semana 14 sí se cumplen: con +10% de demanda el sesgo pasa 10% desde la primera semana y el criterio dice **revisar** y luego **ajustar**; con +30%, además el WRMSSE pasa 1.25 veces la referencia todas las semanas (**ajustar** desde la segunda). No llega a retirar: pasa 1.5 veces en las semanas 1 y 3, pero no en dos seguidas. Las derivas de datos (promociones, más comida) solo disparan la alerta del PSI, que es **revisar**.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

En **la comida (`FOODS`) en las semanas SNAP de cada estado**, y hoy sobre todo en **Wisconsin**.

SNAP es la ayuda de alimentos para familias de bajos ingresos, que la reciben en días fijos de cada mes y la gastan en comida. Si el punto de reorden se queda corto en esas semanas, el estante vacío lo encuentra una familia que **tiene esos días para comprar**, que muchas veces no puede ir a otra tienda y que no tiene a quién reclamarle, porque no sabe que el problema fue un pronóstico. La métrica del proyecto (WRMSSE, `exceso_usd`) cuenta igual un faltante de comida en una semana SNAP que uno de un adorno, así que el grupo necesita su propia métrica.

Mido la **cobertura**: la parte de las series en que lo vendido en la semana no pasó el punto de reorden (el objetivo es 0.95). En las 4 semanas servidas:

| Estado | Comida, semana SNAP | Comida, otra semana | Hogar y hobbies |
|---|---|---|---|
| CA | 0.957 | 0.951 | 0.952 |
| TX | 0.952 | 0.962 | 0.943 |
| **WI** | **0.932** | 0.949 | 0.959 |

En Wisconsin, la comida de las semanas SNAP es el grupo con la cobertura más baja: el punto de reorden cubre la semana en 93 de cada 100 series, contra 95 o 96 de los otros estados en esas mismas semanas. La semana del 9 de mayo baja a 0.929. Todavía está sobre el umbral de 0.90, así que la condición no se cumple, pero es el grupo a mirar. El modelo tiene `n_dias_snap` y `store_id` por separado, y los cuantiles del punto de reorden se calibran por departamento, no por estado: no aprendió que en Wisconsin la comida sube más en esas semanas.

**¿Por qué ese y no otro?** Hogar y hobbies en Texas también queda bajo el objetivo (0.943), pero ahí un faltante significa que alguien no compra un adorno o un artículo de limpieza esa semana; lo puede comprar la siguiente. En la comida de las semanas SNAP, el que no encuentra el producto es alguien que tiene esos días para comprar con su beneficio.

Lo más importante: **apagar el modelo no protege a este grupo**. La regla cubre todavía menos ahí (0.918 en las 4 semanas, y 0.896 la semana del 9 de mayo). Por eso la respuesta para este grupo es **ajustar**: mientras tanto, subir el cuantil del punto de reorden de la comida de ese estado en sus semanas SNAP, y en la versión siguiente agregar una feature que cruce el estado con SNAP y el departamento, y calibrar los cuantiles también por estado.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II, para cerrar el PSet 4. Revisa la tabla de entregables de [`psets/pset-04/README.md`](../../psets/pset-04/README.md) y anota qué pieza de tu proyecto falta o no corre todavía.

Revisé las 8 piezas de la tabla de entregables: **todas existen en el proyecto y corren**. `pytest psets/proyecto` da `39 passed`.

| Pieza | Dónde está |
|---|---|
| Patrón de despliegue | `docs/despliegue.md`: lote semanal, 3,000 series en 3.5 s |
| Pruebas del pipeline en GitHub Actions | `modelado/test_pipeline_proyecto.py` y `.github/workflows/pruebas.yml` |
| Servicio de predicción | `servicio/` (`api.py`, `test_api.py`, `Dockerfile`, `requirements.txt`, `exportar_modelo.py`) |
| Modelo registrado y versionado | `m5-forecast-modelo` en MLflow, versión 1 con el alias `champion`, que reproduce la corrida `99727a2e225644c2a3c778adc6b1bfa4` del PSet 3 (`docs/despliegue.md` y `docs/decision_modelo.md`) |
| Métricas del servicio | `GET /metricas` y `docs/monitoreo.md` |
| Deriva y alerta | `monitoreo/deriva_proyecto.py` y `GET /deriva` |
| Diapositivas técnica y ejecutiva | `docs/resultados_tecnico.pdf` y `docs/resultados_ejecutivo.pdf` |
| Criterio de retirada | `docs/criterio_retirada.md` y `monitoreo/criterio_retirada.py` |
