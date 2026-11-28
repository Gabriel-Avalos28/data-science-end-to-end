# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Lo primero es saber **quién te va a escuchar y qué le interesa**, porque cada grupo espera algo distinto:
- **Los ejecutivos** quieren el impacto en el negocio: cuánto se gana o se ahorra (el retorno de la inversión) y qué hay que hacer.
- **Los equipos de producto o marketing** quieren saber qué pasa con los clientes y con el producto.
- **Los equipos técnicos** sí quieren el método, qué tan bien funciona el modelo y los problemas técnicos.

Con la jerga técnica, el artículo dice que hay que **evitarla**. Los detalles técnicos se explican claros y simples, y si hace falta se usan comparaciones o analogías. También recomienda mostrar solo las métricas que afectan la decisión (no todas), usar gráficos en vez de tablas de números, y explicar el método "sin jerga" y en pocas palabras, para que entiendan la lógica sin perderse. Si alguien quiere más detalle técnico, se le deja aparte, en un anexo técnico, y no en la presentación principal.

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

Les da un lugar importante, dentro de la idea de **ser transparente**: dice que la transparencia genera confianza. Hay que decir **de entrada** qué supuestos y qué limitaciones tiene el análisis, y **qué tan seguro** estás de las predicciones o conclusiones. También hay que explicar qué tan bien funcionó el modelo y qué significa eso para el negocio.

El artículo además dice que hay que estar listo para la pregunta "¿qué tan seguro estás?", y que es útil mostrar escenarios (el mejor caso y el peor caso) para que quien decide vea qué podría pasar según lo que elija. En el Ejercicio 2 lo apliqué así: el costo de 40 dólares por fraude es un supuesto, y mostré qué pasa si fuera la mitad.

## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

**A un científico de datos:** "Entrené un bosque aleatorio que predice las unidades vendidas por producto, tienda y día; lo validé por fecha con un costo de stock que cuenta 3 veces una unidad faltante, y lo vigilo con el costo semanal y con el PSI del precio y de la categoría." 

**A quien paga:** "Cada noche el sistema le dice a cada tienda cuántas unidades de cada producto va a vender mañana, para que pida lo justo y no se quede sin productos; y si empieza a fallar, nos enteramos al día siguiente."

Lo que cambia es **qué le importa a cada uno**. Al científico de datos le importa **cómo** lo hice (el modelo, la métrica, la validación). A quien paga le importa **para qué sirve** y qué gana o pierde el negocio, sin nombres de algoritmos ni de métricas.

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

Antes de calcular, pensé decirle **qué parte de los pasajeros paga bastante más de lo que vio en la app**, porque eso le importa a una gerente de operaciones: pasajeros molestos y reclamos. "MAE" no le dice nada, y "4.29 dólares de error promedio" no le dice si el error es a favor o en contra del pasajero. El resumen salió así:

| Semana | Viajes | MAE | Pagan más de 20% sobre lo estimado | Diferencia promedio (dólares) |
|---|---|---|---|---|
| 02/11 | 291 | 1.179 | 2.7% | +0.16 |
| 09/11 | 318 | 1.340 | 6.0% | −0.07 |
| 16/11 | 308 | 4.292 | **47.1%** | **+4.23** |
| 23/11 | 239 | 4.304 | **46.4%** | **+4.19** |

Le diría: **"casi la mitad de los pasajeros (47%) paga más de 20% sobre lo que le mostró la app"**, y que en promedio pagan **4 dólares más** por viaje.

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

| Qué cambia | Gráfico técnico | Gráfico ejecutivo |
|---|---|---|
| **La métrica** | El MAE, en dólares por viaje | El porcentaje de pasajeros que pagó más de 20% sobre lo estimado |
| **El título** | Dice qué se mide: "MAE por semana y tipo de tarifa" | Dice la conclusión: "Desde el 16 de noviembre, casi la mitad de los pasajeros paga más de 20% sobre la tarifa que le mostró la app" |
| **Cantidad de series** | Dos (taxímetro y tarifa fija), más una línea de referencia (MAE en prueba, 1.17) | Una sola |
| **Colores** | Azul y naranja para las dos series, y gris punteado para la referencia | Gris para las semanas normales y naranja para las dos semanas del problema |
| **Números** | Se leen en el eje vertical | Cada barra lleva su porcentaje encima, y no hay eje vertical |
| **Leyenda** | Sí, para distinguir las series y la referencia | No hace falta |
| **Detalle** | Separa por tipo de tarifa, para buscar la causa | No separa: muestra el efecto en los pasajeros |

Los dos gráficos usan los mismos 1156 viajes. El técnico sirve para **entender por qué** pasó (el error está todo en los viajes con taxímetro). El ejecutivo sirve para **ver qué pasó** y decidir.

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

**Desde el 16 de noviembre, el error de la versión 1 se multiplicó por 3.7, y todo viene de los viajes con taxímetro**

![Gráfico técnico](./starter/ejercicio1/grafico_tecnico.png)

- **Qué se midió:** el MAE por semana de los 1156 viajes de noviembre, uniendo cada predicción con la tarifa cobrada, separado por tipo de tarifa.
- **Resultado:** con taxímetro, el MAE pasó de 1.30 a 4.75; con tarifa fija se quedó entre 0.22 y 0.44 todo el mes.
- **Conclusión:** se cobra en promedio 4.23 dólares (cerca de 19%) más de lo estimado, con los mismos viajes. Es deriva conceptual (un aumento del taxímetro), no de datos.
- **Limitación:** son solo 4 semanas y una versión, y la causa es una deducción: falta confirmar el aumento con la ciudad.

**Diapositiva ejecutiva** (para la gerente de operaciones):

**Desde el 16 de noviembre, casi la mitad de los pasajeros paga más de 20% sobre la tarifa que le mostró la app**

![Gráfico ejecutivo](./starter/ejercicio1/grafico_ejecutivo.png)

- **Qué pasó:** la app sigue mostrando los precios de antes, y desde el 16 de noviembre los viajes con taxímetro cuestan más.
- **Qué cuesta:** en promedio, cada pasajero paga 4 dólares más de lo que le prometimos; eso trae reclamos y pasajeros que dejan de confiar en el precio.
- **Qué recomendamos:** actualizar el cálculo de la tarifa con los precios nuevos esta misma semana.
- **Qué necesitamos de usted:** que nos confirme si la ciudad subió la tarifa y desde qué fecha.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

La oración fue:

> La semana del 2026-11-16, el fraude que no detectamos y las revisiones costaron 2359 dolares, 2.7 veces una semana normal.

Una semana normal cuesta 867 dólares, y un mes así cuesta 5,968 dólares más que un mes normal. `comprobar.py` da los cinco pasos en `OK`.

Para que la gerente pueda **decidir algo**, a la oración le falta:
- **Qué hacer:** una recomendación concreta.
- **Por qué pasó:** la causa, aunque sea probable.
- **Cuánto cuesta arreglarlo:** comparado con lo que se pierde.
- **Qué necesitamos de ella:** una aprobación, tiempo o personas.
- **Qué pasa si no se hace nada:** los 5,968 dólares de más al mes.

Además, "la semana del 2026-11-16" se lee raro; es mejor "la semana del 16 de noviembre".

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

La semana del 16 de noviembre, el sistema de fraude dejó pasar 55 de 76 fraudes, y eso nos costó 2,359 dólares, casi tres veces una semana normal (867 dólares). Si sigue así, perdemos unos 6,000 dólares más por mes. Recomendamos volver a entrenar el modelo con los fraudes nuevos y, mientras tanto, mandar a revisión más pagos, bajando el límite que usamos para decidir. Necesitamos que apruebe dos días del equipo de datos y que el equipo de revisión reciba más pagos para revisar durante unas semanas. El riesgo que queda es que los fraudes se confirman hasta 3 semanas después, así que las semanas del 23 en adelante podrían estar igual de mal y todavía no lo sabemos.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

En el **técnico**, con el detalle: de dónde salió (Semana 11), que es un supuesto y cómo cambia el resultado si cambia. En el ejecutivo lo diría en una línea corta, como "estimado con un costo promedio de 40 dólares por fraude", para que se sepa que es un estimado sin llenar el mensaje de detalles.

Si el costo real fuera la mitad (20 dólares), recalculé:
- **La semana del 16** costaría 1,259 dólares en vez de 2,359.
- **Una semana normal** costaría 507 dólares en vez de 867.
- **Un mes así** costaría 3,008 dólares más que uno normal, en vez de 5,968.
- **La comparación** sigue en **2.5 veces** una semana normal.

**La recomendación no cambia**: el modelo sigue detectando muchos menos fraudes que antes, y eso sigue costando más del doble. Lo que cambia es la urgencia y cuánto vale la pena gastar en arreglarlo. Si el arreglo costara más de 3,000 dólares al mes, con el costo a la mitad ya no convendría tanto.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

Las dos diapositivas están en [`psets/proyecto/docs/resultados_tecnico.pdf`](../../psets/proyecto/docs/resultados_tecnico.pdf) y [`psets/proyecto/docs/resultados_ejecutivo.pdf`](../../psets/proyecto/docs/resultados_ejecutivo.pdf). Las genera [`docs/diapositivas.py`](../../psets/proyecto/docs/diapositivas.py) con los números de la prueba de 2016.

Usé **las ventas que se pierden por falta de producto, en dólares por día**: unos **82 mil dólares** si las tiendas piden lo que dice el modelo, contra **67 mil** si piden el promedio de cada producto. Son **unos 15 mil dólares diarios más**. Ese número no aparece en la técnica, que habla de costo de stock y MAE.

Salió de los días de prueba de 2016. Para cada día-producto tomé las unidades que faltarían (lo que se vendió de verdad menos lo que se pidió, cuando es positivo) y las multipliqué por el precio de ese día. Después saqué el promedio por día y lo multipliqué por 100, porque la muestra es el 1% de la cadena. Supone que cada tienda pide exactamente lo que dice el modelo, y lo dice la nota al pie.

Al preparar las diapositivas encontré algo importante: **pedir el promedio de cada producto le gana a mi modelo** (costo de stock 2.47 contra 3.05). En las semanas anteriores solo lo había comparado con "siempre 0". Por eso las dos diapositivas dicen que todavía no conviene usarlo para pedir.

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

Dejé en las dos que **el modelo se queda corto con los productos que más se venden**, porque no sabe cuánto vende normalmente cada producto (no usa `ITEM_ID`).

- **En la técnica**, con números y el nombre de la feature: "No usa ITEM_ID: en los días con 20 o más unidades estima 8.1 cuando se venden 31.7."
- **En la ejecutiva**, sin términos técnicos y en una proporción fácil de imaginar: "Se queda corto con los productos que más se venden (pide cerca de 1 de cada 4 unidades)."

Es la misma limitación y el mismo dato (8.1 de 31.7 es cerca de la cuarta parte), contado para cada audiencia. En la ejecutiva también agregué otra limitación en palabras simples: que no sabe de promociones nuevas ni de la competencia, y que si la gente empieza a comprar más, lo vemos recién al día siguiente.

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

Apagaría el modelo (o dejaría de usarlo para los pedidos) en cualquiera de estos casos:
- **El costo de stock semanal pasa 1.5 veces el de la prueba** (más de 4.57) **dos semanas seguidas**, o sea, faltan productos en las tiendas mucho más de lo normal.
- **El modelo pierde contra el método simple** de pedir el promedio de cada producto. Esto **ya pasa hoy** (3.05 contra 2.47 en la prueba), así que, siendo honesto, todavía no debería usarse para pedir: debería seguir en prueba hasta tener una versión mejor.
- **El servicio falla**: el lote de la noche no termina, o deja menos de las 30,490 series.

Al apagarlo, las tiendas vuelven a pedir con el promedio de cada producto, que ya sabemos que funciona razonablemente.

Tendrían que enterarse:
- **Los encargados de compras y de cada tienda**, porque son los que piden con estos números y tienen que saber que vuelven al método anterior.
- **La gerencia que decidió usar el modelo.**
- **El equipo de datos**, que tiene que arreglarlo o reentrenarlo.

Y la decisión debería quedar escrita: en el registro de MLflow (quitando el alias `produccion` y dejando una etiqueta con el motivo) y en `docs/despliegue.md`.
