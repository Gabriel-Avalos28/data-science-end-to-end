# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

La diferencia está en **qué cambia**:

- **Deriva de datos:** cambian **los datos que entran** al modelo, pero la relación entre esos datos y lo que se quiere predecir sigue igual. Puede pasar porque cambian las fuentes de datos, la forma de recolectarlos o simplemente cómo se reparten con el tiempo. Uno de los ejemplos del artículo: un modelo entrenado con las ventas de la temporada navideña que después se usa en el resto del año, cuando la gente compra distinto. Otro: una empresa que se expande a una región nueva y empieza a recibir datos de un mercado que el modelo nunca vio.
- **Deriva conceptual:** cambia **la relación entre los datos de entrada y lo que hay que predecir**, aunque los datos se vean iguales. El ejemplo que más me gustó: un modelo que predice si alguien va a dejar de pagar un préstamo según su puntaje de crédito; si cambia la economía, el mismo puntaje ya no significa el mismo riesgo. Otro: una campaña de marketing nueva cambia cómo se comportan los clientes, y el modelo que predecía quién se iba a ir deja de acertar.

En el laboratorio es lo mismo: el feriado con más viajes al aeropuerto es deriva de datos, y el aumento del taxímetro es deriva conceptual.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Porque las empresas toman decisiones con lo que dice el modelo, y el modelo tiene que **seguir acertando con el tiempo**, no solo el día que se entrenó. El artículo da tres razones:
- **Mejor desempeño:** si detectas la deriva a tiempo, puedes corregir el modelo antes de que haga daño.
- **Evitar sesgos:** con la deriva, el modelo puede empezar a perjudicar a ciertos grupos sin que nadie lo note.
- **Cumplir con las reglas:** en salud o finanzas, vigilar la deriva es obligatorio.

Mirar solo el desempeño no alcanza, y lo vi en este laboratorio. Para medir el desempeño necesito la respuesta real, que llega tarde. Además, el error solo me dice *que* algo anda mal, no *qué* cambió. Vigilar los datos que entran me avisa antes y me ayuda a encontrar la causa. Y al revés: la deriva conceptual solo se ve en el desempeño, porque los datos que entran no cambian. El artículo también lo dice: la deriva conceptual se detecta sobre todo mirando las métricas del modelo, comparando sus predicciones con las de modelos anteriores y mirando qué tan seguro está el modelo de lo que predice. Por eso hacen falta las dos cosas.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió **cuánto se cobra por el mismo viaje**, no los viajes. Desde el 16 de noviembre se cobra más o menos un **19% más**: la tarifa cobrada dividida por la estimada pasó de 1.00 a 1.19. Las zonas, las distancias y los pasajeros siguen igual. Es como si la ciudad hubiera subido la tarifa del taxímetro: es una **deriva conceptual**.

**No lo hubiera detectado mirando solo los viajes que llegan**, porque los viajes son iguales a los de octubre. Tampoco mirando lo que predice el modelo, porque para los mismos viajes predice lo mismo. Solo se ve al comparar lo que predijo con lo que se cobró de verdad, que es lo que hizo `desempeno.py` la sesión pasada (el MAE pasó de 1.18 a 4.29).

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Antes de medir esperaba un PSI **cerca de 0 pero no exactamente 0**, algo como 0.05. Aunque nada cambie, 300 viajes elegidos al azar nunca se reparten exactamente igual que los de entrenamiento.

Después de medir 200 semanas normales:

| | PSI de distancia | PSI de zona |
|---|---|---|
| Promedio | 0.0497 | 0.0354 |
| 95% de las semanas por debajo de | 0.0923 | 0.0795 |
| **Máximo** | **0.1214** | **0.1091** |

O sea, solo por azar, una semana normal puede llegar a un PSI de 0.12.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

**Semana de feriado:** esperaba que el PSI subiera, porque llegan más viajes al aeropuerto, que son más largos y salen de otra zona. Del MAE esperaba que no cambiara mucho, porque el modelo ya conoce esos viajes. Salió así: con el aeropuerto ×4, el PSI de distancia fue 0.2211 y el de zona 0.1965, unas cuatro veces una semana normal. El MAE **bajó** a 1.0441.

**Semana del aumento:** esperaba lo contrario. El PSI no se mueve, porque los viajes son los mismos, y el MAE sube mucho, porque el modelo sigue cobrando el precio viejo. Salió así: el PSI quedó igual que una semana normal (0.0456 y 0.0426), pero el MAE subió de 1.19 a **4.05** con un aumento de 20%. Con 5% ya sube a 1.53, y con 10% a 2.25.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

**No, el modelo no empeoró. Mejoró:** con peso 8 el MAE bajó a 0.9440, contra 1.19 en una semana normal. El PSI subió mucho (0.5422 de distancia y 0.4193 de zona) porque llegan otros viajes, pero el modelo ya conocía esos viajes. Los viajes entre el aeropuerto y Manhattan tienen **tarifa fija** de 70 dólares, el modelo tiene la feature `es_tarifa_fija` y aprendió esa regla al entrenar. Son los viajes más fáciles de predecir. Por eso, cuantos más viajes al aeropuerto, menos se equivoca en promedio. Un PSI alto dice que **llegan datos distintos**, no que el modelo esté fallando.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

Elegiría **0.15**. Lo justifico con dos números:
- **0.1214:** el PSI más alto en 200 semanas normales. Con 0.15 por encima, ninguna semana normal da alarma (0% de falsas alarmas).
- **0.2211:** el PSI promedio de distancia en una semana de feriado con el aeropuerto ×4. Con 0.15 por debajo, detecta el 97.5% de esas semanas.

Con 0.10 detectaría el 100%, pero daría falsas alarmas en el 4% de las semanas normales. Con 0.20 ya no hay falsas alarmas, pero solo detecta el 71.5%. 0.15 es el mejor equilibrio.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 (promedio 1.1639) |
| Feriado, aeropuerto ×4 | 0.2211 | 0.1965 | 1.0441 |
| Aumento de 20% | 0.0456 | 0.0426 | 4.0505 |

El feriado y el aumento son promedios de 10 semanas. El MAE en la prueba completa es 1.1695. El feriado mueve el PSI y no empeora el modelo; el aumento no mueve el PSI y casi cuadruplica el error.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

| Después de la semana | PSI de distancia | PSI de zona | Alerta | MAE de esa semana |
|---|---|---|---|---|
| Normal | 0.0534 | 0.0546 | No | 1.15 |
| Feriado | 0.2580 | 0.2211 | **Sí** | 1.04 |
| Aumento | 0.0578 | 0.0477 | No | **4.07** |

`comprobar.py` dio los 5 pasos en `OK`. Me **sorprendió** que la alerta se encendiera en el feriado, la semana en que el modelo se equivocó **menos** (1.04). La alerta tiene razón en que llegan viajes distintos, pero no había ningún problema que arreglar. Y me **faltó** una alerta en la semana del aumento, que es la única en que el modelo falló de verdad (casi 4 veces más error). El monitor no la vio porque los viajes eran normales.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La habría visto la alerta del **MAE por semana** de la sesión pasada (`desempeno.py`): une cada predicción con la tarifa cobrada y compara el error con el 1.17 de la prueba. En la semana del aumento el MAE fue 4.07, casi 3.5 veces la referencia.

Tarda más porque **necesita la respuesta real**. Hay que esperar a que cada viaje termine y se cobre, y juntar suficientes viajes (una semana) para que el promedio sea confiable. El monitor de deriva, en cambio, solo mira los viajes que llegan, y por eso puede avisar en el momento.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

| Alerta de deriva (PSI) | Alerta del MAE | Qué pasa | Qué hacer |
|---|---|---|---|
| Sí | No | **Deriva de datos que no daña**: llegan viajes distintos, pero el modelo los maneja bien (el feriado). | No reentrenar. Revisar qué cambió y que no sea un error en los datos. Si el cambio se queda, actualizar la referencia del monitor. |
| Sí | Sí | **Deriva de datos que sí daña**: llegan viajes que el modelo no conoce bien. | Reentrenar con datos recientes que incluyan esos viajes nuevos. |
| No | Sí | **Deriva conceptual**: los viajes son los mismos, pero cambió la regla (el aumento de tarifa). | Avisar al equipo y reentrenar con las tarifas nuevas lo antes posible. Mientras tanto, si se conoce el cambio (20%), se puede corregir la tarifa a mano. |
| No | No | **Nada**. | Seguir mirando. |

La regla mira siempre las dos alertas juntas. La de deriva avisa rápido y la del MAE confirma si de verdad hay un problema.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

Inventé tres semanas que cambian cosas que el monitor no mira, porque solo mira distancia y zona de origen. En cada una, los viajes de un tipo salen 8 veces más seguido:

| Semana inventada | PSI de distancia | PSI de zona | Alertas en 10 semanas | MAE promedio |
|---|---|---|---|---|
| Casi todo en hora pico | 0.091 | 0.029 | 0 | 1.16 |
| Casi todo en efectivo | 0.051 | 0.040 | 0 | 1.20 |
| Casi todo en fin de semana | 0.072 | 0.082 | 0 | 1.07 |

El monitor no vio ninguna, y **el modelo tampoco empeoró**: el MAE quedó cerca del 1.17 normal. Tiene sentido: la hora pico, el método de pago y el fin de semana son features que el modelo ya vio al entrenar. Una deriva que el monitor no ve sí sería peligrosa si llegara algo que el modelo **no conoce**, por ejemplo una zona nueva o viajes mucho más largos que los de entrenamiento.

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

La simulación está en [`psets/proyecto/monitoreo/deriva_proyecto.py`](../../psets/proyecto/monitoreo/deriva_proyecto.py) y la tabla completa en la sección **Deriva** de [`docs/monitoreo.md`](../../psets/proyecto/docs/monitoreo.md). Usa ventanas de 1,000 predicciones de 2016 y mide el PSI de `precio_relativo` y de `CAT_ID`.

**Deriva de datos más probable: los precios.** Walmart cambia precios todo el tiempo: hay temporadas de ofertas, y los precios suben con los años. Ya está pasando: toda la prueba de 2016 tiene un PSI de precio de 0.0616, y las últimas semanas de mayo de 2016 llegan a 0.1267. ¿Empeora el modelo? **Poco**: con ofertas 4 veces más seguidas, el costo de stock pasó de 3.02 a 3.16 y el PSI saltó a 0.2196. Con más productos del hogar el costo incluso bajó (2.81), porque esos productos venden poco y son fáciles de predecir.

**Deriva conceptual más probable: que cambie cuánto se vende con los mismos precios y productos.** Por ejemplo, que cierre un competidor cercano, que cambie el programa de ayuda SNAP o que la gente cambie de hábitos. Esa sí empeora el modelo: con un 30% más de ventas, el costo de stock sube de 3.02 a 3.95, porque el modelo se queda corto, que es el error caro (faltan productos en la tienda). Y el PSI no se mueve (0.0751), así que mi alerta de deriva no la ve.

En el servicio, `GET /deriva` guarda las últimas 1,000 predicciones y alerta si el PSI del precio pasa 0.15 o el de la categoría pasa 0.05. Les puse umbrales distintos porque el precio se mueve mucho más por azar (máximo normal de 0.1185 contra 0.0099). Con esos umbrales hubo 0 falsas alarmas en 200 ventanas normales, y se detectó el 99.5% de las ventanas de ofertas y el 100% de las de hogar. Hay 3 pruebas nuevas en `servicio/test_api.py`, una de ellas comprueba que la alerta se enciende con una ventana alejada de la referencia. `pytest psets/proyecto` da `29 passed`.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

**No reentreno de inmediato.** Primero reviso qué cambió:
1. **¿Es un error en los datos?** Por ejemplo, que el sistema de precios mande precios mal escritos, o que falte un producto en las referencias. Si es eso, lo arreglo en el origen y no toco el modelo.
2. **¿Es un cambio real que el modelo maneja bien?** Por ejemplo, una temporada de ofertas o un cambio en la mezcla de productos. Si el costo de stock sigue normal durante algunos días más, no hay problema que arreglar. Lo anoto, y si el cambio se queda, actualizo la referencia del monitor para que no siga alertando por lo mismo.
3. **Lo vigilo de cerca.** Una deriva de datos puede ser el primer aviso de un problema que el costo de stock todavía no muestra. Si el costo empieza a subir, reentreno con datos recientes.

En mi proyecto esto ya va a pasar con los precios: suben poco a poco, y en algún momento el PSI va a cruzar 0.15 aunque el modelo siga bien. Ahí conviene reentrenar con precios recientes y recalcular el precio promedio y la referencia, aunque no sea urgente.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Cambian **las palabras y lo que le importa a cada uno**. A otro científico de datos le interesa **cómo** funciona: el modelo, la validación, el PSI, el MAE, la latencia p95, cómo elegí los umbrales. A quien paga le interesa **qué gana o qué pierde** el negocio, en dinero, en tiempo o en clientes, y qué tiene que decidir. No le sirve escuchar "PSI" ni "p95"; le sirve escuchar "faltan menos productos en las tiendas" y "te avisamos antes de que el problema cueste plata".

**A otro científico de datos:** "Entrené un bosque aleatorio que predice las unidades vendidas por producto, tienda y día. Lo elegí por un costo de stock que cuenta 3 veces una unidad faltante; lo sirvo por lotes cada noche y lo vigilo con el costo semanal y con el PSI del precio y de la categoría."

**A quien paga:** "Cada noche, el sistema le dice a cada tienda cuántas unidades de cada producto va a vender mañana, para que pida lo justo y no se quede sin productos; y si las predicciones empiezan a fallar, nos enteramos al día siguiente, no a fin de mes." 
