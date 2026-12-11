# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [x] Corrí `cargar.py` sin resolver y leí el período provisional.
- [x] TODO 1: el período sale de `arrival_date`.
- [x] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.
- [x] `comprobar.py` dice `Etapa 1: OK`.

**Respuesta 1 (TODO 1 y 2):** con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?

Con el período provisional, **la validación empezaba el 1 de julio de 2015**, el primer día de los datos: era 1 de cada 5 reservas tomadas al azar por `id_reserva` (19 416), mezcladas en todo el período de entrenamiento, que también llegaba hasta el 30 de abril de 2017.

Si el modelo se usa por primera vez en enero de 2017, ese día no existen las reservas que llegan de enero a abril de 2017. Con el período provisional, el entrenamiento tenía **14 760 de esas llegadas, con su resultado** (si cancelaron o no, con una tasa de 0.365). El modelo aprendía de cancelaciones que todavía no habían pasado, y la validación lo medía con semanas vecinas de las que entrenó, así que el costo de validación salía optimista. Con el TODO 1, el entrenamiento termina el 31 de diciembre de 2016 (78 589 reservas), la validación son las llegadas de enero a abril de 2017 (18 442) y producción, de mayo a agosto de 2017 (22 177): cada período viene después del anterior, como cuando el modelo se usa de verdad.

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [x] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [x] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [x] Corrí `entrenar.py` y leí el costo de los dos modelos.
- [x] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [x] `comprobar.py` dice `Etapa 2: OK`.

**Respuesta 2 (antes del TODO 5):** costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?

**`reservation_status`**. Vale `Canceled` o `No-Show` en las 44 198 reservas canceladas y `Check-Out` en las 75 010 que no: es el objetivo escrito con otras palabras. Por eso los dos modelos daban costo 0, recall 1.0 y precisión 1.0.

Su valor se conoce **recién cuando la historia de la reserva terminó**: `Canceled`, el día en que el cliente cancela (en promedio 88 días antes de la llegada); `No-Show`, el día de la llegada, cuando el huésped no aparece; y `Check-Out`, el día en que el huésped se va (en promedio 3.4 días después de la llegada). El lunes en que se decide qué sobrevender, las reservas de esa semana todavía no tienen ninguno de esos valores.

**Respuesta 3 (después del TODO 5):** ¿qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?

Gana el **bosque aleatorio**, con **umbral 0.5** y un costo en validación de **421 900 euros** (recall 0.5806, precisión 0.8487). La regresión logística queda en 444 100 euros, con umbral 0.55.

Sin modelo (no sobrevender nunca), cada cancelación deja una habitación vacía: 6 736 cancelaciones × 100 = **673 600 euros**. El bosque **ahorra 251 700 euros, un 37.4%**, en los cuatro meses de validación (enero a abril de 2017).

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [x] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [x] TODO 7: la versión nueva tiene el alias `produccion`.
- [x] Vi la versión, su etiqueta `umbral` y su corrida en la pestaña **Models** de MLflow.
- [x] `comprobar.py` dice `Etapa 3: OK`.

**Respuesta 4:** en MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves?

Porque `registrar.py` solo elige entre las corridas de **la última ejecución** de `entrenar.py`: filtra por el parámetro `ejecucion` más reciente y ordena esas dos corridas por `metrics.costo_validacion`. Las corridas con costo 0 son de la ejecución anterior, la que todavía tenía `reservation_status`. Si el script ordenara todo el experimento, habría registrado el modelo con fuga, que cuesta 0 en validación y no se puede usar el lunes.

Para saber con qué columnas se entrenó el modelo de `produccion`: en la pestaña **Models** de MLflow, `cancelaciones-hotel`, la versión con el alias `produccion` (la 1) enlaza a su corrida (`bosque`, `aa7dcf1e13d74dbb8b4bea6350f7b2ae`). En **Parameters** de esa corrida está `columnas`, la lista que guardó `entrenar.py`, sin `reservation_status`. También están `umbral` (0.5) y `ejecucion`, y la versión lleva la etiqueta `umbral`.

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [x] TODO 8: la consulta trae las llegadas del lunes al domingo.
- [x] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [x] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.
- [x] `comprobar.py` dice `Etapa 4: OK`.

**Respuesta 5:** ¿cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?

La semana del 7 de agosto de 2017 tiene **1 089 llegadas**, y el modelo marca **236 para sobrevender** (umbral 0.5, versión 1).

El lote alcanza porque la decisión se toma una vez, el lunes, para las llegadas de toda la semana, y nadie espera la respuesta. Haría falta puntuar en línea si el hotel decidiera **al momento de cada reserva**. Por ejemplo:
- si sobrevendiera en el momento, para reservas que se hacen y llegan dentro de la misma semana (un `lead_time` de días, que el lote del lunes no ve);
- si ofreciera en la misma pantalla de la reserva una tarifa no reembolsable o pidiera un depósito a quien tiene alta probabilidad de cancelar;
- o si la disponibilidad que se muestra en la web dependiera de las cancelaciones esperadas, recalculada con cada reserva nueva.

En esos casos, la probabilidad se necesita en segundos, mientras el cliente reserva.

**Respuesta 6 (TODO 10):** antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?

Sin los `assert`, `pytest -v` decía **`3 passed`**: `test_sobrevender_sigue_al_umbral` **pasaba**.

Eso no prueba nada, porque una prueba sin `assert` solo falla si el código lanza un error. Habría pasado aunque `puntuar` marcara todas las reservas, ninguna o las equivocadas: no compara la salida con nada. Ahora comprueba que el modelo de prueba da 0.333 a las tres reservas, que con umbral 0.3 se sobrevenden las tres y que con 0.4 no se sobrevende ninguna.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [x] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [x] `con_decision`, sin `TODO`: sigue el docstring.
- [x] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.
- [x] `comprobar.py` dice `Etapa 5: OK`.

**Respuesta 7:** ¿qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?

El recall de validación es 0.5806, así que el límite de `CAIDA_RECALL` es 0.85 × 0.5806 = 0.4935.

| Mes | Recall | PSI `lead_time` | Decisión | Por qué |
|---|---|---|---|---|
| 2017-05 | 0.586 | 0.162 | mantener | |
| 2017-06 | 0.596 | 0.234 | mantener | |
| 2017-07 | 0.473 | **0.308** | **ajustar** | **Las dos condiciones:** el PSI pasa 0.25 y el recall cae bajo 0.4935 |
| 2017-08 | 0.436 | 0.227 | **ajustar** | **Solo el recall**, que cae bajo 0.4935; el PSI baja de 0.25 |

**Ningún mes dice `retirar`:** en todos, el modelo cuesta menos que no sobrevender. En euros, el modelo ahorra 116 900 en mayo, 92 400 en junio, 30 600 en julio y 34 200 en agosto: **274 100 euros en los cuatro meses**, un 30.5% (625 700 con el modelo contra 899 800 sin modelo). Pero el ahorro de julio y agosto es la cuarta parte del de mayo: el modelo se sigue ganando su lugar, cada vez por menos.

**Respuesta 8:** el PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?

**Mide sobre todo el verano.** En julio las reservas se hacen con mucha más anticipación: la mediana de `lead_time` de julio de 2017 es 148 días, contra 65 en todo el entrenamiento y 16 en enero y febrero de 2016. Comparado con enero y febrero de 2016, el PSI de julio de 2017 da **2.386**. La referencia con todo el año mezcla estaciones, así que un mes de verano siempre se ve "derivado".

Compararía julio de 2017 con **el mismo mes del año anterior**, julio de 2016: así el PSI da **0.096**, bajo el umbral de 0.25. Contra julio de 2015 da 0.168. Con esa referencia, mayo, junio y agosto de 2017 dan 0.085, 0.113 y 0.025. Es decir, la anticipación de las reservas cambió poco frente al verano anterior. **La alerta de julio por PSI la dispara la temporada, no una deriva**, y la que sí importa es la caída del recall.

**Respuesta 9:** ¿qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?

Salen para revisar **julio y agosto de 2017**: los dos grupos tienen más de 300 reservas que llegaron y a Portugal lo reubican más de 1.25 veces que al resto.

De cada 100 huéspedes de Portugal que llegaron en julio, **se reubicó a 13** (12.8%). Del resto, **a 9** (8.8%): a Portugal se lo reubicó **1.45 veces más**. En agosto, 9.6 contra 6.5 (1.48 veces). En mayo y junio pasaba al revés: Portugal 4.4 y 4.9, el resto 6.7 y 9.0.

**¿Dejaría `country`?** Todavía no lo sé, y no lo decidiría solo con esta tabla. Para decidirlo necesito saber:
- **Si `country` aporta algo que no aporten otras columnas.** Hay que reentrenar sin ella y comparar el costo de validación. Si el costo casi no cambia, se saca: el riesgo de tratar distinto por país no se paga.
- **Por qué los portugueses cancelaban más en el entrenamiento** (reservas de grupo, agencias, sin depósito). Si es por el canal o el tipo de depósito, esas columnas ya lo capturan sin usar el país.
- **Qué le pasa al huésped reubicado:** a qué hotel va, si paga algo, si se queja. Y si el país sirve de sustituto de algo que no se debería usar para tratar distinto a un cliente.
- **Más meses**, porque julio y agosto son solo dos, y en mayo y junio la diferencia iba en sentido contrario.

**Quién decide:** la gerencia del hotel, que es dueña del riesgo con los clientes, junto con el área legal o de cumplimiento (por el posible trato distinto según el origen del huésped), con la propuesta y los números del equipo de datos.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

**El modelo sigue ahorrando, 274 100 euros de mayo a agosto, pero desde julio detecta menos cancelaciones y hay que reentrenarlo con los datos de 2017 antes del próximo verano.**

**El número que la sostiene, en euros, con su supuesto:**

De mayo a agosto de 2017, los errores costaron **625 700 euros con el modelo contra 899 800 sin sobrevender nada: 274 100 euros menos (30.5%)**. Pero el ahorro bajó de 116 900 euros en mayo a 30 600 en julio y 34 200 en agosto, porque el modelo pasó de detectar 59 de cada 100 cancelaciones a 44. **Supuesto:** reubicar a un huésped que llega cuesta 200 euros y una habitación que queda vacía cuesta 100, y se sobrevende exactamente cada reserva que el modelo marca.

**La limitación que tienen que conocer:**

Desde julio, **a los huéspedes de Portugal se los reubica más que al resto**: 13 de cada 100 que llegaron en julio, contra 9 del resto (en agosto, 10 contra 6.5). El modelo usa el país de origen. Además, el número de cada mes se conoce recién cuando el mes termina, porque hasta la llegada no se sabe quién cancela.

**El pedido (qué decisión necesitas de ellos):**

Que aprueben **seguir usando el modelo** (todavía ahorra cada mes) y, en septiembre, **reentrenarlo con las reservas hasta agosto de 2017**. Y que decidan, con el área legal, **si el modelo puede usar el país de origen**: les traemos el costo del modelo sin esa columna para que decidan con el número.

## Checklist final

- [x] `python comprobar.py` dice `OK` en las cinco etapas.
- [x] `pytest -v` pasa.
- [x] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [x] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes:** agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?

Con `assigned_room_type` en `CATEGORICAS`, el bosque baja de **421 900 a 419 200 euros** en validación (2 700 menos, un 0.6%), con umbral 0.45 y recall 0.6116. (Lo corrí aparte, sin registrarlo en MLflow, para que la versión `produccion` siga siendo la del modelo sin fuga.)

**El tipo de habitación asignada se conoce recién cuando el huésped llega:** la recepción asigna la habitación en el check-in, y la cambia si la reservada no está disponible. Por eso es otra fuga, más chica: entre las reservas con la habitación asignada distinta de la reservada (13.9% del total), solo cancela el 5.2%, contra 41.3% de las demás, porque a quien cancela casi nunca le cambian la habitación. **No la usaría para puntuar la semana:** el lunes las llegadas todavía no tienen habitación asignada, y el ahorro aparente es justamente lo que el modelo no podría saber.
