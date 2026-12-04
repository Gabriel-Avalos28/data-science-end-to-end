# Semana 15, Sesión 2: Laboratorio Integrador II, cierre de un proyecto de principio a fin

> Objetivo de la sesión: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso al cierre del Proyecto Final.

**Sin lectura nueva.** Hoy no hay concepto nuevo: es la sesión para cerrar el PSet 4, que vence hoy. El enunciado completo está en [`psets/pset-04/README.md`](../../psets/pset-04/README.md).

## Antes de empezar

Sincroniza tu fork, abre tu Codespace y corre, desde la raíz del repositorio:

```
python laboratorios/semana-15-sesion-02/revisar_entrega.py psets/proyecto
```

El script revisa que cada pieza del PSet 4 esté donde se pide y tenga lo mínimo. Mira los archivos, no los ejecuta: un `OK` dice que la pieza está, no que funcione.

**Copia aquí lo que te dio el script, la primera vez que lo corriste:**

```
OK     Patron de despliegue
OK     Pruebas del pipeline
OK     Servicio de prediccion
OK     Modelo registrado y versionado
OK     Metricas del servicio
OK     Simulacion de deriva
OK     Alerta de deriva en el servicio
OK     Resultados, tecnico y ejecutivo
OK     Criterio de retirada
OK     README: Como correr el servicio
OK     run_id del modelo elegido
OK     GitHub Actions

12 de 12 piezas en su lugar.
```

## Parte 1: lo que falta

Ordena lo que el script marcó como `FALTA` o `REVISA`, más lo que tú sabes que no funciona aunque el script diga `OK`. Para cada pieza, escribe qué te falta hacer y cuánto tiempo crees que te toma.

El script dio `OK` en las 12 piezas, pero mira los archivos, no los ejecuta. Lo que yo sabía que no estaba bien aunque dijera `OK`: el proyecto servía mi bosque aleatorio de la Semana 11, y no el modelo que eligió el grupo en el PSet 3 (un LightGBM, corrida `99727a2e225644c2a3c778adc6b1bfa4`). El `run_id` de `docs/decision_modelo.md` era el de mi corrida individual. Lo que hice, en el orden que pide el laboratorio (primero lo que impide que otra persona corra el proyecto):

| Pieza | Qué faltaba (ya hecho) | Tiempo estimado |
|---|---|---|
| Datos del modelo del grupo | Armar la misma muestra del PSet 3 (3,000 series de clase A) desde la OBT del PSet 2, sin Snowflake, y comprobar que su huella SHA-256 es la del grupo (`5870b6acd9c0…`): `modelado/muestra_proyecto.py` | 3 horas |
| Pipeline y pruebas | Portar las features semanales, el pipeline, la regla de negocio y las métricas del grupo (WRMSSE y `exceso_usd`), con pruebas que corran en GitHub Actions sin datos | 3 horas |
| `run_id` de `docs/decision_modelo.md` | Cambiarlo por el del champion del grupo y comprobar que la versión registrada lo reproduce (WRMSSE 0.7545863220) | 1 hora |
| Servicio y registro | Pasar el servicio a lotes semanales con punto de reorden, registrar `m5-forecast-modelo` (champion y challenger) y servir el alias `champion` | 3 horas |
| **Cómo correr el servicio** del `README.md` | Reescribirla para el modelo nuevo: muestra, registro, contenedor con la historia montada y un `curl` que funcione | 1 hora |
| Monitoreo, deriva y criterio de retirada | Volver a simular los lotes, recalcular los umbrales del PSI y reescribir el criterio con el WRMSSE, el sesgo y la cobertura del punto de reorden | 3 horas |
| Diapositivas | Rehacer las dos con los resultados del LightGBM | 1 hora |

Empieza por lo que impide que otra persona corra tu proyecto: el workflow de GitHub Actions, la sección **Cómo correr el servicio** del `README.md` y el `run_id` de `docs/decision_modelo.md`. Una pieza que existe pero que nadie más puede correr no se puede revisar.

## Parte 2: la prueba de la máquina limpia

Cuando el script te dé `OK` en las piezas que pide el enunciado, trabaja en pareja. Tu compañero abre un Codespace nuevo sobre tu fork (no el tuyo, que ya tiene todo instalado) y sigue tu `README.md` al pie de la letra, sin preguntarte nada: construye la imagen del servicio, la levanta y manda la petición de ejemplo. Tú solo miras y anotas. Después cambian.

**¿En qué paso de tu README se detuvo tu compañero? ¿Qué daba por hecho tu README que en una máquina nueva no estaba?**

La prueba se hizo sobre un **clon nuevo del fork** (`git clone` del commit `b15293a` en una carpeta vacía) y con un **servidor de MLflow vacío** (otro puerto, otra base de datos), para que nada de lo que ya tenía mi Codespace (la muestra, el modelo exportado, las versiones del registro) ayudara. Se siguió la sección **Cómo correr el servicio** del `README.md` paso por paso, sin cambiar ningún comando:

| Paso del README | Resultado | Tiempo |
|---|---|---|
| 0. Copiar la OBT y `python -m modelado.muestra_proyecto` | `Huella 5870b6acd9c0...: la MISMA del PSet 3` | 3 min 21 s |
| 1. `python -m servicio.registrar_modelo` | Versión 1, `WRMSSE 0.7545863220 -> la reproduce` | 3 min 12 s |
| 1. `promover 1`, `exportar_modelo`, `deriva_proyecto` | Alias `champion` en la versión 1; modelo, cuantiles y referencia de deriva exportados | 22 s |
| 2. `docker build` y `docker run` con el volumen | `/salud`: `modelo_cargado` `true`, `version_modelo` `"1"`, 3,000 series con historia | 1 min 18 s |
| 3. El `curl` de ejemplo | `version_modelo` `"1"`, 4.344 unidades y punto de reorden 7.72 para `FOODS_1_002` en `CA_3`: lo mismo que en mi Codespace | menos de 1 s |

**No se detuvo en ningún paso.** Lo que el README da por hecho, y en una máquina nueva no está, es **la OBT del PSet 2** (`data/processed/obt_sales.csv.gz`, 511 MB): no se sube al repositorio y sale del pipeline del grupo. Sin ella no se puede armar la muestra. Por eso el README la pone como paso 0, dice de dónde sale (el repositorio del grupo) y en qué formato va (con encabezado, las 40 columnas y el vacío como nulo). Lo segundo que da por hecho es el servidor de MLflow del Codespace en el puerto 5050, que el devcontainer del curso levanta solo; el README dice cómo levantarlo si no está corriendo. Docker y las librerías ya vienen en el Codespace del curso.

**¿La versión del modelo que respondió el servicio es la que corresponde al `run_id` de `docs/decision_modelo.md`? ¿Cómo lo comprobaron?**

**Sí.** El servicio respondió con `version_modelo` `"1"`, y la versión 1 de `m5-forecast-modelo` corresponde a la corrida `99727a2e225644c2a3c778adc6b1bfa4` del PSet 3. Lo comprobamos de tres formas:

1. **La huella de los datos:** la muestra armada en la máquina limpia tiene la huella SHA-256 `5870b6acd9c0…`, la misma que registró el grupo en el PSet 3. Son los mismos datos, aunque esta vez salieron del CSV de la OBT y no de Snowflake.
2. **La métrica de prueba:** `registrar_modelo.py` entrenó la versión 1 con los hiperparámetros de esa corrida y dio un WRMSSE de prueba de 0.7545863220, el mismo de la corrida (diferencia de 9e-16). Por eso dejó en la versión las etiquetas `corrida_decision` = `99727a2e225644c2a3c778adc6b1bfa4` y `reproduce_decision` = `True`, y `python -m servicio.promover` las muestra al listar las versiones.
3. **El servicio de punta a punta:** en mi Codespace, `python -m monitoreo.simular_ventas` mandó al contenedor los 4 lotes de prueba de 2016 y `python -m monitoreo.desempeno` los unió con las ventas reales: las 12,000 series dieron WRMSSE 0.754586 y `exceso_usd` 44.0608, las mismas métricas de prueba de la corrida. Es decir, el servicio arma las mismas features y sirve el mismo modelo que se eligió.

`/salud` y cada respuesta dicen `version_modelo`, así que se puede volver a comprobar en cualquier momento con `curl localhost:8000/salud` y `python -m servicio.promover`.

**El último commit de tu entrega, ¿tiene el check verde de GitHub Actions? Pega el enlace a la ejecución:**

Sí: el workflow `pruebas` del commit `b15293a` (el que trae el PSet 4 completo) terminó en verde en 58 segundos, con las 39 pruebas de `psets/proyecto` pasando:

https://github.com/Gabriel-Avalos28/data-science-end-to-end/actions/runs/47404888965

## Parte 3: cada decisión con su razón

El PSet 4 se revisa por las decisiones, no solo por las piezas. Para cada una, escribe en una línea la razón que está en tu proyecto (en qué archivo y con qué número). Si no la encuentras escrita, es lo siguiente que agregas.

| Decisión | La razón, con su número | Dónde está escrita |
|---|---|---|
| Batch u online | **Batch semanal:** el pedido se arma una vez por semana, el lunes, así que el pronóstico tolera **6 horas** de espera (lote a las 00:00, pedido desde las 06:00) y hasta una semana de antigüedad. El lote de las 3,000 series tarda **3.5 s**; en línea serían 3,000 llamadas de 24 ms (72 s en serie) y un servidor encendido toda la semana con unos 920 MB de historia en memoria, sin que nadie espere la respuesta | [`psets/proyecto/docs/despliegue.md`](../../psets/proyecto/docs/despliegue.md), secciones **Qué decisión habilita** y **Qué se pierde con el patrón descartado** |
| Las métricas del servicio | **Sistema:** errores 500 (cualquiera, porque sin lote no hay pedido), 422 (lotes mal armados), latencia p95 (alerta sobre 30 s, 8 veces los 3.5 s medidos y lejos de las 6 horas de margen) y series sin pronóstico (más de 1%). **Modelo:** WRMSSE semanal (alerta sobre 1.25 × 0.7546), sesgo (más de 10%) y cobertura del punto de reorden, que necesitan la verdad y llegan una semana después | [`psets/proyecto/docs/despliegue.md`](../../psets/proyecto/docs/despliegue.md) (**Las métricas del servicio y por qué**) y [`psets/proyecto/docs/monitoreo.md`](../../psets/proyecto/docs/monitoreo.md) (**Qué se vigila**) |
| El umbral de la alerta de deriva | **1.5 veces el máximo PSI de las 104 semanas normales de entrenamiento:** 0.135 para `precio_rel_91d`, 0.07 para `ventas_28d` y 0.002 para `dept_id`. Ninguna semana normal alerta; las promociones (PSI del precio 0.62) y un surtido con 3 veces más comida (PSI de `dept_id` 0.25) alertan las 4 semanas. La deriva conceptual (+30% de demanda) no mueve el PSI pero sube el WRMSSE semanal de 0.63 a 1.17: esa la ve el desempeño, no la alerta | [`psets/proyecto/docs/monitoreo.md`](../../psets/proyecto/docs/monitoreo.md), sección **Deriva**, y [`monitoreo/deriva_proyecto.py`](../../psets/proyecto/monitoreo/deriva_proyecto.py) |
| El criterio de retirada | **Retirar** si el WRMSSE semanal pasa 1.5 × 0.7546 = 1.132 dos semanas seguidas, o si el modelo pierde con la regla 4 semanas seguidas (riesgo operativo: pedir peor que sin modelo); **ajustar** con 2 semanas sobre 1.25 veces o con un sesgo de más de 10%. **Ajustar el grupo** si la cobertura de la comida en las semanas SNAP de un estado cae bajo 0.90 con 200 series o más, 2 semanas SNAP seguidas (riesgo ético: el estante vacío lo encuentra una familia que compra con su beneficio). Las 20 semanas normales quedaron entre 0.82 y 1.02 veces la referencia | [`psets/proyecto/docs/criterio_retirada.md`](../../psets/proyecto/docs/criterio_retirada.md) y [`monitoreo/criterio_retirada.py`](../../psets/proyecto/monitoreo/criterio_retirada.py) |

## Checklist final

- [x] `revisar_entrega.py` da `OK` en las 12 piezas.
- [x] Un compañero corrió tu servicio desde un Codespace nuevo, siguiendo solo tu `README.md` (la prueba de la máquina limpia de la Parte 2: clon nuevo del fork y MLflow vacío).
- [x] El servicio carga la versión registrada que corresponde al `run_id` del PSet 3.
- [x] El último commit tiene el check verde de GitHub Actions.
- [x] Cada decisión de la Parte 3 tiene su razón escrita en el proyecto.
- [x] Hiciste el tag `pset-04` y lo subiste, como dice "Cómo entregar" en [`psets/README.md`](../../psets/README.md).

## Antes de la próxima sesión

**Sin lectura nueva.** En la Semana 16, Sesión 1 presentas tu proyecto completo, de la formulación al monitoreo, en 5 minutos, ante el resto de la clase como audiencia ejecutiva. Revisa la lectura de comunicación de la Semana 14, Sesión 2.

¿Cuál es la única oración que quieres que quien te escucha recuerde de tu proyecto?

**Con el modelo, las tiendas tienen el producto 95 de cada 100 semanas con 7% menos inventario que con la regla que usan hoy: 3.25 dólares menos por producto y tienda cada semana.**
