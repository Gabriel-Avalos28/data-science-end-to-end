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

_(la salida)_

## Parte 1: lo que falta

Ordena lo que el script marcó como `FALTA` o `REVISA`, más lo que tú sabes que no funciona aunque el script diga `OK`. Para cada pieza, escribe qué te falta hacer y cuánto tiempo crees que te toma.

| Pieza | Qué falta | Tiempo estimado |
|---|---|---|
| _(…)_ | _(…)_ | _(…)_ |

Empieza por lo que impide que otra persona corra tu proyecto: el workflow de GitHub Actions, la sección **Cómo correr el servicio** del `README.md` y el `run_id` de `docs/decision_modelo.md`. Una pieza que existe pero que nadie más puede correr no se puede revisar.

## Parte 2: la prueba de la máquina limpia

Cuando el script te dé `OK` en las piezas que pide el enunciado, trabaja en pareja. Tu compañero abre un Codespace nuevo sobre tu fork (no el tuyo, que ya tiene todo instalado) y sigue tu `README.md` al pie de la letra, sin preguntarte nada: construye la imagen del servicio, la levanta y manda la petición de ejemplo. Tú solo miras y anotas. Después cambian.

**¿En qué paso de tu README se detuvo tu compañero? ¿Qué daba por hecho tu README que en una máquina nueva no estaba?**

_(tu respuesta)_

**¿La versión del modelo que respondió el servicio es la que corresponde al `run_id` de `docs/decision_modelo.md`? ¿Cómo lo comprobaron?**

_(tu respuesta)_

**El último commit de tu entrega, ¿tiene el check verde de GitHub Actions? Pega el enlace a la ejecución:**

_(el enlace)_

## Parte 3: cada decisión con su razón

El PSet 4 se revisa por las decisiones, no solo por las piezas. Para cada una, escribe en una línea la razón que está en tu proyecto (en qué archivo y con qué número). Si no la encuentras escrita, es lo siguiente que agregas.

| Decisión | La razón, con su número | Dónde está escrita |
|---|---|---|
| Batch u online | _(la latencia que tolera la acción)_ | _(…)_ |
| Las métricas del servicio | _(…)_ | _(…)_ |
| El umbral de la alerta de deriva | _(lo que mostró la simulación)_ | _(…)_ |
| El criterio de retirada | _(la condición y el riesgo que la justifica)_ | _(…)_ |

## Checklist final

- [ ] `revisar_entrega.py` da `OK` en las 12 piezas.
- [ ] Un compañero corrió tu servicio desde un Codespace nuevo, siguiendo solo tu `README.md`.
- [ ] El servicio carga la versión registrada que corresponde al `run_id` del PSet 3.
- [ ] El último commit tiene el check verde de GitHub Actions.
- [ ] Cada decisión de la Parte 3 tiene su razón escrita en el proyecto.
- [ ] Hiciste el tag `pset-04` y lo subiste, como dice "Cómo entregar" en [`psets/README.md`](../../psets/README.md).

## Antes de la próxima sesión

**Sin lectura nueva.** En la Semana 16, Sesión 1 presentas tu proyecto completo, de la formulación al monitoreo, en 5 minutos, ante el resto de la clase como audiencia ejecutiva. Revisa la lectura de comunicación de la Semana 14, Sesión 2.

¿Cuál es la única oración que quieres que quien te escucha recuerde de tu proyecto?

_(tu respuesta)_
