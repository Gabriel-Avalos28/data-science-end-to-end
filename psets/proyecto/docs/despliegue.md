# Despliegue: por lotes, una vez por semana

**Decisión:** el modelo de demanda se sirve **por lotes**. Cada lunes de madrugada, antes de que se arme el pedido semanal, un lote pronostica las unidades que cada serie (producto en tienda) va a vender en los 7 días siguientes, y su punto de reorden al 95%. El sistema de reabastecimiento lee esos números por la mañana: nadie espera a que el modelo responda.

El modelo es el LightGBM elegido en el PSet 3 (`run_id` `99727a2e225644c2a3c778adc6b1bfa4`: WRMSSE de prueba 0.7546, 44.06 USD de inventario de más por serie-semana contra 47.31 de la regla de negocio; ver [`decision_modelo.md`](decision_modelo.md)). Vive en el registro de MLflow como `m5-forecast-modelo`, versión 1, con el alias `champion` (ver **Versionado y registro**).

## Qué decisión habilita y cuánto puede esperar

La predicción decide **hasta cuántas unidades de cada producto pedir para la semana en cada tienda**. La usan el sistema de reabastecimiento y los encargados de inventario, que arman el pedido **una vez por semana**, el lunes. Lo caro es quedarse sin producto (se pierde la venta y el cliente se va) o pedir de más (el inventario ocupa bodega y capital); el punto de reorden busca cubrir la semana 95 de cada 100 veces con el menor inventario posible.

Como el pedido se arma una vez por semana, la predicción puede esperar **horas, no milisegundos**: basta con que esté lista el lunes antes de que abra la ventana de pedidos. Si el lote corre el lunes a las 00:00 y el pedido se arma desde las 06:00, el lote tiene **6 horas** de margen. Y como el pronóstico es de la semana entera, puede tener hasta **una semana** de antigüedad sin que cambie la decisión.

## Cuántos casos hay y si se conocen de antemano

Los casos son finitos y se conocen todos de antemano: las **3,000 series** de clase A de la muestra, y en la cadena completa las 30,490 series de las 10 tiendas. La fecha a pronosticar es siempre "la semana que empieza este lunes", y todas las features salen de la historia hasta el domingo.

Tiempos medidos con el contenedor del servicio (`servicio/Dockerfile`) en el Codespace, con la versión 1:

| Petición | Series | Tiempo (mediana) | Por serie |
|---|---|---|---|
| **El lote del lunes: todas las series** | 3,000 | **3.5 s** (máximo 4.6 s en 5 lotes) | 1.2 ms |
| Un lote parcial | 100 | 105 ms | 1.1 ms |
| Una sola serie (como haría un servicio en línea) | 1 | 24 ms | 24 ms |

El lote entero tarda 3.5 segundos, una fracción mínima de sus 6 horas de margen. Para las 30,490 series de la cadena serían unos 36 segundos.

## Qué datos necesitan las features al predecir

Las 26 features se calculan con la **historia diaria hasta el domingo** anterior al lunes del pronóstico, con las mismas funciones del entrenamiento (`features_de_lote` de [`modelado/pipeline_proyecto.py`](../modelado/pipeline_proyecto.py), que llama a `construir_tabla_semanal` de [`modelado/features_proyecto.py`](../modelado/features_proyecto.py)):

| Features | De dónde salen al predecir | ¿Disponibles el lunes de madrugada? |
|---|---|---|
| Ventas de 7, 14, 28, 56 y 91 días, del año anterior, variabilidad, tendencia, intermitencia | La historia diaria de la serie hasta el domingo | Sí: el domingo ya cerró |
| `precio`, `precio_rel_91d` | El precio de la semana y su promedio de 91 días | Sí: Walmart fija los precios por semana |
| Días SNAP y de evento de la semana, mes, semana del año | El calendario SNAP de cada estado y el de eventos, publicados con anticipación | Sí |
| `dept_id`, `store_id` | El catálogo | Sí |

Quien llama manda solo el lunes y las series; el servicio arma las features con la historia que tiene montada (`data/processed/obt_muestra.parquet`). Ninguna feature depende de algo que solo exista en el momento de la petición, y una prueba compara las features del servicio con las del entrenamiento fila por fila (`test_el_servicio_calcula_las_features_con_el_codigo_del_entrenamiento`).

## Qué se pierde con el patrón descartado (en línea)

Por lotes se pierde:

- **Reaccionar a mitad de semana.** Si cambia un precio o entra una promoción el miércoles, el pronóstico no lo refleja hasta el lunes siguiente. Se mitiga volviendo a correr el lote, que tarda segundos.
- **Preguntas fuera del lote**, como "¿cuánto vendería este producto si bajo el precio?". El mismo servicio puede responder un lote de una sola serie (24 ms), pero solo con la historia real: no simula escenarios.
- **Cálculo que nadie usa.** Se pronostican todas las series aunque alguna no se pida esa semana. A 3.5 segundos por semana, el desperdicio es irrelevante.

En línea, en cambio, costaría más sin ganar nada para esta decisión: un servidor encendido toda la semana con la historia diaria en memoria (el contenedor ocupa unos 920 MB), y 3,000 llamadas de 24 ms (72 segundos en serie) contra 3.5 segundos de un solo lote. Esa velocidad solo serviría si alguien esperara la respuesta en milisegundos, y el pedido semanal no espera a nadie.

## Las métricas del servicio y por qué

| Métrica | Dónde | Por qué esta |
|---|---|---|
| Peticiones, errores de validación (422) y errores de servidor (500 o más) | `GET /metricas` | Un 422 dice que alguien manda lotes mal armados (un martes en vez de un lunes, una serie repetida); un 500 dice que el problema es nuestro. Sin lote no hay pedido, así que cualquier 500 importa |
| Latencia p50 y p95 | `GET /metricas` | El lote tiene 6 horas de margen y tarda 3.5 s: el p95 avisa si el servicio se degrada mucho antes de poner en riesgo el pedido |
| Series pronosticadas y series sin pronóstico | `GET /metricas` y la respuesta de cada lote | Una serie sin 8 semanas de historia no se pronostica y va con la regla: si su número crece, el lote está incompleto |
| Versión servida | `GET /salud` y cada respuesta (`version_modelo`) | Comprueba que el servicio sirve la versión que tiene el alias `champion` |
| PSI de `precio_rel_91d`, `ventas_28d` y `dept_id` | `GET /deriva` y `alerta_deriva` en cada respuesta | Avisa el mismo lunes, sin esperar las ventas, si los lotes ya no se parecen a lo que el modelo vio al entrenar (ver [`monitoreo.md`](monitoreo.md)) |
| WRMSSE, sesgo, servicio y `exceso_usd` por semana | `monitoreo/desempeno.py`, con las ventas reales | Son las métricas con que se eligió el modelo; necesitan la semana cerrada, así que se conocen el lunes siguiente |

## Versionado y registro

**Nombre en el registro:** `m5-forecast-modelo`, en el servidor de MLflow del Codespace (puerto 5050), el mismo nombre que usó el grupo en el PSet 3. Cada versión sale de una corrida del experimento `m5-forecast-servicio`, que guarda sus hiperparámetros, la huella de la muestra, sus métricas de prueba, los cuantiles del punto de reorden (`cuantiles.json`) y el modelo entrenado. Una versión nueva nunca reemplaza a otra.

| Versión | Modelo (rol en el PSet 3) | WRMSSE (prueba) | `exceso_usd` (prueba) | Corrida del PSet 3 | Alias |
|---|---|---|---|---|---|
| 1 | LightGBM (champion) | **0.7546** | **44.06** | `99727a2e225644c2a3c778adc6b1bfa4` (la reproduce: `True`) | `champion` |
| 2 | Bosque aleatorio (challenger) | 0.7621 | 44.57 | `2c5a97ee8bba4ee3a4637ff88534c2d6` (0.7626 en el PSet 3) | - |

La versión 2 no reproduce su corrida al decimal (0.7621 contra 0.7626): el bosque se entrena con otra versión de scikit-learn que la del grupo, que sortea distinto las filas de cada árbol. LightGBM sí da el mismo modelo, y es el que se sirve.

**Criterio para mover el alias `champion`:** una versión nueva pasa a producción solo si, con la misma muestra (la misma huella) y las mismas 4 semanas de prueba, tiene **menor WRMSSE y menor `exceso_usd`** que la versión en producción, y le gana a la regla de negocio en las 4 semanas. Si gana en una métrica y pierde en la otra, decide `exceso_usd`, que es la plata del negocio (así desempató el grupo en el PSet 3). Lo decide quien mantiene el modelo, con `python -m servicio.promover`, que lista las métricas de todas las versiones. La decisión queda registrada en MLflow: el alias marca la versión elegida, y la etiqueta `promovida_con` queda en la versión promovida.

**Cómo llega una versión al servicio**, desde `psets/proyecto/`:

```
python -m servicio.registrar_modelo        # version nueva con el champion del PSet 3 (--retador: el challenger)
python -m servicio.promover 1              # pone champion en la version 1
python -m servicio.exportar_modelo         # exporta la version champion: modelo, numero y cuantiles
python -m monitoreo.deriva_proyecto        # referencia y umbrales del monitor de deriva
docker build -f servicio/Dockerfile -t servicio-demanda .
docker run -p 8000:8000 -v "$(pwd)/data/processed:/app/data/processed:ro" servicio-demanda
```

`exportar_modelo.py` carga `models:/m5-forecast-modelo@champion` y guarda `servicio/modelo.joblib`, `servicio/modelo_version.txt` y `servicio/cuantiles.json`. La imagen los lleva adentro, así que el contenedor sabe qué versión sirve sin llegar al servidor de MLflow.

**Para volver a la versión anterior** (por ejemplo, si una versión nueva resulta peor):

1. `python -m servicio.promover <version anterior>`: mueve el alias. Las versiones no se borran, así que la anterior sigue en el registro.
2. `python -m servicio.exportar_modelo`: exporta otra vez, ahora la versión anterior.
3. Reconstruir la imagen y reiniciar el contenedor. El servicio lee el modelo al arrancar: mientras no se reinicie, sigue sirviendo la versión que cargó.
4. Comprobar con `curl localhost:8000/salud` que `version_modelo` es la anterior.

Lo probé moviendo el alias de la versión 1 a la 2 y de vuelta a la 1, con el contenedor: para `FOODS_1_002` en `CA_3` la semana del 16 de mayo de 2016, el servicio respondió `version_modelo` 2 con 3.92 unidades (punto de reorden 7.34) y después `version_modelo` 1 con 4.34 unidades (punto de reorden 7.72).
