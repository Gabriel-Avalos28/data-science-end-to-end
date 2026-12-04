# Pronóstico de demanda semanal por producto y tienda (Walmart M5)

Cada lunes, una tienda de Walmart arma el pedido de la semana: cuántas unidades de cada producto pedir. Si pide de menos, pierde la venta y el cliente se va a otra tienda; si pide de más, el inventario ocupa bodega y capital. Hoy la tienda pide con una regla: **lo vendido en las últimas 4 semanas dividido para 4**. Este proyecto estima **cuántas unidades de cada producto se van a vender en cada tienda en los próximos 7 días** y el **punto de reorden** que cubre la semana 95 de cada 100 veces, para 3,000 series (producto en tienda) de clase A de las 10 tiendas del M5 en California, Texas y Wisconsin. Lo usan el sistema de reabastecimiento y los encargados de inventario, que arman el pedido una vez por semana: por eso el modelo se sirve **por lotes** cada lunes ([`docs/despliegue.md`](docs/despliegue.md)).

**Métrica de éxito:** el **WRMSSE** de la semana (la métrica del M5: error de cada serie relativo a un pronóstico ingenuo, ponderado por sus ingresos), y como métrica de negocio el **inventario de más en dólares por serie-semana** (`exceso_usd`) con un punto de reorden al 95% de servicio. El modelo se usa si le gana a la regla de negocio en las dos. En la prueba de 2016, el LightGBM elegido tiene un **WRMSSE de 0.7546** contra 0.8157 de la regla, y deja **44.06 USD de inventario de más por serie-semana contra 47.31** (3.25 USD menos, −6.9%) con el mismo servicio (0.950).

El proyecto continúa el PSet 3 del grupo ([rosvjames/M5_forecast_pipeline](https://github.com/rosvjames/M5_forecast_pipeline), carpeta `pset_3/`): la misma muestra, las mismas features y el mismo modelo, ahora desplegado, monitoreado y con criterio de retirada.

## Datos

| Fuente | Qué contiene | Cómo se obtiene | Dónde queda |
|---|---|---|---|
| La OBT de ventas del M5: ventas, precios y calendario unidos en una sola tabla | 59,181,090 filas (una por producto, tienda y día) y 40 columnas, del 2011-01-29 al 2016-05-22. Entre ellas: `UNITS` (el objetivo), `SELL_PRICE`, `REVENUE`, `IS_SNAP`, los eventos y `IS_PRE_LAUNCH`. Pesa 511 MB comprimida | La deja el pipeline de datos del PSet 2 (ver **Cómo correr el pipeline de datos**) | `data/processed/obt_sales.csv.gz` |
| La muestra del proyecto | Las 3,000 series del PSet 3 con todos sus días: 5,823,000 filas. Se eligen entre las 11,390 series de clase A (las que juntan el 80% de los ingresos entre los días 1410 y 1773), estratificadas por tienda y categoría, con semilla 42 | `python -m modelado.muestra_proyecto`, desde `psets/proyecto/` (unos 15 minutos) | `data/processed/obt_muestra.parquet` y su `obt_muestra.meta.json` |

Los datos no están en el repositorio: `data/` está en `.gitignore`. La muestra es siempre la misma: su **huella SHA-256 es `5870b6acd9c09382f9aad189e65dfaa0d562842a5828e36a34acaf5b7e62a480`**, la misma que registró el grupo en MLflow en el PSet 3 (allí la muestra salía de Snowflake; aquí sale del CSV de la misma OBT, y da el mismo contenido byte por byte). `python -m modelado.muestra_proyecto` imprime si la huella es la misma, y todo lo que lee la muestra (registro, monitoreo, servicio) comprueba la huella contra la de su `.meta.json` antes de usarla.

`modelado/features_proyecto.py` arma, con la muestra diaria, la tabla de modelado semanal: una fila por serie y lunes, cada 7 días desde abril de 2014, con 26 features calculadas con la historia hasta el domingo anterior y el objetivo (las unidades de los 7 días siguientes). Son 305,970 filas de desarrollo y 12,000 de prueba (los lunes 25 de abril, 2, 9 y 16 de mayo de 2016).

## Cómo correr el pipeline de datos

El pipeline de datos del PSet 2 vive en el repositorio del grupo ([rosvjames/M5_forecast_pipeline](https://github.com/rosvjames/M5_forecast_pipeline): `spark/`, `dbt/`, `kestra/` y `snowflake/`). Su salida es la tabla `obt_sales`: una fila por producto, tienda y día, con las ventas, los precios y el calendario del M5 ya unidos y limpios. Este proyecto empieza donde termina ese pipeline:

1. Exportar la tabla final del pipeline a `psets/proyecto/data/processed/obt_sales.csv.gz` (con encabezado, las 40 columnas y el vacío como nulo).
2. Desde `psets/proyecto/`, correr `python -m modelado.muestra_proyecto`. Termina con `Huella 5870b6acd9c0...: la MISMA del PSet 3`.

**Batch y no streaming.** La decisión que habilita el proyecto, el pedido semanal de cada tienda, se toma una vez por semana. Las features usan la historia hasta el domingo, así que una venta que llega con horas de atraso no cambia el pedido del lunes. Alcanza con procesar por lotes.

## Cómo entrenar y evaluar el modelo

La experimentación (exploración, features, candidatos, ajuste de hiperparámetros y selección) está en los notebooks del PSet 3 del grupo, con sus corridas en el experimento `m5-forecast`. Aquí vive el código que el despliegue necesita, portado de `pset_3/src/` del grupo:

| Archivo | Qué tiene |
|---|---|
| [`modelado/config_proyecto.py`](modelado/config_proyecto.py) | Las constantes del PSet 3: muestra, ventana ABC, origen de prueba, nivel de servicio, y el `run_id`, la huella y las métricas de la decisión |
| [`modelado/muestra_proyecto.py`](modelado/muestra_proyecto.py) | La selección de la muestra (clase A y estratos) y su huella |
| [`modelado/features_proyecto.py`](modelado/features_proyecto.py) | La tabla de modelado semanal y las 26 features |
| [`modelado/pipeline_proyecto.py`](modelado/pipeline_proyecto.py) | La preparación, `modelo_final()` (el champion), `modelo_retador()`, la regla de negocio, las métricas (WRMSSE, WAPE, sesgo, `inventario`) y los cortes temporales |

Con el servidor de MLflow del Codespace levantado (se levanta solo en `http://127.0.0.1:5050`; si no está corriendo, `bash .devcontainer/mlflow-server.sh` desde la raíz del repositorio), `python -m servicio.registrar_modelo` entrena el champion con el desarrollo, lo evalúa una vez en la prueba, calibra el punto de reorden y lo registra.

## Modelo final

**LightGBM** (objetivo Poisson, 975 árboles, 52 hojas, sin logaritmos), `run_id` **`99727a2e225644c2a3c778adc6b1bfa4`** en el experimento `m5-forecast` del grupo. En la prueba de 2016 tiene un **WRMSSE de 0.7546** (regla 0.8157, bosque aleatorio 0.7626) y **44.06 USD de inventario de más por serie-semana** (regla 47.31); en la validación temporal de 5 cortes, 0.8070 ± 0.0192 contra 0.8881 ± 0.0270 de la regla, ganándole en los 5. La versión 1 del registro (`m5-forecast-modelo`, alias `champion`) reproduce esa corrida: con la misma muestra da el mismo WRMSSE de prueba hasta el último decimal. El razonamiento completo y la comprobación están en [`docs/decision_modelo.md`](docs/decision_modelo.md).

## Cómo correr el servicio

El servicio recibe el lote del lunes (la fecha y las series) y devuelve, para cada serie, las unidades de la semana y el punto de reorden al 95%. Arma las features con la historia diaria de la muestra y con el mismo código del entrenamiento. Todo se corre desde `psets/proyecto/`, en un Codespace del fork (Python 3.11 con `requirements.txt` de la raíz instalado, Docker y el servidor de MLflow en el puerto 5050).

**0. Datos.** Copiar la OBT del PSet 2 a `data/processed/obt_sales.csv.gz` y armar la muestra (ver **Datos**):

```
python -m modelado.muestra_proyecto
```

**1. Registrar, promover y exportar el modelo.** Con el servidor de MLflow levantado:

```
python -m servicio.registrar_modelo              # version 1: el champion del PSet 3 (LightGBM), unos 3 minutos
python -m servicio.registrar_modelo --retador    # version 2: el challenger (bosque aleatorio), opcional
python -m servicio.promover 1                    # pone el alias champion en la version 1 y lista las versiones
python -m servicio.exportar_modelo               # exporta la version champion
python -m monitoreo.deriva_proyecto              # referencia y umbrales del monitor de deriva
```

`registrar_modelo.py` termina con `Corrida del PSet 3 99727a2e225644c2a3c778adc6b1bfa4: WRMSSE 0.7545863220 -> la reproduce`, y deja en la versión las etiquetas `corrida_decision` y `reproduce_decision`. `exportar_modelo.py` carga `models:/m5-forecast-modelo@champion` y guarda `servicio/modelo.joblib`, `servicio/modelo_version.txt` y `servicio/cuantiles.json` (el margen del punto de reorden de cada departamento). `deriva_proyecto.py` guarda `servicio/referencia_deriva.json`. Ninguno de estos archivos se sube al repositorio: se regeneran con estos comandos. El criterio para promover una versión, y cómo volver a la anterior, está en [`docs/despliegue.md`](docs/despliegue.md#versionado-y-registro).

**2. Construir y levantar el contenedor.** La imagen lleva el modelo y su versión; la historia diaria llega con un volumen de solo lectura:

```
docker build -f servicio/Dockerfile -t servicio-demanda .
docker run -p 8000:8000 -v "$(pwd)/data/processed:/app/data/processed:ro" servicio-demanda
```

Tarda unos segundos en arrancar mientras carga la historia. `curl localhost:8000/salud` responde:

```
{"estado":"ok","modelo_cargado":true,"version_modelo":"1","series_con_historia":3000,"cuantiles_cargados":true,"monitor_de_deriva":true}
```

Sin Docker: `uvicorn servicio.api:app --port 8000`. La documentación interactiva queda en `/docs`.

**3. Pedir un pronóstico.** Quien llama manda el lunes en que empieza la semana y las series; el servicio calcula las 26 features con la historia hasta el domingo anterior:

```
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" \
  -d '{"fecha_origen": "2016-05-16", "series": [{"item_id": "FOODS_1_002", "store_id": "CA_3"}]}'
```

```
{"id_lote":"<32 caracteres hex>","fecha_origen":"2016-05-16","version_modelo":"1","nivel_servicio":0.95,"pronosticos":[{"item_id":"FOODS_1_002","store_id":"CA_3","unidades_semana":4.344,"punto_de_reorden":7.72}],"sin_pronostico":[],"alerta_deriva":false}
```

`version_modelo` es la versión del registro que calculó el lote. Una serie sin 8 semanas de historia sale en `sin_pronostico` y se pide con la regla. Una entrada inválida recibe `422` sin llegar al modelo: un día que no es lunes, una fecha fuera de la historia (del 28 de abril de 2014 al 16 de mayo de 2016), una serie mal escrita o repetida, una tienda fuera de CA, TX o WI, más de 3,000 series o una serie que el servicio no conoce. El lote del lunes con las 3,000 series tarda unos 3.5 segundos.

**Monitoreo.** `GET /metricas` devuelve las métricas de sistema: peticiones, errores de validación (422), errores de servidor (500 o más), latencia p50 y p95, y series con y sin pronóstico. Cada serie pronosticada queda en `monitoreo/predicciones.jsonl` con su lote, versión, llave y salida. `GET /deriva` compara el último lote con el entrenamiento: el PSI de `precio_rel_91d`, `ventas_28d` y `dept_id`, y si hay alerta (también viene en cada respuesta como `alerta_deriva`). Para simular las 4 semanas de prueba de 2016 por el servicio y medir el desempeño con las ventas reales:

```
python -m monitoreo.simular_ventas       # manda los 4 lotes (y 5 mal formados) y guarda las ventas reales
python -m monitoreo.desempeno            # WRMSSE, sesgo, servicio y exceso por semana y por version
python -m monitoreo.criterio_retirada    # aplica el criterio de retirada semana por semana
python -m docs.diapositivas              # las dos diapositivas de resultados
```

Qué se vigila, de dónde sale y con qué umbral alerta está en [`docs/monitoreo.md`](docs/monitoreo.md). Cuándo se revisa, se ajusta o se retira el modelo, y qué lo reemplaza, está en [`docs/criterio_retirada.md`](docs/criterio_retirada.md). Los resultados para el equipo técnico y para la gerencia están en [`docs/resultados_tecnico.pdf`](docs/resultados_tecnico.pdf) y [`docs/resultados_ejecutivo.pdf`](docs/resultados_ejecutivo.pdf).

**Pruebas.** `pytest psets/proyecto -v`, desde la raíz del fork, corre las pruebas del pipeline (`modelado/test_pipeline_proyecto.py`), las del servicio (`servicio/test_api.py`) y las del monitoreo (`monitoreo/test_desempeno.py` y `monitoreo/test_criterio_retirada.py`). Usan datos sintéticos y un modelo de prueba, así que no necesitan la muestra ni MLflow. GitHub Actions las corre en cada push.
