"""Las dos diapositivas de resultados del proyecto (Semana 14, sesion 2), en PDF:

    docs/resultados_tecnico.pdf     para otra persona del equipo de datos
    docs/resultados_ejecutivo.pdf   para quien decide si se usa el modelo

Se corre desde psets/proyecto/, con el servidor de MLflow levantado y despues de
python -m monitoreo.simular_ventas:

    python -m docs.diapositivas

Las metricas de prueba de la version champion salen de su corrida en MLflow (las registra
python -m servicio.registrar_modelo); las de cada semana, del registro del servicio unido con las
ventas reales (monitoreo/predicciones.jsonl y monitoreo/ventas_reales.csv). Los numeros de la
validacion y de la deriva vienen de docs/decision_modelo.md y docs/monitoreo.md.
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

from monitoreo.desempeno import desempeno_por_semana, unir_con_la_verdad  # noqa: E402

logging.getLogger("mlflow").setLevel(logging.ERROR)
CARPETA = Path(__file__).resolve().parent
MONITOREO = CARPETA.parent / "monitoreo"
NOMBRE, ALIAS = "m5-forecast-modelo", "champion"

#---------colores de la paleta de referencia de la guia de graficos: el modelo en azul, lo demas en gris
AZUL, GRIS, TINTA, TINTA_SUAVE = "#2a78d6", "#b9b8b3", "#0b0b0b", "#52514e"


def calcular():
    """Metricas de prueba de la version champion (MLflow) y WRMSSE de cada semana servida (registro)."""
    cliente = MlflowClient()
    version = cliente.get_model_version_by_alias(NOMBRE, ALIAS)
    metricas = cliente.get_run(version.run_id).data.metrics
    predicciones = pd.read_json(MONITOREO / "predicciones.jsonl", lines=True,
                                dtype={"fecha_origen": str, "version_modelo": str})
    ventas = pd.read_csv(MONITOREO / "ventas_reales.csv", dtype={"fecha_origen": str})
    semanas = desempeno_por_semana(unir_con_la_verdad(predicciones, ventas)).reset_index()
    return metricas, semanas, version.version


def diapositiva(titulo):
    figura = plt.figure(figsize=(13.33, 7.5))  #---------16:9, como una diapositiva
    figura.text(0.04, 0.93, titulo, fontsize=21, weight="bold", color=TINTA, va="top", wrap=True)
    return figura


def limpiar(eje):
    for lado in ["top", "right", "left"]:
        eje.spines[lado].set_visible(False)
    eje.tick_params(colors=TINTA_SUAVE, labelsize=12)


def columna_de_texto(figura, lineas, y=0.74, paso=0.165):
    for encabezado, texto in lineas:
        figura.text(0.50, y, encabezado, fontsize=13, weight="bold", color=TINTA, va="top")
        figura.text(0.50, y - 0.04, texto, fontsize=12, color=TINTA_SUAVE, va="top", wrap=True)
        y -= paso


def tecnica(m, semanas, version):
    figura = diapositiva(f"LightGBM baja el WRMSSE de la regla de negocio de {m['prueba_regla_wrmsse']:.3f} a "
                         f"{m['prueba_wrmsse']:.3f}\ny le gana en las 4 semanas de prueba de 2016")
    eje = figura.add_axes([0.06, 0.16, 0.38, 0.54])
    x = np.arange(len(semanas))
    ancho = 0.38
    regla = eje.bar(x - ancho / 2, semanas["wrmsse_regla"], ancho, color=GRIS, label="Regla: ventas de 28 días / 4")
    modelo = eje.bar(x + ancho / 2, semanas["wrmsse"], ancho, color=AZUL, label=f"LightGBM (versión {version})")
    for barras in (regla, modelo):
        for barra in barras:
            eje.text(barra.get_x() + barra.get_width() / 2, barra.get_height() + 0.01, f"{barra.get_height():.3f}",
                     ha="center", fontsize=11, color=TINTA)
    etiquetas = [pd.Timestamp(f).strftime("%d %b").lstrip("0") for f in semanas["fecha_origen"]]
    eje.set_xticks(x, etiquetas)
    eje.set_ylim(0, semanas[["wrmsse", "wrmsse_regla"]].to_numpy().max() * 1.3)
    eje.set_yticks([])
    eje.legend(frameon=False, fontsize=11, loc="upper left", ncols=2)
    limpiar(eje)
    figura.text(0.04, 0.77, "WRMSSE por semana de prueba (menos es mejor), servido por el contenedor", fontsize=13,
                color=TINTA_SUAVE)
    columna_de_texto(figura, [
        ("Qué se midió", "Unidades de la semana de 3,000 series de clase A del M5 (muestra del PSet 3, misma huella "
                         "5870b6acd9c0). 26 features con la historia hasta el domingo. Prueba: 4 lunes de 2016, 12,000 series-semana."),
        ("Validación", "Temporal, 5 cortes: WRMSSE 0.807 ± 0.019 (LightGBM) contra 0.888 ± 0.027 (regla) y 0.814 "
                       "(bosque aleatorio). Le gana a la regla en los 5 cortes."),
        ("Servicio y monitoreo", f"Lote semanal: 3,000 series en 3.5 s. Reproduce la corrida 99727a2e al decimal "
                                 f"(WRMSSE {m['prueba_wrmsse']:.4f}). Deriva: PSI con umbral 1.5 × el máximo de 104 "
                                 "semanas normales, 0 falsas alarmas."),
        ("Limitaciones", f"Sesgo de {m['prueba_sesgo']:.1%}: se queda corto en el total. El PSI no ve la deriva "
                         "conceptual (+30% de demanda: WRMSSE semanal 1.17, sesgo −25%). Necesita 8 semanas de historia."),
    ])
    figura.savefig(CARPETA / "resultados_tecnico.pdf")
    plt.close(figura)


def ejecutiva(m):
    ahorro = m["prueba_regla_exceso_usd"] - m["prueba_exceso_usd"]
    figura = diapositiva(f"Con el modelo, las tiendas tienen producto 95 de cada 100 semanas\ncon "
                         f"{ahorro / m['prueba_regla_exceso_usd']:.0%} menos inventario que con la regla de hoy")
    eje = figura.add_axes([0.06, 0.20, 0.38, 0.50])
    nombres = ["Pedir con la regla\nde hoy", "Pedir con\nel modelo"]
    valores = [m["prueba_regla_exceso_usd"], m["prueba_exceso_usd"]]
    barras = eje.bar(nombres, valores, color=[GRIS, AZUL], width=0.55)
    for barra, valor in zip(barras, valores):
        eje.text(barra.get_x() + barra.get_width() / 2, valor + 1, f"{valor:.2f} USD", ha="center", fontsize=14,
                 color=TINTA)
    figura.text(0.04, 0.77, "Inventario de más por producto y tienda, cada semana, con el mismo servicio (95%)",
                fontsize=13, color=TINTA_SUAVE)
    eje.set_ylim(0, max(valores) * 1.25)
    eje.set_yticks([])
    limpiar(eje)
    columna_de_texto(figura, [
        ("Qué encontramos", f"Con el mismo nivel de servicio, el modelo necesita {ahorro:.2f} USD menos de inventario "
                            f"por producto y tienda cada semana: unos {ahorro * 3000:,.0f} USD menos cada semana en los "
                            "3,000 productos y tiendas medidos."),
        ("Qué recomendamos", "Usar el modelo para el pedido semanal de los productos y tiendas que juntan el 80% de los "
                             "ingresos, empezando con 2 semanas de piloto junto a la regla. El resto sigue con la regla."),
        ("Qué necesitamos", "Que el lote corra cada lunes antes de las 6:00 (tarda 4 segundos) y que el equipo de datos "
                            "revise cada semana las ventas reales contra el pronóstico."),
        ("Qué no hace el modelo", "Si la gente empieza a comprar más con los mismos precios, lo vemos una semana después. "
                                  "Productos nuevos, sin 2 meses de ventas, siguen con la regla."),
    ], y=0.72, paso=0.16)
    figura.text(0.04, 0.04, "Calculado con 4 semanas reales de 2016 (abril y mayo), que el modelo no vio al entrenar. "
                            "Inventario de más: lo que sobra al final de la semana, al precio del producto.",
                fontsize=10, color=TINTA_SUAVE)
    figura.savefig(CARPETA / "resultados_ejecutivo.pdf")
    plt.close(figura)


if __name__ == "__main__":
    metricas, semanas, version = calcular()
    print(f"Version {version}: WRMSSE {metricas['prueba_wrmsse']:.4f} (regla {metricas['prueba_regla_wrmsse']:.4f}), "
          f"exceso {metricas['prueba_exceso_usd']:.2f} USD (regla {metricas['prueba_regla_exceso_usd']:.2f})")
    print(semanas[["fecha_origen", "wrmsse", "wrmsse_regla"]].to_string(index=False))
    tecnica(metricas, semanas, version)
    ejecutiva(metricas)
    print("Guardadas: docs/resultados_tecnico.pdf y docs/resultados_ejecutivo.pdf")
