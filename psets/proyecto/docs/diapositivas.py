"""Las dos diapositivas de resultados del proyecto (Semana 14, sesion 2), en PDF:

    docs/resultados_tecnico.pdf     para otra persona del equipo de datos
    docs/resultados_ejecutivo.pdf   para quien decide si se usa el modelo

Se corre desde psets/proyecto/, despues de python servicio/exportar_modelo.py:

    python -m docs.diapositivas

Los numeros de la prueba de 2016 se calculan aqui. Los de la validacion (Semana 11) y del
monitoreo (Semanas 13 y 14) vienen de docs/despliegue.md y docs/monitoreo.md.
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from modelado.pipeline_proyecto import CORTE, OBJETIVO, RUTA, SERIE, agregar_features, columnas_modelo, costo_stock  # noqa: E402

CARPETA = Path(__file__).resolve().parent
ESCALA = 100  #---------la muestra es el 1% de las filas: x100 da la cadena completa (10 tiendas, 3,049 productos)

#---------colores de la paleta de referencia de la guia de graficos: el modelo en azul, lo demas en gris
AZUL, NARANJA, GRIS, TINTA, TINTA_SUAVE = "#2a78d6", "#eb6834", "#b9b8b3", "#0b0b0b", "#52514e"


def calcular():
    """Costo de stock, MAE y ventas perdidas por dia de tres formas de pedir, en la prueba de 2016."""
    modelo = joblib.load(CARPETA.parent / "servicio" / "modelo.joblib")
    datos = agregar_features(pd.read_csv(RUTA))
    entrenamiento, prueba = datos[datos["DATE"] < CORTE], datos[datos["DATE"] >= CORTE].copy()
    prueba["modelo"] = modelo.predict(prueba[columnas_modelo()])
    #---------lo que haria una tienda sin modelo: pedir lo que en promedio vendio ese producto en esa tienda
    promedio = entrenamiento.groupby(SERIE)[OBJETIVO].mean().rename("promedio")
    prueba = prueba.join(promedio, on=SERIE)
    prueba["promedio"] = prueba["promedio"].fillna(entrenamiento[OBJETIVO].mean())
    prueba["cero"] = 0.0
    dias = prueba["DATE"].nunique()
    filas = {}
    for nombre in ["cero", "promedio", "modelo"]:
        faltan = np.maximum(prueba[OBJETIVO] - prueba[nombre], 0)  #---------unidades que se habrian vendido y no estaban
        filas[nombre] = {
            "costo_stock": costo_stock(prueba[OBJETIVO], prueba[nombre]),
            "mae": float(np.mean(np.abs(prueba[OBJETIVO] - prueba[nombre]))),
            #---------ventas perdidas por faltante, en dolares por dia en toda la cadena, si se pidiera exactamente lo estimado
            "ventas_perdidas_dia": float((faltan * prueba["SELL_PRICE"]).sum() / dias * ESCALA),
        }
    mas_vendidos = prueba[prueba[OBJETIVO] >= 20]
    return pd.DataFrame(filas).T, {"dias": dias, "filas": len(prueba),
                                   "top_real": mas_vendidos[OBJETIVO].mean(), "top_estimado": mas_vendidos["modelo"].mean()}


def diapositiva(titulo):
    figura = plt.figure(figsize=(13.33, 7.5))  #---------16:9, como una diapositiva
    figura.text(0.04, 0.93, titulo, fontsize=21, weight="bold", color=TINTA, va="top", wrap=True)
    return figura


def limpiar(eje):
    for lado in ["top", "right", "left"]:
        eje.spines[lado].set_visible(False)
    eje.tick_params(colors=TINTA_SUAVE, labelsize=12)


def tecnica(tabla, extra):
    figura = diapositiva("El bosque aleatorio le gana a \"siempre 0\", pero pierde contra el promedio\nde cada producto: costo de stock 3.05 contra 2.47 en la prueba de 2016")
    eje = figura.add_axes([0.19, 0.14, 0.25, 0.58])  #---------margen izquierdo para los nombres de las barras
    nombres = ["Siempre 0\n(línea base)", "Promedio de cada\nproducto en su tienda", "Bosque aleatorio\n(versión 1)"]
    valores = [tabla.loc["cero", "costo_stock"], tabla.loc["promedio", "costo_stock"], tabla.loc["modelo", "costo_stock"]]
    barras = eje.barh(nombres, valores, color=[GRIS, GRIS, AZUL], height=0.55)
    for barra, valor, mae in zip(barras, valores, tabla["mae"]):
        eje.text(valor + 0.06, barra.get_y() + barra.get_height() / 2, f"{valor:.2f}  (MAE {mae:.2f})", va="center", fontsize=12, color=TINTA)
    figura.text(0.04, 0.77, "Costo de stock en la prueba de 2016 (1 faltante = 3 sobrantes)", fontsize=13, color=TINTA_SUAVE)
    eje.set_xlim(0, max(valores) * 1.7)
    eje.set_xticks([])
    eje.invert_yaxis()
    limpiar(eje)
    lineas = [
        ("Qué se midió", f"Unidades por producto, tienda y día (muestra del 1% del M5). Entrenamiento hasta 2015 y prueba en 2016: {extra['filas']:,} días-producto en {extra['dias']} días."),
        ("Validación", "Temporal, 5 pliegues: costo 3.22 ± 0.41 (bosque) contra 4.30 ± 0.56 (siempre 0). El bosque gana en los 5 pliegues."),
        ("Monitoreo", "8 semanas simuladas: costo entre 0.87 y 1.08 veces la prueba (versión 1), p95 de 44 ms, 0 errores de servidor. Deriva: PSI del precio > 0.15 o de la categoría > 0.05, sin falsas alarmas en 200 ventanas."),
        ("Limitaciones", f"No usa ITEM_ID: en los días con 20 o más unidades estima {extra['top_estimado']:.1f} cuando se venden {extra['top_real']:.1f}. El PSI no ve la deriva conceptual (+30% de demanda: costo 3.95). Próximo paso: el promedio histórico de cada serie como feature."),
    ]
    y = 0.74
    for encabezado, texto in lineas:
        figura.text(0.50, y, encabezado, fontsize=13, weight="bold", color=TINTA, va="top")
        figura.text(0.50, y - 0.04, texto, fontsize=12, color=TINTA_SUAVE, va="top", wrap=True)
        y -= 0.165
    figura.savefig(CARPETA / "resultados_tecnico.pdf")
    plt.close(figura)


def ejecutiva(tabla):
    perdidas_promedio = tabla.loc["promedio", "ventas_perdidas_dia"]
    perdidas_modelo = tabla.loc["modelo", "ventas_perdidas_dia"]
    diferencia = perdidas_modelo - perdidas_promedio
    figura = diapositiva("Todavía no conviene usar el modelo para los pedidos:\npedir el promedio de cada producto pierde menos ventas")
    eje = figura.add_axes([0.06, 0.20, 0.38, 0.50])  #---------espacio abajo para las etiquetas y la nota
    nombres = ["Pedir el promedio\nde cada producto", "Pedir lo que\ndice el modelo"]
    valores = [perdidas_promedio / 1000, perdidas_modelo / 1000]
    barras = eje.bar(nombres, valores, color=[GRIS, NARANJA], width=0.55)
    for barra, valor in zip(barras, valores):
        eje.text(barra.get_x() + barra.get_width() / 2, valor + 1.5, f"{valor:,.0f} mil dólares", ha="center", fontsize=14, color=TINTA)
    figura.text(0.04, 0.77, "Ventas perdidas por falta de producto, por día, en toda la cadena", fontsize=13, color=TINTA_SUAVE)
    eje.set_ylim(0, max(valores) * 1.25)
    eje.set_yticks([])
    limpiar(eje)
    lineas = [
        ("Qué encontramos", f"Si las tiendas pidieran lo que dice el modelo, perderían unos {diferencia / 1000:,.0f} mil dólares diarios más en ventas por falta de producto que pidiendo simplemente el promedio de cada producto."),
        ("Qué recomendamos", "No usarlo todavía para pedir. Hacer una segunda versión que aprenda cuánto vende normalmente cada producto, y probarla contra el promedio antes de usarla."),
        ("Qué necesitamos", "Dos semanas del equipo de datos, las ventas diarias completas (hoy trabajamos con una muestra del 1%) y una tienda piloto para la prueba."),
        ("Qué no hace el modelo", "Se queda corto con los productos que más se venden (pide cerca de 1 de cada 4 unidades). No sabe de promociones nuevas ni de la competencia: si la gente empieza a comprar más, lo vemos recién al día siguiente."),
    ]
    y = 0.72
    for encabezado, texto in lineas:
        figura.text(0.50, y, encabezado, fontsize=13, weight="bold", color=TINTA, va="top")
        figura.text(0.50, y - 0.04, texto, fontsize=12, color=TINTA_SUAVE, va="top", wrap=True)
        y -= 0.16
    figura.text(0.04, 0.04, "Estimado con días reales de 2016, suponiendo que cada tienda pide exactamente lo estimado. Valor de venta al precio de cada día.",
                fontsize=10, color=TINTA_SUAVE)
    figura.savefig(CARPETA / "resultados_ejecutivo.pdf")
    plt.close(figura)


if __name__ == "__main__":
    tabla, extra = calcular()
    print(tabla.round(4).to_string())
    print({clave: round(valor, 2) for clave, valor in extra.items()})
    tecnica(tabla, extra)
    ejecutiva(tabla)
    print("Guardadas: docs/resultados_tecnico.pdf y docs/resultados_ejecutivo.pdf")
